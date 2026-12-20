"""Two states, one frozen policy. Perception and execution consume only witnessed observations."""
from collections import Counter, OrderedDict
from contextlib import contextmanager
import hashlib
import json
import math

import networkx as nx
from planner import Physical
from pathlib import Path
import torch
from signals import capture
from forks import fork_at
from features import build
from route import RouteFormer, collate
from goal import GoalField, encode, estimate, choose


class Sweep:
    """Tap the existing 36-view sweep, never move the robot or perform a second sweep."""
    def __init__(self, sim, scan, vp):
        self.sim, self.scan, self.vp = sim, scan, vp
        self.windows, self.next_view = {}, 0

    def __getattr__(self, k):
        return getattr(self.sim, k)

    def getState(self):
        states = self.sim.getState()
        s = states[0]
        assert s.scanId == self.scan and s.location.viewpointId == self.vp
        assert s.viewIndex == self.next_view
        for loc in s.navigableLocations[1:]:
            self.windows.setdefault(loc.viewpointId, []).append(s.viewIndex)
        self.next_view += 1
        return states

    def attach(self, candidates):
        assert self.next_view == 36
        assert set(self.windows) == {c["viewpointId"] for c in candidates}
        for c in candidates:
            c["aim_window"] = self.windows[c["viewpointId"]]
            assert c["pointId"] in c["aim_window"]
        return candidates


def delta(source, dest):
    yaw = (dest % 12 - source % 12 + 6) % 12 - 6
    return yaw, dest // 12 - source // 12


def plan_views(view, windows):
    """Minimize aim commands on this committed path. Break ties by total axis increments."""
    layer = {view: (0, 0, ())}
    for options in windows:
        after = {}
        for v in options:
            for prev, (cost, axes, seq) in layer.items():
                y, p = map(abs, delta(prev, v))
                candidate = cost + max(y, p), axes + y + p, seq + (v,)
                if v not in after or candidate < after[v]:
                    after[v] = candidate
        layer = after
    return min(layer.values())


class Driver(Physical):
    def __init__(self, sim, pool, events, counts, config):
        super().__init__(sim, pool, events, counts)
        self.graph = pool.graph if config["tour_routes"] else nx.DiGraph()
        self.planned = config["plan_aim"]

    def expose(self, v):
        if self.graph is not self.pool.graph:
            self.graph.add_edges_from(self.pool.graph.out_edges(v, data=True))

    def drive(self, target, t):
        if self.position == target:
            return
        if not self.planned:
            # Use the exact original controls for ablations, restricting their map if needed.
            from types import SimpleNamespace
            saved = self.pool
            self.pool = SimpleNamespace(photos=saved.photos, graph=self.graph)
            try:
                return super().drive(target, t)
            finally:
                self.pool = saved
        route = nx.shortest_path(self.graph, self.position, target, weight="weight")
        edges = list(zip(route, route[1:]))
        windows = [self.graph[a][b]["window"] for a, b in edges]
        start = self.sim.getState()[0].viewIndex
        expected, _, views = plan_views(start, windows)
        controls = []
        for (a, b), view in zip(edges, views):
            state = self.sim.getState()[0]
            assert a == self.position == state.location.viewpointId and a in self.pool.photos
            y, p = delta(state.viewIndex, view)
            rotations = max(abs(y), abs(p))
            for _ in range(rotations):
                turn, tilt = (y > 0) - (y < 0), (p > 0) - (p < 0)
                self.sim.makeAction([0], [turn], [tilt])
                y -= turn
                p -= tilt
            state = self.sim.getState()[0]
            assert state.viewIndex == view and state.location.viewpointId == a
            j = next(i for i, loc in enumerate(state.navigableLocations) if loc.viewpointId == b)
            assert j > 0
            self.sim.makeAction([j], [0], [0])
            state = self.sim.getState()[0]
            assert state.location.viewpointId == b and state.viewIndex == view
            controls.append([a, b, j, rotations, self.graph[a][b]["weight"]])
            self.position = b
        assert expected == sum(x[3] for x in controls)
        self.counts.update(camera_aim_rotations=expected, physical_edges=len(edges), physical_graph_actions=1)
        self.path.append(route[1:])
        self.events.append(dict(event="actual_graph_action", decision=t, from_vp=route[0], to=target,
                                simulated_edges=controls, aim_views=views, charged_m=sum(c[-1] for c in controls)))


@contextmanager
def panorama_memory(expert, pool, capacity, counts):
    """Only memoize the language-free tensor. The text-conditioned graph is always recomputed."""
    assert not expert.model.training
    if not hasattr(pool, "pose_lru"):
        pool.pose_lru = OrderedDict()
    cache = pool.pose_lru
    model = expert.model
    original = model.forward_panorama_per_step
    assert "forward_panorama_per_step" not in vars(model)
    active = {}
    def encode(*args):
        key = active.pop("key")
        if key in cache:
            counts["pano_hits"] += 1
            cache.move_to_end(key)
            return cache[key]
        output = original(*args)
        counts["pano_forwards"] += 1
        if capacity:
            cache[key] = output
            if len(cache) > capacity:
                cache.popitem(last=False)
                counts["evictions"] += 1
        return output
    model.forward_panorama_per_step = encode
    try:
        yield active
    finally:
        del model.forward_panorama_per_step


def make_policy(config, expert):
    assert config["steps"] == 15 and config["pose_capacity"] >= 0

    head = GoalField().eval()
    weights = Path(__file__).with_name("head.pt")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == config["head_sha256"]
    head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)

    assert config['routing'] == 'routeformer'
    weights = Path(__file__).with_name("deploy.pt")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == config["route_sha256"]
    branch = RouteFormer().to(expert.device).eval()
    branch.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)

    def run(model, slot, sim, pool, reader, sense, iid, tokens):
        assert model is expert and reader.permitted is None
        events, counts = [], Counter()
        motion = Driver(sim, pool, events, counts, config)
        v, view = motion.position, sim.getState()[0].viewIndex
        virtual = [[v]]
        events.append(dict(event="reset", at=v, view=view, robot_tour=pool.owner,
                           previous_real_panoramas=len(pool.photos), clock=pool.clock))

        origins, fork_log = [], []
        with panorama_memory(model, pool, config["pose_capacity"], counts) as active, capture(model) as signals:
            for t in range(config["steps"]):
                if not config["defer"] or v not in pool.photos:
                    motion.drive(v, t)
                if v not in pool.photos:
                    assert v == motion.position
                    windows = {}
                    def observe_here(node, real_view):
                        assert sim.getState()[0].location.viewpointId == node == v
                        candidates = sense(node, real_view)
                        for c in candidates:
                            windows[c["viewpointId"]] = c["aim_window"]
                        return candidates
                    pool.acquire(sim, reader, observe_here, iid, t, events)
                    for b, window in windows.items():
                        pool.graph[v][b]["window"] = tuple(window)
                    events[-1]["aim_windows"] = windows
                    counts["real_panorama_acquisitions"] += 1
                motion.expose(v)
                p = pool.photos[v]
                # The stamp names one immutable panorama plus fixed, ordered candidates in this pool.
                # Incoming view determines every relative angle. Language is downstream of this cache.
                assert not p["raw"].flags.writeable
                key = (p["at"], view)
                events.append(dict(event="memory_forward", decision=t, virtual_vp=v, physical_vp=motion.position,
                                   source_iid=p["origin_iid"], source_step=p["origin_step"], source_stamp=p["at"],
                                   current_clock=pool.clock, virtual_heading_view=view, pano_hit=key in pool.pose_lru))
                counts["queries"] += 1
                counts["off_location_queries"] += int(v != motion.position)
                ob = pool.virtual_ob(v, view, iid, tokens)
                origins.append(v)
                g = expert.observe(slot, t, ob)
                active["key"] = key
                reader.permitted = (pool.scan + "_" + v, p["raw"])
                try:
                    logits = expert.scores(ob, g)
                finally:
                    reader.permitted = None
                assert not active
                hi = max(logits.values())
                g.node_stop_scores[v] = math.exp(logits[None] - hi) / sum(math.exp(x - hi) for x in logits.values())
                winner = max(logits, key=logits.get)
                terminal = winner is None or len(logits) == 1 or t == 14
                dest = max(g.node_stop_scores, key=g.node_stop_scores.get) if terminal else winner
                extra = {}
                if terminal:
                    state = encode(pool.graph, pool.photos, origins, signals, motion.position,
                                   dest, len(tokens))
                    scores = estimate(head, state)
                    j, gain = choose(state, scores, config["decoder"])
                    candidate = state["actions"][j]
                    extra = dict(native_stop=dest, gain=gain, seen_this_instruction=candidate in origins,
                                 photo_stamp=pool.photos[candidate]["at"], hypotheses=len(scores),
                                 action_count=len(state["actions"]), selected_shift_m=float(state["shift"][j]))
                    counts["head_calls"] += 1
                    counts["changed_stop"] += int(candidate != dest)
                    counts["changed_to_other_photo"] += int(candidate not in origins)
                    if candidate != dest:
                        segment = nx.shortest_path(pool.graph, v, candidate, weight="weight")[1:]
                    else:
                        segment = g.graph.path(v, dest)
                    dest = candidate
                else:
                    if len(fork_log) < 2 and not counts["fork_switches"]:
                        fork = fork_at(v, t, g, logits, pool, iid)
                        if fork is not None:
                            a,b,one,two = fork
                            assert winner == a and reader.permitted is None
                            x,nodes = build(expert,pool,iid,tokens,v,view,fork,signals[-1],t)
                            pred = branch(collate([x], expert.device))
                            utility = pred["utility"][0].tolist()
                            score = utility[1] - utility[0]
                            assert math.isfinite(score)
                            record = dict(t=t, a=a, b=b, origin=v, clock=pool.clock,
                                          physical=motion.position, first_path=one, second_path=two,
                                          switch=score>0, score=score, utility=utility,
                                          p=pred["sr"][0].sigmoid().tolist(), spl=pred["spl"][0].tolist(),
                                          nodes=nodes, hop=x["hop"].tolist(), prior=x["prior"].tolist(),
                                          gap=logits[a]-logits[b], relation=x["relation"].tolist())
                            fork_log.append(record)
                            counts["fork_calls"] += 1
                            if record["switch"]:
                                counts["fork_switches"] += 1
                                dest = record["b"]
                    segment = g.graph.path(v, dest)
                if segment:
                    virtual.append(segment)
                fingerprint = hashlib.sha256(json.dumps(list(logits.items()), allow_nan=False).encode()).hexdigest()
                events.append(dict(event="thought_action", decision=t, terminal=terminal, virtual_target=dest,
                                   virtual_segment=segment, logits_sha256=fingerprint, **extra))
                if terminal:
                    motion.drive(dest, t)
                    assert motion.position == dest
                    events.append(dict(event="physical_stop", at=dest, decision=t))
                    break
                before = segment[-2] if len(segment) > 1 else v
                view, v = pool.graph[before][dest]["point"], dest
        assert counts["queries"] == counts["pano_hits"] + counts["pano_forwards"]
        assert counts["physical_graph_actions"] <= 15 and counts["real_panorama_acquisitions"] <= 15
        assert len(fork_log) == counts["fork_calls"] <= 2 and counts["fork_switches"] <= 1
        return dict(iid=iid, scan=pool.scan, paths=motion.path, virtual=virtual, counts=dict(counts),
                    events=events, evidence=signals, fork_log=fork_log)
    return run
