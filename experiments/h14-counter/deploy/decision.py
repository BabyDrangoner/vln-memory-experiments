"""Read-only continuation of H14 from each choice at a photographed fork."""
import copy
import hashlib
from pathlib import Path

import torch

from memoir_forknet import ForkNet, HORIZON, confidence, inputs, tensors


def load_branch(config):
    weights = Path(__file__).with_name("branch.pt")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == config["sha256"]
    net = ForkNet(config["kind"])
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return net.eval()


def compare(net, config, fork, graph, pool, expert, reader, active, signals, origins,
            iid, tokens, physical):
    """Only the two graph copies advance. Neither simulator nor camera is accessible."""
    a, b, one, two = fork
    t = len(origins) - 1
    clock = pool.clock
    lru = tuple(pool.pose_lru)
    assert len(signals) == len(origins) and not active and reader.permitted is None
    root = origins[-1]
    raw = dict(signals[-1]["fused"])
    record = dict(t=t, a=a, b=b, origin=root, first_path=one, second_path=two,
                  clock=clock, physical=physical, words=len(tokens), gap=raw[a]-raw[b])
    bank = {node: (p["position"], {adj[0] for adj in p["adjacent"]})
            for node, p in pool.photos.items()}

    def preview(node):
        shadow = copy.deepcopy(graph)
        prev = root
        trace = []
        for step in range(t + 1, min(t + HORIZON + 1, 15)):
            if node not in bank:
                break
            segment = shadow.graph.path(prev, node)
            before = segment[-2] if len(segment) > 1 else prev
            view = pool.graph[before][node]["point"]
            photo = pool.photos[node]
            assert photo["at"] <= clock and not photo["raw"].flags.writeable
            key = (photo["at"], view)
            ob = pool.virtual_ob(node, view, iid, tokens)
            # Same update as Expert.observe, without assigning the live expert's slot.
            shadow.update_graph(ob)
            shadow.node_step_ids[node] = step + 1
            active.update(key=key, preview=True)
            reader.permitted = (pool.scan + "_" + node, photo["raw"])
            try:
                logits = expert.scores(ob, shadow)
            finally:
                reader.permitted = None
            assert len(signals) == t + 2 and not active
            evidence = signals.pop()
            assert dict(evidence["fused"]) == logits
            trace.append(dict(t=step, v=node, stamp=photo["at"], source=photo["origin_iid"],
                              view=view, physical=physical, hit=key in pool.pose_lru,
                              segment=segment, evidence=evidence))
            winner, prob = confidence(logits)
            shadow.node_stop_scores[node] = prob[None]
            if winner is None:
                break
            prev, node = node, winner
        return trace

    branches = [preview(a), preview(b)]
    assert pool.clock == clock and tuple(pool.pose_lru) == lru and len(signals) == t + 1
    futures = [[(row["v"], row["evidence"]) for row in branch] for branch in branches]
    features = inputs(record, bank, signals, origins, futures, len(tokens))
    logits, delta = net(*tensors([features], "cpu"))
    p = logits.softmax(-1)[0].tolist()
    score = p[2] - p[1] + config["weight"] * delta.item()
    # Restrict interventions to an alternative with a witnessed end in the
    # same forward half-space. Ambiguity alone cannot authorize a reversal.
    eligible = bool(features[4][0] >= 0 and features[3][1,15])
    return dict(record, branches=branches, p=p, spl_delta=delta.item(), score=score,
                eligible=eligible, switch=eligible and score >= config["threshold"])
