"""Training-only replay of previously acquired panoramas for DAgger supervision.

The sensor adapter is the hash-pinned MatterSim sweep table used by batch.State.
A photo owns its outgoing bearings and a row in the immutable B16 feature table.
Only acquisition can look up a new row or read geometry. No image duplication,
reference paths, target labels or learned representations enter the archive.
"""

from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(data):
    body = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _xyz(position):
    p = tuple(float(a) for a in position)
    _require(len(p) == 3 and all(map(math.isfinite, p)), "invalid panorama position")
    return p


@dataclass(frozen=True)
class _Photo:
    acquired: int
    row: int
    position: tuple
    adjacent: tuple
    edges: tuple


def _record(acquired, row, pos, adj):
    _require(type(row) is int and row >= 0, "invalid feature row")
    position = _xyz(pos)
    adjacent = []
    edges = []
    for target, point, xyz, h, e in adj:
        _require(
            isinstance(target, str) and target and 0 <= int(point) < 36,
            "invalid bearing",
        )
        _require(math.isfinite(h) and math.isfinite(e), "invalid direction")
        xyz = _xyz(xyz)
        adjacent.append((target, int(point), xyz, float(h), float(e)))
        edges.append((target, math.dist(position, xyz)))
    return _Photo(acquired, row, position, tuple(adjacent), tuple(edges))


@dataclass
class _Episode:
    scan: str
    physical: str
    history: dict
    pending: dict = field(default_factory=dict)
    t: int = -1

    def distances(self, targets):
        """Directed Dijkstra can expand only a physically acquired panorama."""
        todo = set(targets)
        best = {self.physical: 0.0}
        heap = [(0.0, self.physical)]
        while heap and todo:
            distance, node = heapq.heappop(heap)
            if distance != best[node]:
                continue
            todo.discard(node)
            photo = self.pending.get(node) or self.history.get(node)
            if photo is None:
                continue
            for other, cost in photo.edges:
                total = distance + cost
                if total < best.get(other, math.inf):
                    best[other] = total
                    heapq.heappush(heap, (total, other))
        _require(not todo, "no observed directed route to candidate")
        return best


class TourMemory:
    VERSION = 1
    TOLERANCE_M = 1.0

    def __init__(self, fit):
        self.scans = tuple(sorted(set(fit)))
        _require(
            self.scans and all(isinstance(s, str) and s for s in self.scans),
            "empty fit set",
        )
        self.photos = {s: {} for s in self.scans}
        self.clock = 0
        self._slots = None

    def begin(self, states):
        _require(self._slots is None and states, "batch already active or empty")
        _require(all(s.scan in self.photos for s in states), "non-fit scene")
        self._slots = [_Episode(s.scan, s.v, self.photos[s.scan]) for s in states]
        self._counts = dict(
            mem_queries=0,
            mem_hits=0,
            mem_remote=0,
            mem_writes=0,
            mem_policy=0,
            mem_corrected=0,
            mem_meters=0.0,
        )

    def _slot(self, j, state):
        _require(
            self._slots is not None and 0 <= j < len(self._slots), "missing memory slot"
        )
        slot = self._slots[j]
        _require(slot.scan == state.scan, "scan changed mid-episode")
        return slot

    def enter(self, j, state, t, geom, views):
        """Call in place of state.enter and the subsequent feature row lookup."""
        slot = self._slot(j, state)
        vp = state.v
        _require(
            t == slot.t + 1 and (t or vp == slot.physical),
            "unexpected training decision",
        )
        photo = slot.history.get(vp)
        if photo is not None:
            _require(photo.acquired <= self.clock, "uncommitted photo")
            self._counts["mem_hits"] += 1
            self._counts["mem_remote"] += int(vp != slot.physical)
        elif vp in slot.pending:
            photo = slot.pending[vp]
        else:
            # The initial camera is already present at the start. A later miss
            # requires a physical path using only previously observed edges.
            if slot.physical != vp:
                self._counts["mem_meters"] += slot.distances([vp])[vp]
                slot.physical = vp
            pos, adj = geom[slot.scan][vp]
            row = int(views[slot.scan + "_" + vp])
            photo = slot.pending[vp] = _record(self.clock + 1, row, pos, adj)
            self._counts["mem_writes"] += 1
        slot.t = t
        self._counts["mem_queries"] += 1
        state.enter((photo.position, photo.adjacent), t)
        return photo.row

    def correct(self, j, state, label, dists, goal, teacher):
        """Re-rank near-optimal correction moves on policy rollouts only.

        Keep the original shortest-path supervisor's STOP, goal and expert
        actions. For alternatives within 1 m of that teacher's path cost,
        average virtual travel and the extra travel to acquire the next
        panorama. A historical query costs zero physical motion. Goal
        distances are transient supervised labels as in State.target.
        """
        slot = self._slot(j, state)
        actions = state.acts
        if teacher or not label or actions[label] == goal:
            return label
        self._counts["mem_policy"] += 1
        if not slot.history or len(actions) <= 2:
            return label
        if slot.physical == state.v and not any(v in slot.history for v in actions[1:]):
            return label
        ds = dists[slot.scan]
        virtual = ds[state.v]
        base = actions[label]
        limit = virtual[base] + ds[base][goal] + self.TOLERANCE_M
        candidates = [
            i for i, v in enumerate(actions) if i and virtual[v] + ds[v][goal] <= limit
        ]
        if len(candidates) == 1:
            return label
        charged = slot.distances(
            actions[i] for i in candidates if actions[i] not in slot.history
        )

        def cost(i):
            v = actions[i]
            extra = 0.0 if v in slot.history else charged[v]
            return ds[v][goal] + 0.5 * (virtual[v] + extra)

        chosen = min(candidates, key=cost)
        if cost(chosen) + 1e-6 < cost(label):
            self._counts["mem_corrected"] += 1
            return chosen
        return label

    def commit(self):
        """All slots finish before any staged observation is shared."""
        _require(
            self._slots is not None and all(x.t >= 0 for x in self._slots),
            "incomplete batch",
        )
        merged = {}
        for slot in self._slots:
            for vp, photo in slot.pending.items():
                prev = merged.setdefault((slot.scan, vp), photo)
                _require(prev == photo, "inconsistent parallel observations")
        for (scan, vp), photo in merged.items():
            self.photos[scan][vp] = photo
        self.clock += 1
        self._slots = None
        return dict(self._counts)

    def state_dict(self):
        _require(self._slots is None, "cannot checkpoint mid-batch")
        entries = [
            (s, v, p.acquired, p.row, p.position, p.adjacent)
            for s in self.scans
            for v, p in sorted(self.photos[s].items())
        ]
        data = dict(
            version=self.VERSION, scans=self.scans, clock=self.clock, photos=entries
        )
        return dict(data, sha256=_digest(data))

    def load_state_dict(self, state):
        _require(self._slots is None, "cannot restore mid-batch")
        _require(
            set(state) == {"version", "scans", "clock", "photos", "sha256"},
            "checkpoint schema",
        )
        body = {k: v for k, v in state.items() if k != "sha256"}
        _require(state["sha256"] == _digest(body), "panorama archive digest")
        _require(
            state["version"] == self.VERSION and tuple(state["scans"]) == self.scans,
            "archive identity",
        )
        clock = state["clock"]
        _require(type(clock) is int and clock >= 0, "invalid clock")
        restored = {s: {} for s in self.scans}
        for s, v, acquired, row, pos, adj in state["photos"]:
            _require(
                s in restored and isinstance(v, str) and v and v not in restored[s],
                "invalid photo key",
            )
            _require(
                type(acquired) is int and 0 < acquired <= clock, "invalid acquisition"
            )
            restored[s][v] = _record(acquired, row, pos, adj)
        self.clock = clock
        self.photos = restored
