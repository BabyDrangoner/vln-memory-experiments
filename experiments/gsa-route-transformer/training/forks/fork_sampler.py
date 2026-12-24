"""Training-only stratification over refit.split_streams instruction indices."""

import copy
import hashlib

import numpy as np


def _dense(path, neighbors):
    """Mean count of unvisited candidates over all prefixes, excluding STOP."""
    if not path:
        raise ValueError("empty training path")
    seen, frontier, total = set(), set(), 0
    for v in path:
        seen.add(v)
        frontier.update(neighbors[v])
        frontier.difference_update(seen)
        total += len(frontier)
    return total >= 10 * len(path)


def _strata(stream, fit, geom):
    # Only open records addressed by train_fit. Each PREVALENT path can have
    # several instructions, which share the same geometry but not token count.
    lookup = stream.lookup
    if len(lookup) != stream.N or not len(lookup):
        raise ValueError("expected filtered training stream")
    paths = stream.idx[lookup]
    heavy = np.zeros(len(stream.r), dtype=bool)
    adjacency = {}
    for i in np.unique(paths):
        scan, path, _ = stream.r[i]
        if scan not in fit:
            raise ValueError("non-fit episode in sampler lookup")
        if scan not in adjacency:
            adjacency[scan] = {
                v: tuple(edge[0] for edge in adj) for v, (_, adj) in geom[scan].items()
            }
        heavy[i] = _dense(path, adjacency[scan])
    dense = lookup[heavy[paths]]
    long_dense = dense[stream.offset[dense + 1] - stream.offset[dense] >= 48]
    if not len(long_dense):
        raise ValueError("no long dense training instructions")
    return dense, long_dense


def _describe(indices):
    return {
        "n": len(indices),
        "sha256": hashlib.sha256(
            indices.astype("<i4", copy=False).tobytes()
        ).hexdigest(),
    }


class _Deck:
    """One independent without-replacement pool. The long pool is a dense subset."""

    def __init__(self, pool):
        self.pool = pool
        self.order = None
        self.pos = len(pool)

    def take(self, rng):
        if self.pos == len(self.pool):
            self.order = rng.permutation(len(self.pool)).astype(np.int32)
            self.pos = 0
        j = self.pool[self.order[self.pos]]
        self.pos += 1
        return j

    def snapshot(self):
        return self.pos, None if self.order is None else self.order.copy()

    def restore(self, state):
        pos, order = state
        n = len(self.pool)
        if type(pos) is not int or not 0 <= pos <= n:
            raise ValueError("invalid deck offset")
        if order is None:
            if pos != n:
                raise ValueError("missing deck permutation")
        elif not (
            isinstance(order, np.ndarray)
            and order.dtype == np.int32
            and order.shape == (n,)
            and np.array_equal(np.sort(order), np.arange(n, dtype=np.int32))
        ):
            raise ValueError("invalid deck permutation")
        self.pos = pos
        self.order = None if order is None else order.copy()


class ForkSampler:
    """Mix 4 natural, 3 dense, 1 long-dense examples, shuffling teacher slots.

    Only the extra pools and slot shuffle use the private RNG. The caller
    restores the natural streams and global NumPy RNG through refit.load_rng.
    The pools overlap, so sampling without replacement is per pool.
    """

    def __init__(self, learner, fit, seed):
        self.fit = frozenset(fit)
        self.streams = learner.streams
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self._decks = []
        self.identity = dict(
            version=1,
            seed=int(seed),
            mean_frontier_min=10,
            tokens_min=48,
            mixture=[4, 3, 1],
            groups={},
        )
        for name, stream in zip(("train_fit", "aug_fit"), self.streams, strict=True):
            dense, long_dense = _strata(stream, self.fit, learner.geom)
            self._decks.append((_Deck(dense), _Deck(long_dense)))
            self.identity["groups"][name] = dict(
                natural=_describe(stream.lookup),
                dense=_describe(dense),
                long_dense=_describe(long_dense),
            )

    def draw(self, index):
        if index not in (0, 1):
            raise ValueError("unknown training source")
        stream = self.streams[index]
        slots = []
        for _ in range(4):
            if stream.pos == stream.N:
                stream.perm = np.random.permutation(stream.N).astype(np.int32)
                stream.pos = 0
            slots.append(stream.lookup[stream.perm[stream.pos]])
            stream.pos += 1
        dense, long_dense = self._decks[index]
        slots.extend(dense.take(self._rng) for _ in range(3))
        slots.append(long_dense.take(self._rng))
        self._rng.shuffle(slots)
        result = []
        for j in slots:
            scan, path, heading = stream.r[stream.idx[j]]
            if scan not in self.fit:
                raise ValueError("non-fit instruction")
            result.append(
                (
                    scan,
                    path,
                    heading,
                    stream.ids[stream.offset[j] : stream.offset[j + 1]],
                )
            )
        return result

    def state_dict(self):
        return dict(
            identity=copy.deepcopy(self.identity),
            rng=copy.deepcopy(self._rng.bit_generator.state),
            decks=[[deck.snapshot() for deck in pair] for pair in self._decks],
        )

    def load_state_dict(self, state):
        if (
            set(state) != {"identity", "rng", "decks"}
            or state["identity"] != self.identity
        ):
            raise ValueError("sampler identity mismatch")
        for pair, data in zip(self._decks, state["decks"], strict=True):
            for deck, saved in zip(pair, data, strict=True):
                deck.restore(saved)
        self._rng.bit_generator.state = state["rng"]
