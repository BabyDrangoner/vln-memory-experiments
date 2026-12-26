"""Pinned train_fit input streams and lazy CLIP B/16 reads for local training."""

from array import array
import hashlib
import json
from pathlib import Path

import h5py
import ijson
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "results/20261224-gsa-route-transformer/gsa-data.json"
ROSTER = ROOT / "experiments/route-transformer/src/roster.json"
ANNOTATIONS = (
    "annotations/ESA_Dataset/Train/R2R_train_enc.json",
    "annotations/R2R_prevalent_aug_train_enc.json",
)
# Full Memoir HDF5 and the MP3D subset with the same training panoramas.
FEATURE_SHA = {
    "35b6e1658f2283df15caa8b01e5f2be32ff59f9cc314721fceafbf88dec4b983",
    "ea3142b464428771539548237826b389162818477c3952358b19be11ab33bf56",
}


def _fit():
    panels = json.loads(ROSTER.read_bytes())["panels"]
    fit = set(panels["train_fit"])
    held = set(panels["discovery"] + panels["confirm"])
    if len(fit) != 49 or len(held) != 12 or fit & held:
        raise ValueError("invalid train_fit roster")
    return fit


def verify(data: Path, weights: Path, features: Path) -> dict[str, str]:
    result = {}

    def pin(key, path, expected):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest not in expected:
            raise ValueError(f"unrecognized asset: {key}")
        result[key] = digest

    pin(
        "manifest",
        MANIFEST,
        {"f9819996252fbdb75206debd2384f2f5de2fd9c7dfa95df596aff5afd9c7919a"},
    )
    pin(
        "roster",
        ROSTER,
        {"9e196f2f993188d4078a51c48580bf4e23d4ef2db88b6cde0ba46510d246ae7d"},
    )
    pin(
        "weights",
        weights,
        {"871db1c876fd8d1e18f63236204675b2642de50eb708f10d8454f2542d446e5d"},
    )
    pin("features", features, FEATURE_SHA)
    hashes = json.loads(MANIFEST.read_bytes())["hashes"]
    for key in (
        *ANNOTATIONS,
        *(f"connectivity_full/{s}_connectivity.json" for s in sorted(_fit())),
    ):
        pin(key, data / key, {hashes[key]})
    return result


class _Stream:
    """Token offsets avoid a Python object per augmented instruction token."""

    def __init__(self, path, fit, limit):
        self.routes = []
        self.offset = array("i", [0])
        self.tokens = array("i")
        self.route_id = array("i")
        with path.open("rb") as f:
            for row in ijson.items(f, "item", use_float=True):
                if row["scan"] not in fit:
                    continue
                self.routes.append((row["scan"], row["path"], row["heading"]))
                for seq in row["instr_encodings"]:
                    if not 0 < len(seq) <= 512:
                        raise ValueError("invalid token length")
                    self.route_id.append(len(self.routes) - 1)
                    self.tokens.extend(seq)
                    self.offset.append(len(self.tokens))
                    if len(self.route_id) == limit:
                        break
                if len(self.route_id) == limit:
                    break
        self.ids = np.frombuffer(self.tokens, dtype=np.int32)
        self.n = len(self.route_id)
        if self.n == 0:
            raise ValueError("empty train_fit stream")

    def item(self, i):
        return (
            *self.routes[self.route_id[i]],
            self.ids[self.offset[i] : self.offset[i + 1]],
        )


class TrainingData:
    def __init__(self, data: Path, features: Path, limit: int, seed: int):
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be nonnegative")
        self.fit = _fit()
        self.streams = [_Stream(data / key, self.fit, limit) for key in ANNOTATIONS]
        sizes = [s.n for s in self.streams]
        if not limit and sizes != [11149, 912876]:
            raise ValueError("unexpected train_fit sizes")
        self.identity = dict(seed=seed, limit=limit, sizes=sizes)
        self.rng = np.random.RandomState(seed)
        self.counts = [0, 0]
        self.orders = [np.empty(0, dtype=np.int32) for _ in self.streams]
        self.views = {}
        for scan in sorted(self.fit):
            graph = json.loads(
                (data / f"connectivity_full/{scan}_connectivity.json").read_bytes()
            )
            for vp in graph:
                if vp["included"]:
                    self.views[scan + "_" + vp["image_id"]] = len(self.views)
        self._keys = list(self.views)
        self._h5 = h5py.File(features, "r")

    def photos(self, indices: list[int]) -> np.ndarray:
        output = np.empty((len(indices), 36, 512), dtype=np.float32)
        for i, idx in enumerate(indices):
            if not 0 <= idx < len(self._keys):
                raise IndexError(idx)
            row = self._h5[self._keys[idx]]
            if row.shape[0] != 36 or row.shape[1] < 512:
                raise ValueError("wrong feature dimensions")
            output[i] = row[:, :512]
        return output

    def draw(self, index: int):
        if index not in (0, 1):
            raise ValueError("invalid stream")
        stream = self.streams[index]
        batch = []
        for _ in range(8):
            pos = self.counts[index] % stream.n
            if pos == 0:
                self.orders[index] = self.rng.permutation(stream.n).astype(np.int32)
            batch.append(stream.item(self.orders[index][pos]))
            self.counts[index] += 1
        return batch

    def state_dict(self):
        _, keys, pos, _, _ = self.rng.get_state()
        return dict(
            identity=dict(self.identity, sizes=self.identity["sizes"].copy()),
            counts=self.counts.copy(),
            orders=[torch.from_numpy(x.copy()) for x in self.orders],
            keys=torch.from_numpy(keys.view(np.int32).copy()),
            position=int(pos),
        )

    def load_state_dict(self, state):
        if state["identity"] != self.identity or len(state["counts"]) != 2:
            raise ValueError("changed training stream")
        orders = []
        for stream, count, value in zip(
            self.streams, state["counts"], state["orders"], strict=True
        ):
            n = stream.n if count else 0
            if (
                type(count) is not int
                or count < 0
                or count % 8
                or value.dtype != torch.int32
                or value.shape != (n,)
            ):
                raise ValueError("invalid stream cursor or order")
            order = value.cpu().numpy().copy()
            if not np.array_equal(np.sort(order), np.arange(n, dtype=np.int32)):
                raise ValueError("invalid stream permutation")
            orders.append(order)
        keys, pos = state["keys"], state["position"]
        if (
            keys.shape != (624,)
            or keys.dtype != torch.int32
            or type(pos) is not int
            or not 0 <= pos <= 624
        ):
            raise ValueError("invalid sampler RNG")
        self.rng.set_state(("MT19937", keys.cpu().numpy().view(np.uint32), pos, 0, 0.0))
        self.orders = orders
        self.counts = state["counts"].copy()

    def close(self):
        self._h5.close()
