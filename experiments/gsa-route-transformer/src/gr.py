"""Pretrained GR-DUET encoders and the physical-observation adapter for GSA."""
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from transformers import BertConfig

from expert import Expert
from map_nav_src.models.graph_utils import GraphMap
from vlnbert import vilmodel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/R2R"
WEIGHTS = "pretrained/grduet_tssm_dropout.pt"
FEATURES = "features/clip_vit-b16_mp3d_hm3d_gibson.hdf5"
ASSETS = {
    WEIGHTS: "871db1c876fd8d1e18f63236204675b2642de50eb708f10d8454f2542d446e5d",
    FEATURES: "35b6e1658f2283df15caa8b01e5f2be32ff59f9cc314721fceafbf88dec4b983",
}
DIM = 512


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stamp(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def verify_assets():
    """Rehash changed files. Share verification of unchanged Colab files across launches."""
    marker = ROOT / "runtime" / "gr-assets-verified.json"
    expected = {name: [sha, _stamp(DATA / name)] for name, sha in ASSETS.items()}
    previous = json.loads(marker.read_bytes()) if marker.exists() else {}
    if previous == expected:
        return
    for name, (sha, stamp) in expected.items():
        if previous.get(name) == [sha, stamp]:
            continue
        path = DATA / name
        if _sha(path) != sha or _stamp(path) != stamp:
            raise ValueError(f"GR-DUET asset mismatch: {name}")
    marker.parent.mkdir(exist_ok=True)
    tmp = marker.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(expected, sort_keys=True))
    tmp.replace(marker)


class Encoders(nn.Module):
    """Five released modules. No memory decoder, auxiliary scorer or world model."""
    encoders_only = True
    forward_text = vilmodel.GlocalTextPathNavCMT.forward_text
    forward_panorama_per_step = vilmodel.GlocalTextPathNavCMT.forward_panorama_per_step

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = vilmodel.BertEmbeddings(config)
        self.lang_encoder = vilmodel.LanguageEncoder(config)
        self.img_embeddings = vilmodel.ImageEmbeddings(config)
        self.global_encoder = vilmodel.GlobalMapEncoder(config)
        self.local_encoder = vilmodel.LocalVPEncoder(config)

    def forward_navigation_per_step(self, *args):
        raise RuntimeError("Call this encoder through evaluate.intercept(model, router, 3)")


def load_encoders(path, config_path, device):
    cfg = BertConfig.from_json_file(str(config_path))
    cfg.update(dict(num_l_layers=9, num_pano_layers=2, num_x_layers=4,
                    image_feat_size=DIM, angle_feat_size=4, obj_feat_size=0, obj_loc_size=3,
                    max_action_steps=100, graph_sprels=True, update_lang_bert=True,
                    output_attentions=True, use_lang2visn_attn=False))
    # Construct on meta to avoid consuming the new policy's RNG stream or allocating
    # a second copy of the backbone. All weights below are required by strict=True.
    with torch.device("meta"):
        model = Encoders(cfg)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    prefixes = tuple("bert." + name + "." for name, _ in model.named_children())
    state = {k.removeprefix("bert."): t for k, t in raw.items() if k.startswith(prefixes)}
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval().to(device)


class GSAFeatures:
    """Keep the full scan ID in the memory bank. Strip suffixes at HDF5 access only."""
    def __init__(self, path):
        self.db = h5py.File(path, "r")

    def __getitem__(self, key):
        scan, vp = key.rsplit("_", 1)
        # Same HDF5 lookup as Memoir/utils/data.py::ImageFeaturesDB.
        raw = self.db[scan.split("_", 1)[0] + "_" + vp][:, :DIM]
        if raw.shape != (36, DIM):
            raise ValueError(f"Bad GSA feature shape at {key}: {raw.shape}")
        return raw.astype(np.float32, copy=False)

    def close(self):
        self.db.close()


class GRExpert(Expert):
    """Reuse the observation graph and the text cache, with GSA's full text window."""
    def __init__(self, device):
        self.device = torch.device(device)
        verify_assets()
        self.dimension = DIM
        self.graph_type = GraphMap
        self.graphs = {}
        config = ROOT / "scale/bert-config.json"
        self.model = load_encoders(DATA / WEIGHTS, config, self.device)
        sources = [Path(__file__), config, ROOT / "scale/map_nav_src/models/graph_utils.py",
                   ROOT / "Memoir/vlnbert/vilmodel.py", ROOT / "Memoir/utils/ops.py",
                   ROOT / "Memoir/utils/transformer.py"]
        self.identity = dict(
            model="GR-DUET pretrained encoders, CLIP ViT-B/16", feature_dim=DIM,
            release_revision="4fb5ed6685645065b5cf637b6b2239183471c856",
            external_assets=ASSETS, max_instr_len=512,
            sources={str(p.resolve().relative_to(ROOT)): _sha(p) for p in sources},
            tensor_count=len(self.model.state_dict()),
            frozen_parameters=sum(p.numel() for p in self.model.parameters()),
            device_name=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else str(self.device))
        self.features = GSAFeatures(DATA / FEATURES)

    @torch.inference_mode()
    def scores(self, ob, g):
        # Keep candidate-first ordering, including repeated point IDs. A single
        # view direction can lead to multiple different neighboring viewpoints.
        vp = ob["viewpoint"]
        cand = ob["candidate"]
        nodes = [v["viewpointId"] for v in cand]
        idx = [int(v["pointId"]) for v in cand]
        used = set(idx)
        other = [j for j in range(36) if j not in used]
        img = self.features[ob["scan"] + "_" + vp]
        angles = [v["feature"][-4:] for v in cand] + [ob["feature"][j, -4:] for j in other]
        n = len(angles)
        loc = np.concatenate([np.stack(angles), np.ones((n, 3), dtype=np.float32)], axis=1)

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x), device=self.device, dtype=dtype).unsqueeze(0)

        nav = tensor([1] * len(idx) + [0] * len(other), torch.long)
        ctx, _ = self.model.forward_panorama_per_step(
            tensor(img[idx + other]), None, tensor(loc), nav, torch.tensor([n], device=self.device), None)
        g.update_node_embed(vp, ctx[0].mean(0), rewrite=True)
        for j, node in enumerate(nodes):
            if not g.graph.visited(node):
                g.update_node_embed(node, ctx[0, j])
        known = [v for v in g.node_positions if g.graph.distance(vp, v) < 1e4]
        if g.start_vp not in known:
            raise RuntimeError("Disconnected instruction graph")
        visited = [v for v in known if g.graph.visited(v)]
        unvisited = [v for v in known if not g.graph.visited(v)]
        keys = [None] + visited + unvisited
        glob = torch.stack([torch.zeros_like(ctx[0, 0])] + [g.get_node_embed(v) for v in keys[1:]])[None]
        pos = np.zeros((n + 1, 14), np.float32)
        pos[:, :7] = g.get_pos_fts(vp, [g.start_vp], ob["heading"], ob["elevation"])
        if nodes:
            pos[1:len(nodes) + 1, 7:] = g.get_pos_fts(vp, nodes, ob["heading"], ob["elevation"])
        glob_pos = g.get_pos_fts(vp, keys, ob["heading"], ob["elevation"])
        rel = np.zeros((len(keys), len(keys)), np.float32)
        for i in range(1, len(keys)):
            for j in range(1, i):
                rel[i, j] = rel[j, i] = g.graph.distance(keys[i], keys[j])
        txt, tm = self.text(tuple(int(v) for v in ob["instr_encoding"][:512]))
        result = self.model.forward_navigation_per_step(
            txt, tm, glob, tensor([g.node_step_ids.get(v, 0) for v in keys], torch.long), tensor(glob_pos),
            tensor([True] * len(keys), torch.bool), tensor(rel),
            tensor([False] + [True] * len(visited) + [False] * len(unvisited), torch.bool),
            [keys], torch.cat([torch.zeros_like(ctx[:, :1]), ctx], 1), tensor(pos),
            tensor([True] * (n + 1), torch.bool),
            tensor([True] * (len(idx) + 1) + [False] * len(other), torch.bool), None, [[None] + nodes])
        values = result["fused_logits"][0].detach().cpu().tolist()
        scores = {v: float(val) for v, val in zip(keys, values, strict=True) if v is None or v in unvisited}
        if not all(np.isfinite(val) for val in scores.values()):
            raise ValueError("Invalid GSA action score")
        return scores
