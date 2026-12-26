"""Packing must preserve the reference rollout's valid observations and RNG draws."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch
from torch import nn

from mac_device import batches
from mps.packing import PackedBatch, PackedRouter, bucket, buffers
from test_mac_device import load_policy


class View:
    def __init__(self, nodes, actions, candidates, views, t):
        self.all = range(nodes)
        self.acts = range(actions)
        self.local = range(candidates)
        self.ids = np.arange(views) % 36
        self.t = t

    def fill(self, i, b):
        m, n, a, k = len(self.ids), len(self.all), len(self.acts), len(self.local)
        b["id"][i, :m] = self.ids
        b["nav"][i, : k - 1] = 1
        for key, size in (("vp", m + 1), ("gm", n), ("valid", a), ("lm", k)):
            b[key][i, :size] = True
        b["pos"][i, :n, 0] = np.arange(n)
        b["selected"][i, :a] = np.arange(a)
        b["dist"][i, :n, :n] = np.abs(np.arange(n)[:, None] - np.arange(n))
        b["mapping"][i, 1, 0, 0] = 1
        b["mapping"][i, 2, self.t, 1] = 1
        b["d"][i, 1] = 1
        b["a"][i, 1, 1] = True


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.token_type_embeddings = nn.Embedding(2, 768)
        m = self.img_embeddings = nn.Module()
        m.img_linear = nn.Linear(512, 768)
        m.img_layer_norm = nn.LayerNorm(768)
        m.loc_linear = nn.Linear(7, 768)
        m.loc_layer_norm = nn.LayerNorm(768)
        m.nav_type_embedding = nn.Embedding(2, 768)
        m.layer_norm = nn.LayerNorm(768)
        m.pano_encoder = None

    def forward_text(self, ids, mask):
        return ids.float().unsqueeze(-1).expand(-1, -1, 768) * 0.01

    def forward_panorama_per_step(self, y, unused, loc, nav, lens, obj):
        m = self.img_embeddings
        codes = m.img_layer_norm(m.img_linear(y)) + m.loc_layer_norm(m.loc_linear(loc))
        codes = (
            codes
            + m.nav_type_embedding(nav)
            + self.embeddings.token_type_embeddings(torch.ones(1, 1, dtype=torch.long))
        )
        return m.layer_norm(codes), torch.arange(y.shape[1])[None, :] < lens[:, None]


def encode(model, txt, tm, glob, step, pos, gm, dist, visited, local, loc_pos, vp):
    return glob + txt[:, :1], local


def reference():
    source = Path(__file__).resolve().parents[1] / "src/batch.py"
    with patch.dict(
        sys.modules,
        batch=SimpleNamespace(__file__=str(source)),
        evaluate=SimpleNamespace(encode_batch=encode),
        planner=SimpleNamespace(ANGLE={}, R=0.5, angle=None),
    ):
        return batches("cpu")


class PackingTests(unittest.TestCase):
    def test_capacity_expands(self):
        self.assertEqual([bucket(n, "text") for n in (79, 80, 81)], [80, 80, 160])
        b, a, k = buffers([View(35, 25, 10, 41, 0)], 2, 15, 16)
        self.assertEqual((a, k), (25, 10))
        self.assertEqual(b["mapping"].shape, (2, 64, 15, 16))
        self.assertEqual(b["a"].shape, (2, 48, 16))
        self.assertEqual(b["vp"].shape, (2, 81))
        self.assertEqual(b["valid"].sum(dim=1).tolist(), [25, 1])
        self.assertTrue(b["vp"][:, 1:].any(dim=1).all())
        with self.assertRaises(ValueError):
            buffers([View(35, 25, 17, 41, 0)], 2, 15, 16)

    def test_live_slots_and_dropout_match_unpadded_rollout(self):
        torch.manual_seed(42)
        ref = reference()
        fast = PackedBatch(ref, "cpu", "cpu")
        m = Encoder().eval()
        seq = [list(range(78 + i)) for i in range(8)]
        text = ref.text_emb(m, seq)
        expanded = fast.text_emb(m, seq)
        hist = torch.zeros(8, 15, 16, 768)
        alt = hist.clone()
        for t, slots in enumerate((list(range(8)), [1, 4, 7], [7])):
            states = [View(13 + i, 5 + i, 5, 36 + i % 2, t) for i in slots]
            raw = torch.randn(len(states), 36, 512)
            rng = torch.get_rng_state()
            target = ref.features(m, states, raw, *text, hist, slots, t, 0.4)
            after = torch.get_rng_state()
            torch.set_rng_state(rng)
            actual = fast.features(m, states, raw, *expanded, alt, slots, t, 0.4)
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
            for key, value in target.items():
                if key in ("text", "tm"):
                    self.assertFalse(actual["tm"][:, value.size(1) :].any())
                    actual[key] = actual[key][:, : value.size(1)]
                torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-4)

    def test_cropping_excludes_dummy_gradients(self):
        net = load_policy("cpu")
        net.zero_grad(set_to_none=True)
        data = dict(
            text=torch.randn(4, 7, 768),
            tm=torch.ones(4, 7, dtype=torch.bool),
            g=torch.randn(4, 6, 768, requires_grad=True),
            gm=torch.ones(4, 6, dtype=torch.bool),
            l=torch.randn(4, 3, 768),
            lm=torch.ones(4, 3, dtype=torch.bool),
            a=torch.zeros(4, 6, 3, dtype=torch.bool),
            d=torch.full((4, 6), -1),
            p=torch.randn(4, 6, 7),
            dist=torch.zeros(4, 6, 6),
        )
        data["gm"][:, 4:] = False
        out = PackedRouter(net)(dict(packed=data, gm=data["gm"][:3, :4]))["f"]
        self.assertEqual(tuple(out.shape), (3, 4))
        out.sum().backward()
        grad = data["g"].grad
        self.assertEqual(float(grad[3].abs().sum()), 0)
        self.assertEqual(float(grad[:3, 4:].abs().sum()), 0)
        self.assertGreater(float(grad[:3, :4].abs().sum()), 0)
