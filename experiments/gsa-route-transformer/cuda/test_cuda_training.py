"""Small checks in the GSA training environment. No assets or rollouts required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from anchor_loss import WEIGHT, masked_anchor
from farstop_loss import FarStop
from fast import hard_stop, objective
from fork_plan import RECIPE
from fork_signals import ranking
from halfstop_loss import near_ce
from native_shape import freeze_casts
from panels import fill, layout
from probe_shapes import LAYOUTS, dims, pad
from restart import Decisions
from router_graph import capacity, fits, stage
from verify import same


class LossTests(unittest.TestCase):
    def test_hard_stop_ties_forced_and_horizon(self):
        neg = -torch.inf
        x = torch.tensor(
            [
                [1.0, 0.0, neg],
                [1.0, 0.0, neg],
                [9.0, neg, neg],
                [1.0, 0.0, neg],
                [1.0, 0.0, neg],
                [8.0, 0.0, neg],
            ],
            requires_grad=True,
        )
        slots = [0, 6, 7, 0, 6, 0]
        times = [0, 0, 0, 1, 1, 14]
        roles = [-1] * len(slots)
        orig = FarStop(RECIPE["teacher_weight"])
        orig.add(x[:3], slots[:3], roles[:3])
        orig.add(x[3:5], slots[3:5], roles[3:5])
        y, n, high = orig.finish(x)
        z, count, positive = hard_stop(x, slots, roles, times)
        self.assertEqual((n, high), (int(count), int(positive)))
        self.assertEqual((n, high), (2, 2))
        torch.testing.assert_close(y, z)
        a, b = [torch.autograd.grad(loss, x)[0] for loss in (y, z)]
        torch.testing.assert_close(a, b)
        self.assertEqual(torch.count_nonzero(b[2:]), 0)

    def test_empty_stop_has_gradient_path(self):
        for width, role in [(1, -1), (3, 0), (2, 1)]:
            x = torch.ones(1, width, requires_grad=True)
            z, n, h = hard_stop(x, [0], [role], [0])
            self.assertEqual((float(z), int(n), int(h)), (0.0, 0, 0))
            self.assertEqual(torch.count_nonzero(torch.autograd.grad(z, x)[0]), 0)

    def test_joint_loss_and_grad(self):
        g = torch.Generator().manual_seed(44)
        x = torch.randn(7, 5, generator=g, requires_grad=True)
        parent = torch.randn(7, 5, generator=g)
        widths = [5, 2, 1, 4, 2, 3, 1]
        valid = torch.arange(5)[None, :] < torch.tensor(widths)[:, None]
        slots = [0, 2, 4, 5, 7, 0, 5]
        ts = [0] * 5 + [1] * 2
        gold = [1, 1, 0, 2, 0, 2, 0]
        roles = [-1, 0, 0, -1, 1, -1, 0]
        allowed = [[3, 4], [], [], [3], [], [1], []]
        actual, stats = objective(x, parent, valid, slots, ts, gold, roles, allowed)
        self.assertTrue(torch.isfinite(stats).all())
        far = FarStop(RECIPE["teacher_weight"])
        total = 0.0
        for row, width, nt in [(slice(0, 5), 5, 2), (slice(5, 7), 3, 1)]:
            m = valid[row, :width]
            label = torch.tensor(gold[row])
            y = x[row, :width].masked_fill(~m, -torch.inf)
            far.add(y, slots[row], roles[row])
            z = parent[row, :width]
            p = ranking(y, label, allowed[row])
            ce, _ = near_ce(y, z, m, label, roles[row])
            kl, _ = masked_anchor(y, z, m, label)
            aux = ce + RECIPE["rank_weight"] * p + WEIGHT * kl
            total = (
                total + (RECIPE["teacher_weight"] * aux[:nt].sum() + aux[nt:].sum()) / 4
            )
        expect = total + 0.25 * far.finish(x)[0]
        torch.testing.assert_close(actual, expect)
        u, v = [torch.autograd.grad(loss, x)[0] for loss in (actual, expect)]
        torch.testing.assert_close(u, v)
        self.assertEqual(torch.count_nonzero(u[~valid]), 0)


class BufferTests(unittest.TestCase):
    def test_shape_probe_preserves_valid_rows(self):
        x = {
            k: torch.ones(
                sh, dtype=torch.bool if k in ("tm", "gm", "lm") else torch.float32
            )
            for k, sh in capacity(2).items()
        }
        maxima = (4, 88, 43, 18)
        for axes in LAYOUTS:
            y = pad(x, maxima, axes)
            expected = tuple(
                hi if letter in axes else old
                for old, hi, letter in zip(dims(x), maxima, "BTAL", strict=True)
            )
            self.assertEqual(dims(y), expected)
            for k, z in y.items():
                self.assertTrue(
                    torch.equal(z[tuple(slice(n) for n in x[k].shape)], x[k])
                )
            for k in ("tm", "gm", "lm"):
                self.assertEqual(int(y[k].sum()), x[k].numel() + expected[0] - 2)
            self.assertTrue((y["d"][2:] == -1).all())

    def test_staging_reuses_buffers(self):
        sizes = capacity(8)
        fields = ("tm", "lm", "gm", "d", "dist")
        limits = {k: sizes[k] for k in fields}
        dst = {
            k: torch.ones(v, dtype=torch.bool if k.endswith("m") else torch.int64)
            for k, v in limits.items()
        }
        src = {k: a[:2, :3].clone() for k, a in dst.items()}
        self.assertTrue(fits(src, limits))
        self.assertFalse(fits(src, {**limits, "tm": (1, 80)}))
        stage(dst, src)
        for k in ("tm", "lm", "gm"):
            self.assertTrue(dst[k][2:, 0].all())
            self.assertFalse(dst[k][:2, 3:].any())
            self.assertFalse(dst[k][2:, 1:].any())
        self.assertTrue((dst["d"][:, 3:] == -1).all())
        self.assertFalse(dst["dist"][2:].any())

    def test_cache_expiry(self):
        from frozen_layers import LanguageCache

        cache = LanguageCache()
        cache.begin([0, 1, 2], 0)
        cache.keys[0] = True
        cache.begin([0, 1, 2], 1)
        self.assertTrue(cache.keys)
        cache.begin([0, 2], 2)
        self.assertFalse(cache.keys)
        cache.keys[0] = True
        cache.begin([0, 2], 0)
        self.assertFalse(cache.keys)
        self.assertEqual(cache.reuses, 1)

    def test_panel_rows(self):
        b = {k: np.zeros(v, dt) for k, (dt, v) in layout(4).items()}
        states = [Mock(), Mock()]
        fill(b, states, [20, 21], [7, 3], 5)
        self.assertEqual(list(b["rows"]), [7, 3, 0, 1])
        self.assertEqual(list(b["where"]), [110, 50, 5, 20])
        self.assertTrue(b["valid"][2:, 0].all())
        with self.assertRaises(ValueError):
            fill(b, states, [20, 21], [3, 3], 5)

    def test_no_trainable_cache(self):
        with self.assertRaises(ValueError):
            freeze_casts(torch.nn.Linear(2, 2).eval())

    def test_decision_digest(self):
        m = SimpleNamespace(correct=lambda *a: 1)
        rec = Decisions(m)

        def observe(v):
            m.correct(
                5, SimpleNamespace(scan="A", v=v, acts=[None, "b"]), 1, {}, None, False
            )
            return rec.take(1)

        self.assertEqual(observe("a"), observe("a"))
        self.assertNotEqual(observe("a"), observe("c"))
        with self.assertRaises((ValueError, RuntimeError)):
            rec.take(1)

    def test_resume_structure(self):
        a = [np.array([1, 2]), dict(m=torch.ones(2))]
        self.assertTrue(same(a, a))
        self.assertFalse(same(a, [a[0], dict(m=a[1]["m"].double())]))
        self.assertFalse(same(a, [np.array([2, 1]), a[1]]))


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA runtime")
class FrozenTests(unittest.TestCase):
    @torch.no_grad()
    def test_scripted_repeated_dynamic_lengths(self):
        from transformers import BertConfig
        from vlnbert.vilmodel import GraphLXRTXLayer
        from frozen_layers import layers, parameters, projections

        torch.manual_seed(627)
        m = GraphLXRTXLayer(BertConfig()).eval().requires_grad_(False).cuda()
        weights = [parameters(m, freeze_casts(m))]
        for n, t, v in ((8, 46, 10), (8, 46, 10), (1, 55, 3), (4, 19, 17)):
            ctx = torch.randn(n, t, 768, device="cuda")
            img = torch.randn(n, v, 768, device="cuda")
            tm = torch.zeros(n, 1, 1, t, device="cuda")
            tm[:, :, :, -2:] = -10000
            vm = torch.randn(n, 1, v, v, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native = m(ctx, tm, img, vm)
            with torch.jit.optimized_execution(False):
                result = layers(ctx, tm, img, vm, weights)
                reuse = layers(ctx, tm, img, vm, weights, projections(ctx, weights))
            torch.testing.assert_close(native, result, rtol=0, atol=0)
            torch.testing.assert_close(native, reuse, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
