"""Offline controls for diagnostic layouts. No on-disk training assets required."""

from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mac_device import load_policy

with patch.object(sys, "path", [str(Path(__file__).parent / "tools"), *sys.path]):
    from layouts import bucket_graph, configure
    from profile_train import Phases


class ProfileTests(unittest.TestCase):
    def test_padded_policy(self):
        torch.manual_seed(627)
        model = load_policy("cpu")
        x = dict(
            text=torch.randn(3, 9, 768),
            tm=torch.ones(3, 9, dtype=torch.bool),
            g=torch.randn(3, 6, 768),
            gm=torch.ones(3, 6, dtype=torch.bool),
            l=torch.randn(3, 5, 768),
            lm=torch.ones(3, 5, dtype=torch.bool),
            d=torch.randint(-1, 4, (3, 6)),
            a=torch.rand(3, 6, 5) > 0.5,
            p=torch.randn(3, 6, 7),
            dist=torch.rand(3, 6, 6),
        )
        x["gm"][1, 4:] = False
        x["lm"][0, 4:] = False
        x["tm"][2, 3:] = False
        expected = model(x)["f"][x["gm"]]
        expected.sum().backward()
        reference = torch.nn.utils.parameters_to_vector(
            [p.grad for p in model.parameters()]
        )
        model.zero_grad(set_to_none=True)
        trial = SimpleNamespace(
            net=model,
            anchor=load_policy("cpu"),
            batch=SimpleNamespace(features=lambda: dict(x)),
        )
        configure(trial, "fixed")
        packed = trial.batch.features()
        self.assertEqual(tuple(packed["packed"]["a"].shape), (8, 24, 16))
        result = trial.net(packed)["f"][x["gm"]]
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        result.sum().backward()
        actual = torch.nn.utils.parameters_to_vector(
            [p.grad for p in model.parameters()]
        )
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)

    def test_graph_bucket_grows_and_crops(self):
        def check(
            model, text, tm, img, step, pos, gm, dist, visited, local, loc_pos, lm
        ):
            self.assertEqual(tuple(dist.shape), (8, 64, 64))
            self.assertEqual(tuple(tm.shape), (8, 160))
            self.assertEqual(tuple(lm.shape), (8, 40))
            self.assertTrue(all(mask.any(1).all() for mask in (gm, lm, tm)))
            self.assertFalse(gm[:2, 35:].any())
            return img, local

        module = SimpleNamespace(encode_batch=check)
        trial = SimpleNamespace(batch=SimpleNamespace(evaluate=module))
        bucket_graph(trial)
        self.assertIs(module.encode_batch, check)
        mask = torch.ones(2, 35, dtype=torch.bool)
        g = torch.randn(2, 35, 7)
        local = torch.randn(2, 38, 9)
        a, b = trial.batch.evaluate.encode_batch(
            None,
            torch.randn(2, 81, 5),
            torch.ones(2, 81, dtype=torch.bool),
            g,
            mask.long(),
            g,
            mask,
            torch.randn(2, 35, 35),
            mask,
            local,
            local,
            torch.ones(2, 38, dtype=torch.bool),
        )
        self.assertTrue(torch.equal(a, g) and torch.equal(b, local))

    def test_exclusive_time(self):
        phases = Phases("cpu")
        obj = SimpleNamespace(child=lambda: 3)
        obj.parent = lambda: obj.child() + 1
        with (
            ExitStack() as stack,
            patch("profile_train.time.perf_counter_ns", side_effect=[10, 15, 25, 40]),
        ):
            phases.watch(stack, obj, "parent", "full")
            phases.watch(stack, obj, "child", "part")
            self.assertEqual(obj.parent(), 4)
        self.assertEqual(phases.wall, {"full": 20, "part": 10})
        self.assertEqual(obj.parent(), 4)
        self.assertEqual(phases.calls, {"full": 1, "part": 1})
