"""Offline checks using the released Router and batch helpers."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from mac_device import batches, router

GSA = Path(__file__).resolve().parents[1]


def load_policy(device):
    spec = spec_from_file_location(
        "model", GSA.parent / "route-transformer/src/model.py"
    )
    model = module_from_spec(spec)
    spec.loader.exec_module(model)
    with patch.dict(sys.modules, model=model):
        return router(device)


class DeviceTests(unittest.TestCase):
    def test_isolated_batches(self):
        original = SimpleNamespace(__file__=str(GSA / "src/batch.py"), asgpu=object())
        planner = SimpleNamespace(ANGLE={}, R=0.5, angle=None)
        marker = original.asgpu
        with patch.dict(
            sys.modules, batch=original, planner=planner, evaluate=object()
        ):
            local = batches("cpu")
            self.assertIs(sys.modules["batch"], original)
            self.assertIs(original.asgpu, marker)
        self.assertIs(local.text_emb.__wrapped__.__globals__["asgpu"], local.asgpu)
        a = np.array([False, True])
        torch.testing.assert_close(local.asgpu(a), torch.from_numpy(a))

    def test_cpu_router(self):
        net = load_policy("cpu")
        self.assertTrue(net.training)
        self.assertEqual(
            sum(p.numel() for p in net.parameters() if p.requires_grad), 1864129
        )
        for name in ("g_read", "l_read"):
            self.assertFalse(hasattr(net, name))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_router_gradients(self):
        cpu, mps = load_policy("cpu"), load_policy("mps")
        mps.load_state_dict(cpu.state_dict(), strict=True)
        x = torch.randn(8, 5, 768)
        grad = torch.randn_like(x)
        a = cpu.local_token[0](x)
        b = mps.local_token[0](x.to("mps"))
        torch.testing.assert_close(a, b.cpu(), atol=2e-5, rtol=2e-5)
        a.backward(grad)
        b.backward(grad.to("mps"))
        for p, q in zip(
            cpu.local_token[0].parameters(),
            mps.local_token[0].parameters(),
            strict=True,
        ):
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
