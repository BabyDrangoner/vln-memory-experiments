"""Restore the complete trainable state or fail before taking another step."""

import copy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

import mac_checkpoint as ck


def trial():
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model(torch.ones(3)).sum().backward()
    opt.step()
    data, memory = Mock(), Mock()
    data.state_dict.return_value = dict(counts=[8, 0])
    memory.state_dict.return_value = dict(clock=1)
    return SimpleNamespace(
        net=model,
        anchor=copy.deepcopy(model),
        opt=opt,
        memory=memory,
        data=data,
        action_rng=torch.Generator().manual_seed(627),
        step=1,
        device="cpu",
    )


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.config = {"device": "cpu", "seed": 627}
        self.trial = trial()
        with ck.run_directory(self.root, self.config, None):
            self.sha = ck.save(self.root, self.trial, self.config)["sha256"]

    def test_replay(self):
        def sample(t):
            return (
                random.random(),
                np.random.rand(),
                torch.rand(()).item(),
                torch.rand((), generator=t.action_rng).item(),
            )

        expected = sample(self.trial)
        t = trial()
        with ck.run_directory(self.root, self.config, self.sha):
            ck.restore(self.root, t, self.config, self.sha)
        self.assertEqual(sample(t), expected)
        self.assertTrue(torch.equal(t.net.weight, self.trial.net.weight))
        self.assertTrue(torch.equal(t.anchor.bias, self.trial.anchor.bias))
        self.assertTrue(
            torch.equal(
                t.opt.state[t.net.weight]["exp_avg"],
                self.trial.opt.state[self.trial.net.weight]["exp_avg"],
            )
        )
        t.memory.load_state_dict.assert_called_once_with({"clock": 1})
        t.data.load_state_dict.assert_called_once_with({"counts": [8, 0]})

    def test_no_overwrite_or_identity_drift(self):
        with (
            self.assertRaises(FileExistsError),
            ck.run_directory(self.root, self.config, None),
        ):
            pass
        with (
            self.assertRaises(ValueError),
            ck.run_directory(self.root, dict(self.config, seed=628), self.sha),
        ):
            pass
        with self.assertRaises(FileExistsError):
            ck.save(self.root, self.trial, self.config)
        with self.assertRaises(ValueError):
            ck.restore(self.root, self.trial, self.config, "0" * 64)

    def test_damaged_checkpoint_and_missing_slots(self):
        state = ck.snapshot(self.trial, self.config)
        state["optimizer"]["state"].pop(0)
        with self.assertRaises(ValueError):
            ck.check(state, self.config, 1)
        path = self.root / "step-00000001/state.pt"
        with path.open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            ck.restore(self.root, self.trial, self.config, self.sha)
