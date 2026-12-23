"""Verify a trusted full checkpoint on its original device without taking an optimizer step."""

import argparse
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--sha256", required=True, help="Digest from the trusted run record"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    import numpy as np
    import torch
    from train_gsa_rt import Learner, read, sha

    path = args.checkpoint
    if sha(path) != args.sha256:
        parser.error("Checkpoint digest differs from the trusted run record")
    tag = read(path.with_suffix(".json"))
    assert tag["file"] == path.name and tag["sha256"] == args.sha256
    assert tag["bytes"] == path.stat().st_size
    state = torch.load(path, map_location="cpu", weights_only=False)
    learner = Learner(state["config"]["seed"])
    step, elapsed = learner.resume(path, args.sha256)
    assert step == tag["step"] == state["step"] and elapsed == state["elapsed"]

    assert torch.equal(torch.get_rng_state(), state["cpu"])
    assert torch.equal(torch.cuda.get_rng_state(), state["gpu"])
    assert random.getstate() == state["random"]
    rng = np.random.get_state()
    saved = state["numpy"]
    assert (
        rng[0] == saved[0] and np.array_equal(rng[1], saved[1]) and rng[2:] == saved[2:]
    )
    for stream, (pos, order) in zip(learner.streams, state["stream"], strict=True):
        assert stream.pos == pos and np.array_equal(stream.perm, order)

    for name, tensor in learner.net.state_dict().items():
        assert torch.equal(tensor.cpu(), state["router"][name]), name
    current = learner.opt.state_dict()
    assert current["param_groups"] == state["optimizer"]["param_groups"]
    slots = state["optimizer"]["state"]
    assert slots and current["state"].keys() == slots.keys()
    for index, slot in current["state"].items():
        assert int(slot["step"].item()) == step and slot.keys() == slots[index].keys()
        for key, value in slot.items():
            assert torch.equal(value.cpu(), slots[index][key]), (index, key)
    print(
        f"Verified step {step}, {len(slots)} optimizer entries, "
        f"{len(state['router'])} policy tensors and {len(learner.streams)} samplers"
    )


if __name__ == "__main__":
    main()
