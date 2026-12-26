"""Immutable, SHA-addressed local checkpoints. Never fall back to a fresh run."""

import fcntl
import hashlib
import json
import os
import random
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, obj):
    line = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x") as out:
        out.write(line + "\n")
        out.flush()
        os.fsync(out.fileno())


@contextmanager
def run_directory(root: Path, identity, resume):
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / "run.lock").open("r+" if resume else "x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "identity.json"
        if resume:
            if json.loads(manifest.read_bytes()) != identity:
                raise ValueError("run identity changed")
        else:
            write_json(manifest, identity)
        yield


def snapshot(trial, identity):
    _, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(
        identity=identity,
        step=trial.step,
        router=trial.net.state_dict(),
        anchor=trial.anchor.state_dict(),
        optimizer=trial.opt.state_dict(),
        sampler=trial.data.state_dict(),
        memory=trial.memory.state_dict(),
        python=random.getstate(),
        numpy=(keys.tolist(), pos, has_gauss, cached),
        torch_cpu=torch.get_rng_state(),
        actions=trial.action_rng.get_state(),
        mps=torch.mps.get_rng_state() if trial.device == "mps" else None,
    )


def check(state, identity, step):
    if step <= 0 or state["step"] != step or state["identity"] != identity:
        raise ValueError("checkpoint identity or step mismatch")
    if state["memory"]["clock"] != step or state["sampler"]["counts"] != [
        8 * ((step + 1) // 2),
        8 * (step // 2),
    ]:
        raise ValueError("inconsistent training clocks")
    opt = state["optimizer"]
    (group,) = opt["param_groups"]
    ids = group["params"]
    if len(ids) != len(state["router"]) or set(opt["state"]) != set(ids):
        raise ValueError("incomplete optimizer")
    for i, (name, param) in zip(ids, state["router"].items(), strict=True):
        slot = opt["state"][i]
        if slot["step"].item() != step:
            raise ValueError("AdamW step mismatch")
        for value in (
            param,
            state["anchor"][name],
            slot["exp_avg"],
            slot["exp_avg_sq"],
        ):
            if (
                value.shape != param.shape
                or value.dtype != param.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid state for {name}")


def save(root, trial, identity):
    if shutil.disk_usage(root).free < 1024**3:
        raise OSError("less than 1 GiB available, refusing to write a new checkpoint")
    # Publish the verified .pt and its digest together. An interrupted write
    # leaves only a hidden staging directory and cannot shadow a valid step.
    dest = root / f"step-{trial.step:08d}"
    if dest.exists():
        raise FileExistsError(dest)
    staging = Path(tempfile.mkdtemp(prefix=".writing-", dir=root))
    path = staging / "state.pt"
    with path.open("xb") as file:
        torch.save(snapshot(trial, identity), file)
        file.flush()
        os.fsync(file.fileno())
    digest = sha(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(state, identity, trial.step)
    marker = dict(step=trial.step, sha256=digest, bytes=path.stat().st_size)
    write_json(staging / "checkpoint.json", marker)
    staging.rename(dest)
    return marker


def restore(root, trial, identity, expected):
    steps = sorted(root.glob("step-*"))
    if not steps:
        raise ValueError("no complete checkpoint")
    last = steps[-1]
    meta = json.loads((last / "checkpoint.json").read_bytes())
    path = last / "state.pt"
    if (
        last.stem != f"step-{meta['step']:08d}"
        or meta["sha256"] != expected
        or path.stat().st_size != meta["bytes"]
        or sha(path) != expected
    ):
        raise ValueError("latest checkpoint does not match requested SHA-256")
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(state, identity, meta["step"])
    trial.net.load_state_dict(state["router"], strict=True)
    trial.anchor.load_state_dict(state["anchor"], strict=True)
    trial.opt.load_state_dict(state["optimizer"])
    trial.memory.load_state_dict(state["memory"])
    trial.data.load_state_dict(state["sampler"])
    random.setstate(state["python"])
    np.random.set_state(("MT19937", *state["numpy"]))
    torch.set_rng_state(state["torch_cpu"])
    trial.action_rng.set_state(state["actions"])
    if trial.device == "mps":
        torch.mps.set_rng_state(state["mps"])
    trial.step = state["step"]
