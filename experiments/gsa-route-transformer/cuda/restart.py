"""Complete local FarStop checkpoints, reusing immutable anneal tensors by SHA."""

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import torch

from arrival_state import checkpoint, names, unpack
from refit import load_rng, require, sha


def config(job, cfg):
    setting = {
        k: v
        for k, v in cfg.items()
        if k not in ("steps", "mode", "resume", "profile", "start")
    }
    return dict(
        arm="cuda-" + cfg["layout"], base=job.config, names=names(job), training=setting
    )


def budget(folder):
    if shutil.disk_usage(folder).free < 128 * 1024**2:
        raise OSError("insufficient checkpoint headroom")
    fs = subprocess.check_output(
        ["findmnt", "-n", "-T", str(folder), "-o", "FSTYPE"], text=True
    ).strip()
    require(fs in ("ext4", "tmpfs"), "use an independent Linux directory")
    if fs == "ext4":
        require(folder.stat().st_dev == Path("/").stat().st_dev, "expected WSL root")
        host = Path(os.environ["GSA_HOST_VOLUME"])
        require(host.is_mount() and host.resolve() == host, "unmounted host")
        image = host / "wsl/Ubuntu-24.04/ext4.vhdx"
        require(
            image.is_file() and image.stat().st_ino == int(os.environ["GSA_VHD_INODE"]),
            "backing image",
        )
        require(
            os.statvfs(folder).f_fsid == int(os.environ["GSA_ROOT_FSID"], 0),
            "filesystem identity",
        )
        if shutil.disk_usage(host).free < 2100000000 + 48000000:
            raise OSError("insufficient host checkpoint reserve")


def save(folder, job, cfg, elapsed):
    budget(folder)
    from pipeline import immutable

    params = config(job, cfg)
    immutable(folder / "config.json", params)
    checkpoint(folder, job, Path(os.environ["F"]), params, elapsed)
    return json.loads((folder / f"step-{job.step - 320:05d}.json").read_bytes())


def restore(job, cfg, path, digest):
    require(
        path.is_file() and path.suffix == ".pt" and digest,
        "checkpoint and SHA required",
    )
    record = json.loads(path.with_suffix(".json").read_bytes())
    require(
        record["sha256"] == digest
        and record["file"] == path.name
        and record["config_sha256"] == sha(path.parent / "config.json")
        and record["bytes"] == path.stat().st_size,
        "checkpoint metadata",
    )
    ck = unpack(Path(os.environ["F"]), path, digest)
    require(
        ck["config"]
        == config(job, cfg)
        == json.loads((path.parent / "config.json").read_bytes()),
        "checkpoint identity",
    )
    require(
        ck["step"] == record["step"]
        and ck["names"] == names(job)
        and ck["arm"] == record["arm"] == ck["config"]["arm"]
        and ck["fork_sampler"] is None
        and ck["effect_totals"] == record["effect_totals"],
        "checkpoint protocol",
    )
    require(ck["counts"] == dict(router=1864129, graph=0, language=0), "gradient scope")
    # job still holds the frozen encoder and the original reference from the
    # hash-verified parent. Its frozen optimizer slots were joined by unpack.
    job.net.load_state_dict(ck["router"], strict=True)
    job.opt.load_state_dict(ck["optimizer"])
    job.memory.load_state_dict(ck["memory"])
    job.result = Counter(ck["effect_totals"])
    job.step = 320 + ck["step"]
    load_rng(job.learner, job.action_rng, ck)
    require(job.memory.clock == job.step + 1536, "training clock")
    require(torch.equal(torch.cuda.get_rng_state(), ck["gpu"]), "CUDA RNG")
    return ck["step"], ck["elapsed"]


class Decisions:
    """Digest visited slots, panos, legal actions and labels in chronological order."""

    def __init__(self, memory):
        self.events = []
        fn = memory.correct

        def log(slot, state, label, distances, goal, teacher):
            y = fn(slot, state, label, distances, goal, teacher)
            self.events.append((slot, state.scan, state.v, tuple(state.acts), y))
            return y

        memory.correct = log

    def take(self, n):
        import hashlib

        require(len(self.events) == n, "missing decision record")
        digest = hashlib.sha256(
            json.dumps(self.events, separators=(",", ":")).encode()
        ).hexdigest()
        self.events.clear()
        return digest
