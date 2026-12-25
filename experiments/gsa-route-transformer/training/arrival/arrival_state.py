"""Complete training state split between a pinned read-only base and per-trial tensors."""

import os
import torch
from pipeline import check, immutable, sha
from preserve_plan import PARENT, BEGIN, previous
from continue_train import weights
from refit import save_rng
from tour_train import TourMemory


def names(job):
    keys = {id(p): "router." + name for name, p in job.net.named_parameters()}
    keys.update({id(p): "encoder." + name for name, p in job.model.named_parameters()})
    return {
        label: [keys[id(p)] for p in params] for label, params in job.groups.items()
    }


def ids(opt):
    return {g["name"]: list(g["params"]) for g in opt["param_groups"]}


def same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.detach().cpu(), b.detach().cpu())
    )


def assemble(base, delta):
    check(
        base["arm"] == "anneal"
        and base["step"] == BEGIN
        and base["config"] == delta["config"]["base"],
        "inventoried ancestor",
    )
    check(delta["branch"] == "adapt" and delta["parent"] == PARENT, "wrong frozen part")
    ref = base["optimizer"]
    opt = delta["optimizer"]
    idx = ids(ref)
    check(
        ids(opt) == idx
        and set(idx) == {"router", "graph", "language"}
        and set(opt["state"]) == set(idx["router"]),
        "optimizer mapping",
    )
    check(
        set(delta["router"]) == set(base["router"])
        and all(
            v.shape == base["router"][k].shape and torch.isfinite(v).all()
            for k, v in delta["router"].items()
        ),
        "router",
    )
    k = delta["step"]
    check(
        delta["scheduler_step"] == 1856 + k and delta["trained_steps"] == 41856 + k,
        "clock",
    )
    check(
        all(
            delta[key] is not None
            for key in (
                "action_rng",
                "stream",
                "random",
                "cpu",
                "gpu",
                "numpy",
                "names",
            )
        ),
        "missing stream",
    )
    mem = TourMemory(base["memory"]["scans"])
    mem.load_state_dict(delta["memory"])
    check(mem.clock == 1856 + k and len(mem.scans) == 49, "memory")
    merged = {**ref["state"], **opt["state"]}
    for key in idx["router"]:
        val = merged[key]
        check(
            int(val["step"]) == 41856 + k
            and set(val) == set(ref["state"][key])
            and all(
                v.shape == ref["state"][key][n].shape and torch.isfinite(v).all()
                for n, v in val.items()
            ),
            "optimizer",
        )
    return dict(delta, optimizer=dict(opt, state=merged), encoder=base["encoder"])


def unpack(fork, file, checksum):
    return assemble(weights(*previous(fork, BEGIN)), weights(file, checksum))


def check_frozen(job, base, opt):
    current = job.model.state_dict()
    check(
        not job.model.training
        and all(not p.requires_grad and p.grad is None for p in job.model.parameters()),
        "encoder gradient",
    )
    check(all(same(current[n], v) for n, v in base["encoder"].items()), "encoder drift")
    ref = base["optimizer"]
    check(ids(ref) == ids(opt), "group membership")
    for label in ("graph", "language"):
        for k in ids(ref)[label]:
            a, b = ref["state"][k], opt["state"][k]
            check(
                set(a) == set(b) and all(same(a[n], b[n]) for n in a),
                "frozen moments changed",
            )


def checkpoint(out, job, fork, config, elapsed):
    k = job.step - BEGIN
    name = f"step-{k:05d}"
    file = out / (name + ".pt")
    temp = out / (name + ".partial")
    check(
        not file.exists() and not file.with_suffix(".json").exists(),
        "immutable checkpoint",
    )
    opt = job.opt.state_dict()
    base = weights(*previous(fork, BEGIN))
    check_frozen(job, base, opt)
    part = dict(opt, state={i: opt["state"][i] for i in ids(opt)["router"]})
    delta = dict(
        config=config,
        arm=config["arm"],
        step=k,
        scheduler_step=1856 + k,
        trained_steps=41856 + k,
        branch="adapt",
        parent=PARENT,
        elapsed=elapsed,
        names=names(job),
        optimizer=part,
        router=job.net.state_dict(),
        memory=job.memory.state_dict(),
        effect_totals=dict(job.result),
        counts=job.counts,
        fork_sampler=None,
        **save_rng(job.learner, job.action_rng),
    )
    with temp.open("xb") as f:
        torch.save(delta, f)
        f.flush()
        os.fsync(f.fileno())
    h = sha(temp)
    state = assemble(base, weights(temp, h))
    check(
        state["config"] == config
        and state["names"] == names(job)
        and state["step"] == k
        and state["effect_totals"] == dict(job.result),
        "readback",
    )
    for key in ("action_rng", "cpu", "gpu"):
        check(same(state[key], delta[key]), "random state")
    check(
        all(same(v, state["router"][n]) for n, v in delta["router"].items()),
        "parameter restore",
    )
    check(
        all(
            same(v, state["optimizer"]["state"][i][n])
            for i, items in part["state"].items()
            for n, v in items.items()
        ),
        "moment restore",
    )
    check(temp.stat().st_size < 48000000, "unexpected checkpoint size")
    temp.rename(file)
    rec = dict(
        arm=config["arm"],
        step=k,
        parent=PARENT,
        sha256=h,
        bytes=file.stat().st_size,
        file=file.name,
        config_sha256=sha(out / "config.json"),
        elapsed=elapsed,
        effect_totals=dict(job.result),
    )
    immutable(file.with_suffix(".json"), rec)
    print("verified", rec, flush=True)
