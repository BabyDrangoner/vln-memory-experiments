"""Read-only CPU audit. Verify the saved continuation against its exact same-step control."""

import argparse
import os
import json
from pathlib import Path
from pipeline import check, read, sha
from preserve_plan import (
    ARMS,
    N,
    PARENT,
    TARGET,
    WINDOW,
    SCORERS,
    digest,
    previous,
    record,
    validate,
)


def verify(root, parent, fork, arm):
    import torch
    from continue_train import weights
    from preserve_fit import confirm_match
    from tour_train import TourMemory

    validate(root, fork, parent)
    check(read(root / "eval-source.json") == digest(SCORERS), "evaluation source")
    rec = record(root, arm)
    folder = root / "runs" / arm
    with torch.no_grad():
        state = weights(folder / rec["file"], rec["sha256"])
        control = weights(*previous(fork, TARGET))
        confirm_match(state, control)
    cfg = read(folder / "config.json")
    check(
        state["config"] == cfg
        and cfg["base"] == control["config"]
        and cfg["plan"] == sha(root / "plan.json"),
        "config",
    )
    check(cfg["assets"] == sha(Path(os.environ["X"]) / "gsa-data.json"), "assets")
    check(
        state["arm"] == cfg["arm"] == arm
        and state["step"] == N
        and state["trained_steps"] == 42560,
        "arm and steps",
    )
    check(
        state["parent"] == cfg["parent"] == PARENT and state["branch"] == "adapt",
        "ancestor",
    )
    check(
        all(
            state[k] is not None
            for k in ("cpu", "gpu", "numpy", "random", "stream", "action_rng")
        ),
        "RNG",
    )
    sampler = [(int(i), len(p)) for i, p in state["stream"]]
    check([n for _, n in sampler] == [11149, 912876], "data")
    opt = state["optimizer"]
    steps = {
        g["name"]: sorted({int(opt["state"][k]["step"]) for k in g["params"]})
        for g in opt["param_groups"]
    }
    check(
        steps == dict(router=[42560], graph=[42208, 42272], language=[42144]),
        "AdamW counters",
    )
    memory = TourMemory(control["memory"]["scans"])
    memory.load_state_dict(state["memory"])
    check(len(memory.scans) == 49 and memory.clock == 2560, "memory")
    effects = state["effect_totals"]
    check(
        effects == rec["effect_totals"]
        and effects["examples"] == N * 8
        and effects.get("tour_resets", 0)
        == (0 if arm == "slow" else (N - 1) // WINDOW + 1),
        "exposure",
    )
    for label in ("router", "encoder"):
        check(
            all(torch.isfinite(x).all().item() for x in state[label].values()),
            "nonfinite model",
        )
    for value in opt["state"].values():
        check(
            all(
                torch.isfinite(value[k]).all().item() for k in ("exp_avg", "exp_avg_sq")
            ),
            "nonfinite optimizer",
        )
    return dict(
        arm=arm,
        step=N,
        sha256=rec["sha256"],
        config_sha256=rec["config_sha256"],
        assets=cfg["assets"],
        plan=cfg["plan"],
        source=sha(Path(__file__)),
        optimizer=steps,
        sampler=sampler,
        memory_clock=memory.clock,
        photos=len(state["memory"]["photos"]),
        memory_sha256=state["memory"]["sha256"],
        effects=effects,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "parent", "fork"):
        p.add_argument(key, type=Path)
    p.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    print(
        json.dumps(
            verify(a.root.resolve(), a.parent.resolve(), a.fork.resolve(), a.arm),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
