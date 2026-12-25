"""Locked experiment, immutable base and fixed train_dev decision rule."""

import os
from pathlib import Path
from fork_plan import digest
from pipeline import check, read, sha, immutable, ORDERS
from preserve_plan import PARENT, BEGIN, VOLUME_ID
from arrival_plan import validate as prior, budget as budget

HERE = Path(__file__).resolve().parent
N = 320
TARGET = BEGIN + N
ARMS = ("goal", "balance")
SEGMENTS = (160, 320)
SCORERS = (
    "balance_eval.py",
    "balance_study.py",
    "preserve_study.py",
    "preserve_eval.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
)
TRAINERS = (
    "balance_plan.py",
    "arrival_loss.py",
    "stop_balance.py",
    "build_balance.py",
    "balance_trial.py",
    "arrival_state.py",
    "balance_fit.py",
)
ARRIVAL_REV = "6fa7a69e64d08739200b51295184e2cdba419a2a"
CONTROL = "3de7eaab8441de35b1a3b32cb3ad0013a9ebaa4abadacd5821cd638841f8dd63"


def validate(root, fork, parent, create=False):
    last = Path(os.environ["AW"])
    prior(last, fork, parent)
    check(
        last.joinpath("revision.txt").read_text().strip() == ARRIVAL_REV
        and sha(last / "plan.json")
        == "860ccea24932da816ee14821b9a82a4a9b5f1ae3d3935a87bfe655ff008b093e"
        and sha(last / "eval-source.json")
        == "0defd5e6d9762ffe721e6d2a562b4193ffa69d9ff7191edb731b23de527ca3c6",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and read(last / "retained.json")["dev_sha256"]
        == sha(last / "development.json"),
        "incumbent changed",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "reference")
    cfg = dict(
        parent_sha256=PARENT,
        parent_revision=ARRIVAL_REV,
        base_revision=read(last / "plan.json")["base_revision"],
        parent_plan=sha(last / "plan.json"),
        previous_development=sha(last / "development.json"),
        paired=sha(last / "paired-dev.json"),
        failure_diagnosis=sha(last / "dev-failures.json"),
        source=digest(TRAINERS),
        evaluator=digest(SCORERS),
        inherited=read(last / "plan.json")["inherited"],
        assets=sha(Path(os.environ["X"]) / "gsa-data.json"),
        volume_uuid=VOLUME_ID,
        reference=sha(root / "paper.json"),
        steps=N,
        segments=list(SEGMENTS),
        arms=list(ARMS),
        batch=4,
        orders=ORDERS,
        trainable=1864129,
        start=41856,
        control=CONTROL,
        previous_states=sha(last / 'arms.json'),
        fit="49 train_fit scenes, 4 expert + 4 on-policy examples per update. Continue sampler, memory, RNG and AdamW.",
        intervention="Freeze all encoders. CE and 0.25 hard move margin, original router cosine rate. Both add 0.25 STOP softplus margin at the exact goal. Only balance uses 0.25/7 on outside move rows. Reuse the matched router baseline. No new parameters.",
        storage="Each checkpoint is the immutable 41856 base plus all new tensors and all runtime state. Verify BOTH parts before use.",
        selection="Each arm at 320 only. Full 2890 train_dev at 627. Require at least incumbent SR, higher SR+SPL. Rank by sum, SR, earlier arm.",
        goal="Three orders, eight equal-weight Test splits. Exceed 63.525 SR and 58.5125 SPL.",
    )
    if create:
        immutable(root / "plan.json", cfg)
    check(read(root / "plan.json") == cfg, "changed experiment")


def record(root, arm, step=N):
    folder = root / "runs" / arm
    meta = read(folder / f"step-{step:05d}.json")
    check(
        (meta["parent"], meta["arm"], meta["step"], meta["file"])
        == (PARENT, arm, step, f"step-{step:05d}.pt"),
        "wrong training lineage",
    )
    check(
        meta["config_sha256"] == sha(folder / "config.json")
        and sha(folder / meta["file"]) == meta["sha256"],
        "changed checkpoint",
    )
    return meta


def select(dev, incumbent):
    check(
        len(dev) == 2 and {r["arm"] for r in dev} == set(ARMS), "incomplete experiment"
    )
    check(
        (incumbent["sha256"], incumbent["step"]) == (PARENT, BEGIN), "not the incumbent"
    )
    check(
        all(
            (r["split"], r["batch"], r["seed"], r["n"]) == ("dev", 4, 627, 2890)
            for r in [*dev, incumbent]
        ),
        "development scores only",
    )
    check(all(r["step"] == N for r in dev), "unequal budgets")
    strong = [
        r
        for r in dev
        if r["sr"] >= incumbent["sr"]
        and r["sr"] + r["spl"] > incumbent["sr"] + incumbent["spl"]
    ]
    return max(
        strong,
        key=lambda r: (r["sr"] + r["spl"], r["sr"], -ARMS.index(r["arm"])),
        default=None,
    )
