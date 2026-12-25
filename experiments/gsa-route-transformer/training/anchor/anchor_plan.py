"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from balance_plan import (
    validate as prior,
    record as record,
    CONTROL as CONTROL,
    budget as budget,
    TARGET as TARGET,
    N as N,
    SEGMENTS as SEGMENTS,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("anchor",)
SCORERS = (
    "anchor_eval.py",
    "anchor_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "anchor_plan.py",
)
TRAINERS = (
    "anchor_plan.py",
    "anchor_fit.py",
    "anchor_loss.py",
    "anchor_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "62cee646e4d8c0d9e4afaae116853dd7e9979d76"


def validate(root, fork, parent, create=False):
    last = Path(os.environ["BW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "dc5ddd0378c528e9c688474320869fe00b6d7d5cb437db98bcf54f9bbd590c2b"
        and sha(last / "eval-source.json")
        == "6c0a5376feba865a5cf0af3ee1f7e26b15f9488f7e5ad0b3f66f62132b46dbf0"
        and sha(last / "dev-failures.json")
        == "b02e69112281686f81de5ecb9faca1d079921166fa021cf6c16c482ffdbc436f",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "1085fd9ee2734f1128d80506aece28c7a06d0dd364ae634152e1564438f84e1f",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["AW"]) / "runs/router/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL, "matched control")
    cfg = dict(
        parent_revision=REV,
        parent_sha256=PARENT,
        control=CONTROL,
        teacher_sha256=PARENT,
        parent_plan=sha(last / "plan.json"),
        previous_dev=sha(last / "development.json"),
        prior_diagnosis=sha(last / "dev-failures.json"),
        prior_states=sha(last / "verified-states.json"),
        source=digest(TRAINERS),
        evaluator=digest(SCORERS),
        inherited=read(last / "plan.json")["inherited"],
        reference=sha(root / "paper.json"),
        assets=sha(Path(os.environ["X"]) / "gsa-data.json"),
        steps=N,
        segments=list(SEGMENTS),
        arms=list(ARMS),
        batch=4,
        orders=ORDERS,
        start=41856,
        trainable=1864129,
        fit="49 train_fit houses. Preserve the exact Router control sampling, optimiser, training pool and frozen encoders.",
        supervision="CE + 0.25 hard negative ranking + T^2 KL(parent || student), T=2. Shared encoded state, gate on parent top-1 equal to supervision with multiple legal actions. No extra STOP loss.",
        selection="Evaluate only at +320 on 2890 train_dev items at 627. Require SR >= incumbent and SR+SPL > incumbent.",
        storage="Pinned read-only ancestor plus complete change sets. +160 reload and +320 readback. Retain all files.",
        goal="Three complete orders and eight equally weighted Test splits. Exceed 63.525 SR and 58.5125 SPL.",
    )
    if create:
        immutable(root / "plan.json", cfg)
    check(read(root / "plan.json") == cfg, "plan drift")


def select(dev, incumbent):
    check(
        len(dev) == 1 and dev[0]["arm"] == ARMS[0] and dev[0]["step"] == N,
        "one full trial",
    )
    check(
        incumbent["sha256"] == PARENT and incumbent["step"] == BEGIN, "wrong baseline"
    )
    for row in (dev[0], incumbent):
        check(
            (row["split"], row["seed"], row["n"], row["batch"])
            == ("dev", 627, 2890, 4),
            "development data only",
        )
    new = dev[0]
    if (
        new["sr"] >= incumbent["sr"]
        and new["sr"] + new["spl"] > incumbent["sr"] + incumbent["spl"]
    ):
        return new
    return None
