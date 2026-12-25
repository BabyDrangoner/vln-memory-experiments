"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from anchor_plan import (
    validate as prior,
    record as record,
    budget as budget,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("stoprank",)
SEGMENTS = (N,)
CONTROL = "d0757d3bbb413e77170e45cfb1698b1468a885ee022b35a7ed01c99687e53518"
SCORERS = (
    "stoprank_eval.py",
    "stoprank_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "stoprank_plan.py",
)
TRAINERS = (
    "stoprank_plan.py",
    "stoprank_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "stoprank_loss.py",
    "arrival_loss.py",
    "stoprank_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "a6f50df2dfdc44ab45b10353ba2a4db885d94f38"


def validate(root, fork, parent, create=False):
    last = Path(os.environ["CW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "38eef2021040697253cdf17fafd862724990de23f696b765747acdf7fea79d75"
        and sha(last / "eval-source.json")
        == "bf32275749572dabec5698b174ea33299b0425acc038225dbf128e5d81a64227"
        and sha(last / "dev-failures.json")
        == "147995d133a7b4d87372d7faeb734b9736249e4ec32deb98fc4b35167190f08e",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "3a698f1b1fb994012438a628d48fd1c4d04f731364458db2f23ef30ca27f961f",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["CW"]) / "runs/anchor/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL, "matched control")
    cfg = dict(
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=REV,
        revision=(root / "revision.txt").read_text().strip(),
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
        fit="49 train_fit houses. Preserve the exact anchor control sampling, optimiser, training pool and frozen encoders.",
        supervision="CE + 0.25 hard negative ranking + T^2 KL(parent || student), T=2. Shared encoded state, gate on parent top-1 equal to supervision with multiple legal actions. Add 0.25 times softplus(0.5 + max earlier bad STOP log-odds - endpoint STOP log-odds) per matched train_fit trajectory. Exclude forced states. Negatives require moving supervision and distance >= 3 m. Expert and sampled weights 0.2 and 1, divisor 4.",
        selection="Evaluate only at +320 on 2890 train_dev items at 627. Require SR >= incumbent and SR+SPL > incumbent.",
        storage="Pinned read-only ancestor plus complete change sets. Full parent restore, +320 readback. Retain all files.",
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
