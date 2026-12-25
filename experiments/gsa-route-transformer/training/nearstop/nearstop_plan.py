"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from nearstop_storage import IDENTITY, budget as budget, record as record, state_dir
from scope_plan import (
    validate as prior,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("nearstop",)
SEGMENTS = (N,)
CONTROL = "d0757d3bbb413e77170e45cfb1698b1468a885ee022b35a7ed01c99687e53518"
SCORERS = (
    "nearstop_eval.py",
    "nearstop_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "nearstop_plan.py",
    "nearstop_storage.py",
)
TRAINERS = (
    "nearstop_plan.py",
    "nearstop_storage.py",
    "nearstop_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "nearstop_loss.py", "nearstop_diagnostics.py", "build_nearstop.py", "scope_plan.py", "clean_plan.py",
    "stoprank_plan.py",
    "arrival_loss.py",
    "nearstop_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "10ed45b56713ccbba9a733b96954aaecd61b6b5a"


def validate(root, fork, parent, create=False):
    state_dir(root)
    last = Path(os.environ["FW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "78963b9b5c57313cde7907001d6ccbc9dbd57e065c05e84c4a9cc0bd5c208825"
        and sha(last / "eval-source.json")
        == "a84deb75411d8bd7e948e844d5b7cf907e2babb5c18dc14013b08121bcc95bea"
        and sha(last / "dev-failures.json")
        == "9a895eacc4121da11041bb492ee337ffc3b5244c5b5f3d1bf50a416314ff5a3a",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "399e21d74fc3a70d9ad55740cc5e85de79bfbe9002e09f3c682b33939ac548b4",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["CW"]) / "runs/anchor/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="df33f4f3718d3d52c815ef07971e2a6204ba474e3f48c62d105b11f6b4ff1c57", "matched control")
    check(sha(root/"fit-audit.json")=="a9dcc84bc2bd10250c479c38e516b4f42cc87fff016a51690bb983a70f204ac4", "fit diagnostic identity")
    cfg = dict(
        fit_audit=sha(root/"fit-audit.json"),
        fit_script=sha(HERE/"nearstop_fit_audit.py"),
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=(Path(os.environ["CW"]) / "revision.txt").read_text().strip(),
        prior_revision=REV,
        disks=IDENTITY,
        audit=digest(("nearstop_failures.py", "nearstop_verify.py", "nearstop_audit.py")),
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
        supervision="Same shared 40% image perturbation, parent KL and hard-move ranking as anchor. Only at supervised nonterminal moves less than 3m from the endpoint, retain conditional movement CE and use detached parent STOP probability at T=1 as Bernoulli target. All other CE labels unchanged.",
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
