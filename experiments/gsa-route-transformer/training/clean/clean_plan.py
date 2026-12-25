"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from clean_storage import IDENTITY, budget as budget, record as record, state_dir
from stoprank_plan import (
    validate as prior,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("clean",)
SEGMENTS = (N,)
CONTROL = "d0757d3bbb413e77170e45cfb1698b1468a885ee022b35a7ed01c99687e53518"
SCORERS = (
    "clean_eval.py",
    "clean_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "clean_plan.py",
    "clean_storage.py",
)
TRAINERS = (
    "clean_plan.py",
    "clean_storage.py",
    "clean_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "clean_teacher.py",
    "stoprank_plan.py",
    "arrival_loss.py",
    "clean_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "459277e2883f282215b146471cb71228cb439f31"


def validate(root, fork, parent, create=False):
    state_dir(root)
    last = Path(os.environ["DW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "7285e13ffc0f28f8c5f230e7b43e1f93cbed5d0135e3766eb117392b7d6b27ed"
        and sha(last / "eval-source.json")
        == "c70e80b890d72ba954cff87401e7805b365615b707534a46dc7b6a510a4e74ea"
        and sha(last / "dev-failures.json")
        == "f2b962f250811406810a4b3c91e339c7eb0ed6d9f37c51c307d76c7a08cb7973",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "636dde30dfb35703aa6db46d73bf74e11d8fd65375b9b4a8a23fb0d1489b72a8",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["CW"]) / "runs/anchor/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL, "matched control")
    cfg = dict(
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=(Path(os.environ["CW"]) / "revision.txt").read_text().strip(),
        prior_revision=REV,
        disks=IDENTITY,
        audit=digest(("clean_failures.py", "verify_parts.py", "clean_audit.py")),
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
        supervision="CE + 0.25 hard move ranking + T^2 KL(correct teacher || student) at T=2 with multiple legal actions. Student keeps 40% image dropout. Frozen parent receives the same visited states with no image dropout and its own panorama history. The noisy reference is diagnostic only.",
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
