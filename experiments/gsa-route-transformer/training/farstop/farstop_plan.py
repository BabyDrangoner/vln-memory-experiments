"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from farstop_storage import IDENTITY, budget as budget, record as record, state_dir
from halfstop_plan import (
    validate as prior,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("farstop",)
SEGMENTS = (N,)
CONTROL = "2eee2cf81de7319bdffbf7b2e8e25dab2912b40ce942bc2a8a25dcfc8e210997"
SCORERS = (
    "farstop_eval.py",
    "farstop_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "farstop_plan.py",
    "farstop_storage.py",
)
TRAINERS = (
    "farstop_plan.py",
    "farstop_storage.py",
    "farstop_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "farstop_loss.py", "halfstop_plan.py", "halfstop_loss.py", "halfstop_diagnostics.py", "build_farstop.py", "region_stats.py", "nearstop_plan.py", "scope_plan.py", "clean_plan.py",
    "stoprank_plan.py",
    "arrival_loss.py",
    "farstop_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "122a5bf9ea9b374a3a52398ecea94c15aa337035"


def validate(root, fork, parent, create=False):
    state_dir(root)
    last = Path(os.environ["HW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "6120d21597fa1dac13b4878961f7f288eb1a91f1d0356885580113a3824c32ed"
        and sha(last / "eval-source.json")
        == "4067fd97329bf215afe3e4129628f3bb2a9f3628eda1f5474ae06ccacbc9629e"
        and sha(last / "dev-failures.json")
        == "84cca8992e324d0d4746ecdcf93aa1648dbfa81fbd46ee0e0008bc1707a999d8",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "2434738ace74d42948f1866b79c983ceabb7707400872f2aa0784dfe0347aa82",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["HS"]) / "runs/halfstop/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="10f3dd8baf21e92eacb559584c4d6bfa94fd75c64d9d654185a78b038cc34d37", "matched control")
    check(sha(root/"fit-audit.json")=="a9dcc84bc2bd10250c479c38e516b4f42cc87fff016a51690bb983a70f204ac4", "fit diagnostic identity")
    check(sha(root/"prefix-prior.json")=="e5e89ee1ebaf3573ede97eeb03648b13a96b70c18eb3e513ec66634656ec2a1c","prefix audit")
    cfg = dict(
        prefix_pairs=sha(root/"prefix-prior.json"),
        prefix_source=sha(HERE/"prefix_pairs.py"),
        hard_far_weight=0.25, hard_far_max_t=13, move_stop_target_scale=0.5,
        fit_audit=sha(root/"fit-audit.json"),
        fit_script=sha(HERE/"nearstop_fit_audit.py"),
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=(Path(os.environ["HW"]) / "revision.txt").read_text().strip(),
        prior_revision=REV,
        disks=IDENTITY,
        audit=digest(("farstop_prefix.py","farstop_failures.py", "farstop_verify.py", "farstop_audit.py")),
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
        fit="49 train_fit houses. Preserve the exact halfstop control sampling, optimiser, training pool and frozen encoders.",
        supervision="Same shared 40% image perturbation, parent KL and hard-move ranking as anchor. Only at supervised nonterminal moves less than 3m from the endpoint, retain conditional movement CE and use half of the detached parent STOP probability at T=1 as Bernoulli target. All other CE labels unchanged. Only addition to halfstop: 0.25 times one continuation BCE per episode, at maximal STOP probability among movement-supervised states at least 3m from goal with t < 14. Same teacher/sample weights and normalization.",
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
