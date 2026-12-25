"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from halfstop_storage import IDENTITY, budget as budget, record as record, state_dir
from nearstop_plan import (
    validate as prior,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("halfstop",)
SEGMENTS = (N,)
CONTROL = "0cce3bde88f813618f76d4effd78a6aa1048d2724dd550a7b84c18ce1416d499"
SCORERS = (
    "halfstop_eval.py",
    "halfstop_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "halfstop_plan.py",
    "halfstop_storage.py",
)
TRAINERS = (
    "halfstop_plan.py",
    "halfstop_storage.py",
    "halfstop_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "halfstop_loss.py", "halfstop_diagnostics.py", "build_halfstop.py", "region_stats.py", "nearstop_plan.py", "scope_plan.py", "clean_plan.py",
    "stoprank_plan.py",
    "arrival_loss.py",
    "halfstop_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "a60405c44e72d4c71810a867f7dc44ac196a01e9"


def validate(root, fork, parent, create=False):
    state_dir(root)
    last = Path(os.environ["GW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "c728fee786d3ca724e7e08cd7460be7eb75e83b2c55b066a9674c40b149cb2d6"
        and sha(last / "eval-source.json")
        == "3d0839dac9790e131855524cd619973a7dd5c6382c922607752ffaee9c0fe08e"
        and sha(last / "dev-failures.json")
        == "93a2e62247482c142a4ef2726affc9387a9b046954e206b8694b015144f5b035",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "eb2c72381d0b09712ae76936ebdf2156668d0a650eac5f01a5a69b75a849a9af",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["GS"]) / "runs/nearstop/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="6a08fbae784761fb2b0e2f9cb84f1e207afd9654163fe68eac012239c0878b64", "matched control")
    check(sha(root/"fit-audit.json")=="a9dcc84bc2bd10250c479c38e516b4f42cc87fff016a51690bb983a70f204ac4", "fit diagnostic identity")
    check(sha(root/"prefix-prior.json")=="e5e89ee1ebaf3573ede97eeb03648b13a96b70c18eb3e513ec66634656ec2a1c","prefix audit")
    cfg = dict(
        prefix_pairs=sha(root/"prefix-prior.json"),
        prefix_source=sha(HERE/"prefix_pairs.py"),
        move_stop_target_scale=0.5,
        fit_audit=sha(root/"fit-audit.json"),
        fit_script=sha(HERE/"nearstop_fit_audit.py"),
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=(Path(os.environ["GW"]) / "revision.txt").read_text().strip(),
        prior_revision=REV,
        disks=IDENTITY,
        audit=digest(("halfstop_failures.py", "halfstop_verify.py", "halfstop_audit.py")),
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
        fit="49 train_fit houses. Preserve the exact nearstop control sampling, optimiser, training pool and frozen encoders.",
        supervision="Same shared 40% image perturbation, parent KL and hard-move ranking as anchor. Only at supervised nonterminal moves less than 3m from the endpoint, retain conditional movement CE and use half of the detached parent STOP probability at T=1 as Bernoulli target. All other CE labels unchanged.",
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
