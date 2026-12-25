"""One predeclared 320-step ablation. Reuse the verified matched frozen-encoder trial."""

import os
from pathlib import Path
from fork_plan import digest as digest
from preserve_plan import PARENT as PARENT, BEGIN as BEGIN
from scope_storage import IDENTITY, budget as budget, record as record, state_dir
from clean_plan import (
    validate as prior,
    TARGET as TARGET,
    N as N,
)
from pipeline import check, read, sha, immutable, ORDERS

HERE = Path(__file__).resolve().parent
ARMS = ("scope",)
SEGMENTS = (N,)
CONTROL = "fdaa64363540bf9bf9b76f84302d13b3a50a1529f677e77d4ce452381de5cfa1"
SCORERS = (
    "scope_eval.py",
    "scope_study.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
    "arrival_state.py",
    "scope_plan.py",
    "scope_storage.py",
)
TRAINERS = (
    "scope_plan.py",
    "scope_storage.py",
    "scope_fit.py",
    "anchor_loss.py",
    "anchor_plan.py",
    "scope_teacher.py",
    "stoprank_plan.py", "clean_plan.py", "build_scope.py",
    "arrival_loss.py",
    "scope_trial.py",
    "arrival_state.py",
    "balance_plan.py",
    "arrival_plan.py",
    "preserve_plan.py",
)
REV = "bb67d57e09d5baddc0d642486548642510f2561c"


def validate(root, fork, parent, create=False):
    state_dir(root)
    last = Path(os.environ["EW"])
    prior(last, fork, parent)
    check(
        (last / "revision.txt").read_text().strip() == REV
        and sha(last / "plan.json")
        == "8e31500020b6480b691a748bf4a14f4560bf6702aebbc6f57e68a4498c755a9b"
        and sha(last / "eval-source.json")
        == "b18ed0460fbb791025398b27366f910b0059146858d0c058d8b4aaf4c219574d"
        and sha(last / "dev-failures.json")
        == "bfe706db3bf2c6827fc64856f3c56bde756d69eff23cd67d5c03cb11537e861c",
        "prior experiment",
    )
    check(
        read(last / "status.json")["phase"] == "hold"
        and read(last / "retained.json")["incumbent"]["sha256"] == PARENT
        and sha(last / "development.json")
        == read(last / "retained.json")["dev_sha256"]
        == "9be2630056f99c9e275f6d35ce1e9ed6793f7da63a3a56b6d1abeb916b695806",
        "previous decision",
    )
    check(sha(root / "paper.json") == sha(fork / "paper.json"), "baseline")
    ctrl = Path(os.environ["ES"]) / "runs/clean/step-00320.json"
    check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="2ec613ad33c775f340fd39215ae291ee034ea23f99401a98317e35523e073566", "matched control")
    cfg = dict(
        parent_revision=(fork / "revision.txt").read_text().strip(),
        control_revision=(Path(os.environ["EW"]) / "revision.txt").read_text().strip(),
        prior_revision=REV,
        disks=IDENTITY,
        audit=digest(("scope_failures.py", "scope_verify.py", "scope_audit.py")),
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
        fit="49 train_fit houses. Preserve the exact clean control sampling, optimiser, training pool and frozen encoders.",
        supervision="CE + 0.25 hard move ranking + T^2 KL for teacher-correct multi-action states, T=2. In train_fit use the clean-view parent if the reference path has a mean of at least 10 distinct unvisited frontier nodes, otherwise use the same noisy input as the student. Student dropout is always 0.4. No inference switch.",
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
