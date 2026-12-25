"""Locked experiment, immutable base and fixed train_dev decision rule."""

import os
from pathlib import Path
import shutil
import subprocess
from fork_plan import digest
from pipeline import check, read, sha, immutable, ORDERS
from preserve_plan import PARENT, BEGIN, VOLUME, VOLUME_ID, IMAGE, validate as prior

HERE = Path(__file__).resolve().parent
N = 320
TARGET = BEGIN + N
ARMS = ("router", "arrival")
SEGMENTS = (160, 320)
SCORERS = (
    "arrival_eval.py",
    "arrival_study.py",
    "preserve_study.py",
    "preserve_eval.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
)
TRAINERS = (
    "arrival_plan.py",
    "arrival_loss.py",
    "arrival_trial.py",
    "arrival_state.py",
    "arrival_fit.py",
)
PRESERVE_REV = "86b82f539153aeaaab3e24d3c2d0d9f0da382c69"


def budget(folder, remaining):
    # The main distro's dynamic disk lives on E:. Use only the verified,
    # already mounted ext4 data volume on G: for all new weights and shards.
    check(
        folder.resolve().parent == VOLUME / "runs" and folder.is_dir(),
        "wrong output directory",
    )
    dev, fs = subprocess.check_output(
        ["findmnt", "-n", "-M", str(VOLUME), "-o", "SOURCE,FSTYPE"], text=True
    ).split()
    check(
        fs == "ext4"
        and Path(dev).name.startswith("loop")
        and folder.stat().st_dev == VOLUME.stat().st_dev,
        "unmounted data volume",
    )
    check(
        Path("/sys/block", Path(dev).name, "loop/backing_file").read_text().strip()
        == str(IMAGE),
        "wrong backing file",
    )
    check(
        subprocess.check_output(
            ["/sbin/blkid", "-p", "-s", "UUID", "-o", "value", str(IMAGE)], text=True
        ).strip()
        == VOLUME_ID,
        "wrong data UUID",
    )
    check(shutil.disk_usage("/mnt/g").free > 6.3 * 1024**3, "host G: low space")
    check(
        shutil.disk_usage("/mnt/e").free > 1024**3,
        "host E: insufficient reserve for earlier queues",
    )
    check(
        shutil.disk_usage(folder).free
        > remaining * 48_000_000 + 1.5 * 1024**3 + 365_000_000,
        "insufficient ext4 space",
    )


def validate(root, fork, parent, create=False):
    last = Path(os.environ["W"])
    prior(last, fork, parent)
    check(
        last.joinpath("revision.txt").read_text().strip() == PRESERVE_REV
        and sha(last / "plan.json")
        == "0017dd1bee5687c3ede9adfe1019c8991a18db65dd5f546b5917f331dea87d3e"
        and sha(last / "eval-source.json")
        == "8dc253de518f8a45211f4a7615cd338da7042b6b952ad9ef7744b979a95be90f",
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
        parent_revision=PRESERVE_REV,
        base_revision=read(last / "plan.json")["parent_revision"],
        parent_plan=sha(last / "plan.json"),
        previous_development=sha(last / "development.json"),
        paired=sha(last / "paired-dev.json"),
        failure_diagnosis=sha(last / "dev-failures.json"),
        source=digest(TRAINERS),
        evaluator=digest(SCORERS),
        inherited=read(last / "plan.json")["inherited_sources"],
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
        fit="49 train_fit scenes, 4 expert + 4 on-policy examples per update. Continue sampler, memory, RNG and AdamW.",
        intervention="Freeze all encoders. CE and 0.25 hard move margin, original router cosine rate. Arrival adds 0.25 STOP-vs-move softplus margin 0.5 at goal and outside 3 m. No new parameters.",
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
