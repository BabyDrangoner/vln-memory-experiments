"""Fixed comparisons against the already-completed anneal continuation."""

from pathlib import Path
import os
import shutil
import subprocess
from fork_plan import digest, verify_plan as verify_forks
from pipeline import check, immutable, read, sha, ORDERS

HERE = Path(__file__).resolve().parent
PARENT = "4574cc63f99ec4187a5724fe4dcdbff200c2c30f47c5dc435fdeb3214b59b188"
CONTROL = "34b589b0cc2f4aad8a905d81cc77432d2df50111f28a36e69d4f0a9ea66e112e"
PARENT_REV = "1e497d65c9d450c99d0b879877b7f2c5deee2cbb"
PRIOR_PLAN = "24d0adbdd1b50ca4c689f27a4f9fda5c8bda601ef1f98b8b9ef7379c2b25d8b4"
DEV_HASH = "1543efaaff40e460f1caade7326c1e6337fcf7bca1c8882029e539fbd49484ab"
N = 704
ARMS = ("slow", "both")
BEGIN = 320
LR_FACTOR = 0.25
WINDOW = 96
TARGET = BEGIN + N
TRAINERS = ("preserve_plan.py", "preserve_fit.py")
SCORERS = (
    "preserve_eval.py",
    "preserve_study.py",
    "fork_audit.py",
    "audit_ablation.py",
    "eval_fixed.py",
    "pipeline.py",
)
VOLUME = Path.home() / "memoir-disk-20261116"
VOLUME_ID = os.environ.get("GSA_VOLUME_UUID", "")
IMAGE = Path("/mnt/g/VLN-Research/memoir-drama-20261116.ext4")


def budget(folder, remaining):
    check(bool(VOLUME_ID), "set GSA_VOLUME_UUID to the pinned data volume UUID")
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
        > remaining * 1_210_000_000 + 1.5 * 1024**3 + 540_000_000,
        "insufficient ext4 space",
    )


def previous(fork, step):
    root = fork / "runs/anneal"
    meta = read(root / f"step-{step:05d}.json")
    digest1 = {BEGIN: PARENT, TARGET: CONTROL}[step]
    check(
        meta["arm"] == "anneal" and meta["step"] == step and meta["sha256"] == digest1,
        "parent record",
    )
    check(
        meta["config_sha256"] == sha(root / "config.json")
        and meta["file"] == f"step-{step:05d}.pt",
        "parent config",
    )
    if step == TARGET:
        check(meta["parent"] == PARENT, "wrong continuation control")
    return root / meta["file"], digest1


def plan(fork, parent):
    verify_forks(fork, parent)
    chosen = read(fork / "selection.json")
    check(
        (chosen["arm"], chosen["step"], chosen["sha256"]) == ("anneal", BEGIN, PARENT),
        "wrong incumbent",
    )
    check(
        (fork / "revision.txt").read_text().strip() == PARENT_REV,
        "previous git revision",
    )
    check(
        sha(fork / "plan.json") == chosen["plan_sha256"] == PRIOR_PLAN
        and sha(fork / "development.json") == chosen["dev_sha256"] == DEV_HASH,
        "prior selection modified",
    )
    check(
        sha(fork / "eval-source.json") == chosen["evaluation_sha256"]
        and digest(read(fork / "eval-source.json")) == read(fork / "eval-source.json"),
        "previous evaluator changed",
    )
    for s in (BEGIN, TARGET):
        previous(fork, s)
    return dict(
        parent_revision=PARENT_REV,
        parent_sha256=PARENT,
        control_sha256=CONTROL,
        parent_plan=PRIOR_PLAN,
        development_sha256=DEV_HASH,
        train_code=digest(TRAINERS),
        inherited_sources=read(fork / "plan.json")["train_code"],
        steps=N,
        arms=list(ARMS),
        parent_updates=41856,
        lr_scale=LR_FACTOR,
        reset_period=WINDOW,
        batch=4,
        orders=ORDERS,
        train_fit="49 train_fit houses; same two natural streams, matched permutations and original AdamW states",
        objective="CE and unchanged 0.25 hard negative loss, zero KD weight following annealing",
        interventions="slow scales the inherited schedule by 0.25. both also resets the training pool at local updates 1, 97, ... .",
        comparison="Use the locked 320 start and the existing same-lineage 1024 result as references. No new control run.",
        selection="Only full train_dev 2890 @627; SR >= incumbent and SR+SPL > incumbent. Then maximize SR+SPL, SR, earlier arm.",
        goal="Test macro8 over three orders, require both SR > 63.525 and SPL > 58.5125",
        paper=sha(fork / "paper.json"),
        volume_uuid=VOLUME_ID,
    )


def validate(root, fork, parent, create=False):
    expected = plan(fork, parent)
    check(
        sha(root / "paper.json")
        == expected["paper"]
        == read(fork / "plan.json")["ref_sha"],
        "baseline",
    )
    if create:
        immutable(root / "plan.json", expected)
    check(expected == read(root / "plan.json"), "experiment changed")


def record(root, arm):
    folder = root / "runs" / arm
    meta = read(folder / f"step-{N:05d}.json")
    check(
        (meta["parent"], meta["arm"], meta["step"], meta["file"])
        == (PARENT, arm, N, f"step-{N:05d}.pt"),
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
