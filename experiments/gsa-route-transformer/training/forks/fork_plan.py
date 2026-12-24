"""Fixed training search. All selection decisions use the unchanged train_dev panel."""

from pathlib import Path

from pipeline import check, read, sha, immutable, ORDERS
from train_arms import signal

HERE = Path(__file__).resolve().parent
BASE = "e5ce894018fc6792a0e29575368fe0286e534eaf27e3c011acd1d62886d24395"
REV = "d1b5bb06e306b64408846ef650d6d85f17712eb9"
PRIMARY = ("control", "dense", "ranking", "rescue", "joint")
SECOND = ("tour", "anneal", "refresh")
ARMS = PRIMARY + SECOND
FIRST = 320
ENDS = (FIRST, 1024, 2048)
TRAIN_FILES = (
    "continue_train.py",
    "tour_train.py",
    "teacher.py",
    "refit.py",
    "pipeline.py",
    "train_arms.py",
    "fork_plan.py",
    "fork_training.py",
    "fork_sampler.py",
    "fork_signals.py",
)
EVAL_FILES = ("eval_fixed.py", "fork_evaluate.py", "fork_study.py")
RECIPE = dict(
    origin_step=41536,
    inherited_schedule="previous cosine, step 1536 + new updates",
    baseline="GR-DUET B16, same 98,842,563 trainable parameters, original AdamW, dropout, CE, KD and memory",
    sampler_seed=12737,
    natural=4,
    dense=3,
    long_dense=1,
    min_frontier=10,
    min_tokens=48,
    margin=0.5,
    negative_gap_m=1.0,
    rank_weight=0.25,
    rescue="once per policy trajectory if sampled STOP while goal >=3m away and non-STOP supervised target",
    anneal_steps=240,
    tour_updates=96,
    temperature=2.0,
    kd_weight=0.35,
    teacher_weight=0.2,
    dropout=0.4,
    gradient_clip=40.0,
    seed=627,
    batch=4,
    horizon=15,
)


def digest(names):
    return {f: sha(HERE / f) for f in names}


def policy(arm, base):
    check(arm in ARMS and base in PRIMARY, "unknown recipe")
    check(arm not in PRIMARY or arm == base, "invalid primary recipe")
    return dict(
        dense=base in ("dense", "joint"),
        ranking=base in ("ranking", "joint"),
        rescue=base in ("rescue", "joint"),
        tour=arm in ("tour", "refresh"),
        anneal=arm in ("anneal", "refresh"),
    )


def verify_parent(parent):
    rec = read(parent / "selection.json")
    check(
        (rec["arm"], rec["step"], rec["sha256"]) == ("combined", 1536, BASE),
        "unrecognized parent",
    )
    for f, k in [
        ("plan.json", "plan_sha256"),
        ("eval-source.json", "evaluation_sha256"),
        ("development.json", "dev_sha256"),
    ]:
        check(sha(parent / f) == rec[k], f + " parent fingerprint")
    plan = read(parent / "plan.json")
    check(digest(plan["train_code"]) == plan["train_code"], "inherited trainer changed")
    check(
        sha(HERE / "eval_fixed.py")
        == read(parent / "eval-source.json")["eval_fixed.py"],
        "deploy evaluator changed",
    )
    path = parent / "runs/combined"
    record = read(path / "step-01536.json")
    check(
        record["sha256"] == BASE and record["file"] == "step-01536.pt",
        "parent checkpoint manifest",
    )
    return path / record["file"]


def signature(folder, parent):
    verify_parent(parent)
    check(
        sha(parent / "paper.json")
        == sha(folder / "paper.json")
        == read(parent / "plan.json")["ref_sha"],
        "benchmark source",
    )
    return dict(
        parent_revision=REV,
        parent_sha256=BASE,
        parent_selection=sha(parent / "selection.json"),
        recipe=RECIPE,
        train_code=digest(TRAIN_FILES),
        primary=list(PRIMARY),
        secondary=list(SECOND),
        steps=list(ENDS),
        sampling="train_fit only, 49 scenes. Alternate R2R and PREVALENT. Four expert + four sampled trajectories.",
        selection="Full 2890 train_dev, order 627. Rank by SR+SPL, then SR, earlier checkpoint, arm order. "
        "Second round adds three variants of the highest primary from the same initial checkpoint. "
        "Extend the best of all eight to +1024 and +2048. Include the previous +1536 incumbent when deciding whether to test. "
        "Test only if the candidate improves SR+SPL and at least matches incumbent SR. Never select on GSA Validation or Test.",
        orders=ORDERS,
        batch=4,
        ref_sha=sha(folder / "paper.json"),
        criterion="Three instruction orders. Eight test subsets weighted equally. Exceed Memoir SR and SPL simultaneously.",
    )


def verify_plan(folder, parent):
    check(
        signature(folder, parent) == read(folder / "plan.json"),
        "plan or source changed",
    )


def lock_plan(folder, parent):
    immutable(folder / "plan.json", signature(folder, parent))


def record(folder, arm, step):
    path = folder / "runs" / arm
    meta = read(path / f"step-{step:05d}.json")
    check(
        (meta["arm"], meta["step"], meta["initial"]) == (arm, step, BASE),
        "checkpoint mismatch",
    )
    check(
        meta["file"] == f"step-{step:05d}.pt"
        and meta["sha256"] == sha(path / meta["file"]),
        "checkpoint digest",
    )
    check(meta["config_sha256"] == sha(path / "config.json"), "configuration mismatch")
    return meta


def key(row):
    return row["sr"] + row["spl"], row["sr"], -row["step"], -ARMS.index(row["arm"])


def choose(rows, expected, incumbent=None):
    check(
        len(rows) == len(expected)
        and {(r["arm"], r["step"]) for r in rows} == set(expected),
        "missing or duplicate arm",
    )
    check(
        all(
            (r["split"], r["seed"], r["n"], r["batch"]) == ("dev", 627, 2890, 4)
            for r in rows
        ),
        "complete train_dev required",
    )
    if incumbent is not None:
        check(
            (
                incumbent["split"],
                incumbent["seed"],
                incumbent["n"],
                incumbent["batch"],
                incumbent["sha256"],
            )
            == ("dev", 627, 2890, 4, BASE),
            "wrong incumbent",
        )
        rows = [
            r
            for r in rows
            if r["sr"] >= incumbent["sr"]
            and r["sr"] + r["spl"] > incumbent["sr"] + incumbent["spl"]
        ]
    return max(rows, key=key, default=None)


def notify(folder, phase, **data):
    signal(folder, phase, **data)
