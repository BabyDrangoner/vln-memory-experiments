"""Re-create the RTX 4060 tables from a complete local copy of the raw logs.

Input has remote/{matrix,runs,logs,revs} and shm/ from the Linux machine.
Only hash-verified checkpoints made by this study should be supplied.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median

from nsys import rows as trace
from phases import breakdown, unique_shapes
from read_runs import Run, csvfile, sha, valid

PROBE = "a4ba1c4ee3731d2aaf70aab54fa7ebe470798455"
SUPPLEMENT = "cd0546609be218ae3cbb1f1370865132baf03f80"
STUDY = "5921095b0d9787bc8e0e6a5264848ec39b9df2d6"
LAYOUTS = (
    "native",
    "batch",
    "cache",
    "transfer",
    "dynamic",
    "policy",
    "replay",
    "script",
    "kv",
    "throughput",
)
CONTROLS = ("det-n1", "det-n2", "det-f1", "det-fs", "det-fkv", "det-rep")
PHASES = ("phase-native", "phase-script")
TRACES = ("native", "batch", "dynamic", "replay", "script", "throughput")
PARENT = "4574cc63f99ec4187a5724fe4dcdbff200c2c30f47c5dc435fdeb3214b59b188"


def js(path, data):
    with path.open("x") as f:
        json.dump(
            data, f, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False
        )
        f.write("\n")


def validate(run, base=None, revision=STUDY):
    cfg = run.cfg
    valid(
        cfg["parent"] == PARENT and cfg["revision"] == revision and cfg["seed"] == 627,
        run.name + " identity",
    )
    if base:
        for k in (
            "original",
            "cuda",
            "device",
            "threads",
            "torch",
            "seed",
            "tf32",
            "run_config",
            "reference_source",
            "reference_plan",
            "files",
        ):
            valid(cfg[k] == base.cfg[k], run.name + " mismatch " + k)
        valid(base.end["anchor"] == run.end["anchor"], "different reference")
    valid(
        all(run.decisions)
        and all(
            x["metrics"]["examples"] == 8
            and x["metrics"]["states"] == x["metrics"]["mem_queries"]
            for x in run.rows
        ),
        run.name + " decisions",
    )


def window(ref, run, n=100):
    valid(len(run.rows) >= n and len(ref.rows) >= n, "missing window")
    ms = run.ms[:n]
    rows = run.rows[:n]
    changes = [j + 1 for j in range(n) if run.decisions[j] != ref.decisions[j]]
    states = sum(x["metrics"]["states"] for x in rows)
    d = [
        abs(a["metrics"]["loss"] - b["metrics"]["loss"])
        for a, b in zip(rows, ref.rows[:n], strict=True)
    ]
    return dict(
        run=run.name,
        reference=ref.name,
        layout=run.cfg["layout"],
        updates=n,
        states=states,
        ms=mean(ms),
        steady_ms=mean(ms[5:]),
        states_per_s=1000 * states / sum(ms),
        same_steps=n - len(changes),
        first_change=min(changes) if changes else "",
        max_loss_delta=max(d) if not changes else "",
        mean_loss_delta=mean(d) if not changes else "",
    )


def full_row(pairs):
    for i, (a, b) in enumerate(pairs, 1):
        for left, right in zip(a.rows, b.rows, strict=True):
            r, s = left["metrics"], right["metrics"]
            memory = {key: r[key] for key in r if key.startswith("mem_")}
            valid(
                memory == {key: s[key] for key in s if key.startswith("mem_")},
                "memory event mismatch",
            )
            valid(
                r.keys() == s.keys()
                and all(s[key] == v for key, v in r.items() if isinstance(v, int)),
                "counter mismatch",
            )
            yield dict(
                round=i,
                step=left["step"],
                native_ms=round(left["ms"], 5),
                script_ms=round(right["ms"], 5),
                native_states=r["states"],
                script_states=s["states"],
                same_decisions=int(left["decisions"] == right["decisions"]),
                native_loss=round(r["loss"], 10),
                script_loss=round(s["loss"], 10),
                abs_delta=abs(r["loss"] - s["loss"]),
                decisions=left["decisions"],
                **memory,
            )


def process_timing(run):
    """Samples are taken outside each child process by matrix.py."""
    log = run.path.with_suffix(".log")
    samples = []
    for line in log.read_text().splitlines():
        if ", " + run.cfg["device"] + ", " in line:
            r = next(csv.reader([line], skipinitialspace=True))
            valid(len(r) == 7 and r[2] == "617.71", "driver or telemetry")
            samples.append(r)
    valid(len(samples) == 2, "missing process boundary for " + run.name)
    a, b = samples
    start, end = (datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") for r in samples)
    elapsed = (end - start).total_seconds()
    valid(elapsed >= run.end["wall_s"], "incorrect process boundaries")
    return dict(
        run=run.name,
        layout=run.cfg["layout"],
        start=a[0],
        end=b[0],
        elapsed_s=elapsed,
        loop_s=round(run.end["wall_s"], 5),
        checkpoint=int(bool(run.end.get("checkpoint_sha256"))),
        log_sha256=sha(log),
    )


def main_tables(root, out):
    matrix = root / "remote/matrix"
    runs = {f"r{i}-{m}": Run(matrix / f"r{i}-{m}") for i in (1, 2, 3) for m in LAYOUTS}
    base = runs["r1-native"]
    for name, run in runs.items():
        validate(run, base)
        valid(
            run.cfg["mode"] == "plain"
            and not run.cfg["deterministic"]
            and run.cfg["start"] == 0,
            "main protocol",
        )
        valid(
            run.cfg["layout"] == name[3:]
            and len(run.rows) == (320 if name[3:] in ("native", "script") else 100),
            "trial identity",
        )
        valid(
            run.end["states"] == sum(r["metrics"]["states"] for r in run.rows),
            "state count",
        )
    pairs = [(runs[f"r{i}-native"], runs[f"r{i}-script"]) for i in (1, 2, 3)]
    matches = [a.matched(b) for a, b in pairs]
    csvfile(out / "pairs.csv", matches)
    csvfile(
        out / "process.csv",
        [process_timing(r) for pair in pairs for r in pair],
    )
    csvfile(
        out / "repeats.csv",
        [
            runs["r1-" + k].matched(runs[f"r{i}-" + k])
            for k in ("native", "script")
            for i in (2, 3)
        ],
    )
    csvfile(out / "steps.csv", list(full_row(pairs)))
    for a, b in pairs:
        valid(
            a.decisions == base.decisions
            and a.end["final_memory"] == base.end["final_memory"],
            "baseline trajectory variation",
        )
        valid(
            a.decisions == b.decisions
            and all(a.end[k] == b.end[k] for k in ("states", "rng", "final_memory")),
            "paired trajectories diverged",
        )
    windows = [window(runs[name[:3] + "native"], r) for name, r in runs.items()]
    csvfile(out / "first100.csv", windows)
    summaries = []
    for layout in LAYOUTS:
        rs = [w for w in windows if w["layout"] == layout]

        def mid(key):
            return round(median(r[key] for r in rs), 5)

        ms = mid("ms")
        if not summaries:
            baseline = ms
        summaries.append(
            dict(
                layout=layout,
                median_ms=ms,
                speedup=round(baseline / ms, 6),
                steady_ms=mid("steady_ms"),
                states_per_s=mid("states_per_s"),
                states_min=min(r["states"] for r in rs),
                states_max=max(r["states"] for r in rs),
                same_steps=sum(r["same_steps"] for r in rs),
                first_change=min(
                    (r["first_change"] for r in rs if r["first_change"]), default=""
                ),
                **{r["run"][:2] + "_ms": round(r["ms"], 5) for r in rs},
            )
        )
    csvfile(out / "ablations.csv", summaries)
    controls = {name: Run(root / "remote/runs" / name) for name in CONTROLS}
    for r in controls.values():
        valid(
            r.cfg["deterministic"]
            and r.cfg["cublas_workspace"] == ":4096:8"
            and r.end["steps"] == 64,
            "determinism control",
        )
    csvfile(
        out / "determinism.csv",
        [controls["det-n1"].matched(r) for r in list(controls.values())[1:]],
    )
    records = [r.record() for r in (*runs.values(), *controls.values())]
    csvfile(out / "runs.csv", records)
    provenance = base.cfg.copy()
    for key in ("layout", "steps", "start", "resume", "mode"):
        provenance.pop(key)
    provenance["programs"] = dict(
        archive_revision="403d7b31ce8285ab447f0092b37ab533d2218e69",
        determinism={r.name: r.cfg["revision"] for r in controls.values()},
        supplement=SUPPLEMENT,
        axes=PROBE,
        final_actions="764efae7c7e953c58605c1453363f865435f157f",
    )
    provenance["platform"] = dict(
        cpu="AMD Ryzen 9 7945HX",
        driver="617.71",
        gpu_MiB=8188,
        os="Ubuntu 24.04 on WSL2",
    )
    for name, check in provenance["files"].items():
        valid(sha(root / "remote/revs" / STUDY / name) == check, "source file " + name)
    js(out / "identity.json", provenance)
    return base, runs


def shape_replay(root, out, base):
    p = root / "remote/runs/router-axes.json"
    a = json.loads(p.read_bytes())
    program = root / "remote/revs" / PROBE
    valid(
        a["revision"] == PROBE
        and a["parent"] == PARENT
        and a["model"]
        == base.cfg["original"]["original"]["original"]["source"]["model.py"]
        and all(a[x] == base.cfg[x] for x in ("device", "torch", "tf32", "threads"))
        and all(sha(program / name) == h for name, h in a["files"].items())
        and a["decisions"] == base.decisions[:6],
        "Router replay identity",
    )
    sample = Run(root / "remote/runs/phase-native")
    dims = [s for r in sample.rows[:6] for s in r["shapes"]]
    maximum = [max(nums) for nums in zip(*dims, strict=True)]
    valid(
        len(dims) == a["panels"] and sum(s[0] for s in dims) == a["states"],
        "panel size",
    )
    labels = ["", "TAL", "BAL", "BTL", "BTA", "BTAL"]
    valid([r["padded"] for r in a["runs"]] == labels + labels[::-1], "layout order")
    summary = []
    for k in labels:
        trials = [r for r in a["runs"] if r["padded"] == k]
        padded = {
            tuple(
                m if ax in k else v for ax, v, m in zip("BTAL", s, maximum, strict=True)
            )
            for s in dims
        }
        valid(
            all(
                r["maximum"] == maximum
                and r["unique"] == len(padded)
                and len(r["rounds"]) == 5
                for r in trials
            ),
            "replay axes",
        )
        first = []
        steady = []
        stats = []
        for r in trials:
            rows = r["rounds"]
            stats += rows
            times = [x["forward_ms"] + x["backward_ms"] for x in rows]
            valid(all(x > 0 for x in times), "invalid replay timing")
            first.append(times[0])
            steady.extend(times[1:])

        def peak(key):
            return max(r[key] for r in stats)

        valid(
            peak("max_logit_abs") < 1e-4 and peak("max_grad_relative") < 1e-4,
            "replay tolerance",
        )
        summary.append(
            dict(
                variable="".join(x for x in "BTAL" if x not in k) or "none",
                unique=len(padded),
                first1_ms=round(first[0], 5),
                first2_ms=round(first[1], 5),
                cold_ms=round(median(first), 5),
                warm_ms=round(median(steady), 5),
                max_logit_abs=peak("max_logit_abs"),
                max_grad_relative=peak("max_grad_relative"),
            )
        )
    csvfile(out / "router-axes.csv", summary)
    js(out / "router-axes.json", a)


def diagnostics(root, out, base):
    rs = [root / "remote/runs" / name for name in PHASES]
    profiled = [Run(p) for p in rs]
    for r in profiled:
        validate(r, base)
        valid(r.decisions == base.decisions[: len(r.rows)], "profile decisions")
    csvfile(out / "phases.csv", [breakdown(p) for p in rs])
    example = profiled[0].rows[4]
    valid(
        example["step"] == 5
        and sum(x[0] for x in example["shapes"]) == example["metrics"]["states"],
        "example states",
    )
    source = root / "remote/revs" / STUDY / "router_graph.py"
    valid("capacity(96 if train else 8)" in source.read_text(), "router graph capacity")
    js(
        out / "shapes.json",
        dict(
            **unique_shapes(rs[0]),
            example=dict(
                update=5,
                dimensions=example["shapes"],
                calls=example["calls"],
                states=example["metrics"]["states"],
                capacity=96,
            ),
        ),
    )
    t = []
    for k in TRACES:
        d = root / "shm" / ("ns-" + k)
        r = Run(d)
        validate(r, base)
        y = trace(d)
        valid(
            y["layout"] == k
            and y["update"] == 5
            and y["states"] == base.rows[4]["metrics"]["states"],
            "trace range",
        )
        y["same_decisions"] = int(r.decisions == base.decisions[:5])
        t.append(y)
    csvfile(out / "nsight.csv", t)
    metrics = {}
    for variant in ("script", "throughput"):
        file = root / "remote/runs" / ("parity-" + variant + ".json")
        record = json.loads(file.read_bytes())
        valid(
            record["revision"] == STUDY
            and record["parent"] == PARENT
            and record["layout"] == variant,
            "parity program",
        )
        rows = record["rows"]
        valid(
            len(rows) == 100
            and [r["states"] for r in rows]
            == [a["metrics"]["states"] for a in base.rows[:100]],
            "paired panel",
        )
        metrics[variant] = dict(
            sha=sha(file),
            n=len(rows),
            states=sum(x["states"] for x in rows),
            different_argmax=sum(x["different_argmax"] for x in rows),
            max_over_updates={
                k: max(x[k] for x in rows)
                for k in (
                    "grad_max",
                    "grad_relative",
                    "loss_error",
                    "g_max_abs",
                    "l_max_abs",
                    "max_logit_error",
                )
            },
        )
    pilot = []
    for key, on in (("pair-script-v5", True), ("pair-script-v7", False)):
        f = root / "remote/runs" / (key + ".json")
        a = json.loads(f.read_bytes())
        valid(a["parent"] == PARENT and a["layout"] == "script", "jit control")
        rs = a["rows"][:16]
        valid(
            [r["states"] for r in rs]
            == [x["metrics"]["states"] for x in base.rows[:16]],
            "JIT reference",
        )
        pilot.append(
            dict(
                revision=a["revision"],
                sha=sha(f),
                jit_optimization=on,
                steps=len(rs),
                states=sum(r["states"] for r in rs),
                max_global=max(r["g_max_abs"] for r in rs),
                max_local=max(r["l_max_abs"] for r in rs),
            )
        )
    metrics["script_control"] = pilot
    js(out / "parity.json", metrics)


def verify_states(root, out, base, runs):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import verify
    import torch

    torch.set_num_threads(1)
    archive = root / "shm"
    audits = {}
    pair = {k: runs["r1-" + k] for k in ("native", "script")}
    for name in (
        "direct64",
        "prefix32",
        "resume64",
        "strict-native",
        "strict-faithful",
    ):
        pair[name] = Run(archive / name)
    inventory = []
    for name, r in pair.items():
        validate(r, base)
        step = r.rows[-1]["step"]
        pt = r.path / f"step-{step:05d}.pt"
        ck = verify.load(pt, r.end["checkpoint_sha256"], PARENT)
        audits[name] = ck
        inventory.append(
            dict(
                run=r.name,
                layout=r.cfg["layout"],
                step=step,
                trained=ck["trained_steps"],
                optimizer_step=ck["scheduler_step"],
                parameter_count=ck["counts"]["router"],
                memory_clock=ck["memory"]["clock"],
                bytes=pt.stat().st_size,
                sha256=r.end["checkpoint_sha256"],
                config=sha(pt.parent / "config.json"),
            )
        )
    valid(
        pair["resume64"].cfg["resume"] == pair["prefix32"].end["checkpoint_sha256"],
        "resume source",
    )
    direct = pair["direct64"]
    joined = pair["prefix32"].rows + pair["resume64"].rows
    valid(
        len(joined) == 64
        and all(
            x["metrics"] == y["metrics"] and x["decisions"] == y["decisions"]
            for x, y in zip(direct.rows, joined, strict=True)
        ),
        "resume trajectory",
    )
    compared = {}
    for tag, x, y in [
        ("speed", "native", "script"),
        ("resume", "direct64", "resume64"),
        ("original_reduction", "strict-native", "strict-faithful"),
    ]:
        s = verify.compare(audits[x], audits[y])
        compared[tag] = s
        if tag == "resume":
            valid(all(s["matched"].values()), "resume integrity")
        if tag == "original_reduction":
            valid(
                all(
                    pair[k].cfg["deterministic"]
                    and pair[k].cfg["cublas_workspace"] == ":4096:8"
                    for k in (x, y)
                ),
                "missing deterministic setting",
            )
            s["performance"] = pair[x].matched(pair[y])
            valid(
                all(v for k, v in s["matched"].items() if k not in ("config", "arm")),
                "strict path differs",
            )
        if tag == "speed":
            valid(
                all(
                    s["matched"][k]
                    for k in (
                        "action_rng",
                        "cpu",
                        "gpu",
                        "random",
                        "numpy",
                        "memory",
                        "stream",
                        "parent",
                        "counts",
                    )
                ),
                "trajectory state",
            )
            vals = []
            for k, a in audits[x]["router"].items():
                err = (a.double() - audits[y]["router"][k].double()).abs()
                vals.append(
                    dict(
                        parameter=k,
                        size=err.numel(),
                        max_abs=float(err.max()),
                        l2=float(err.norm()),
                    )
                )
            s["largest_l2"] = sorted(vals, key=lambda r: r["l2"], reverse=True)[:8]
    csvfile(out / "checkpoints.csv", inventory)
    csvfile(out / "recovery-runs.csv", [r.record() for r in list(pair.values())[2:]])
    audit = json.loads((root / "remote/runs/teacher-check.json").read_bytes())
    valid(
        audit["revision"] == STUDY
        and audit["snapshots"]
        == [pair[k].end["checkpoint_sha256"] for k in ["native", "script"]],
        "teacher sources",
    )
    valid(
        audit["teacher_examples"] == 1280
        and all(s["states"] == audit["scores"][0]["states"] for s in audit["scores"]),
        "teacher coverage",
    )
    compared["fixed_actions"] = audit
    compared["full_restart_steps"] = len(joined)
    for case, msg in (
        ("bad-sha", "checkpoint metadata"),
        ("bad-layout", "checkpoint identity"),
    ):
        f = root / "remote/logs" / (case + ".log")
        valid(
            "ValueError: " + msg in f.read_text() and not (archive / case).exists(),
            "negative test",
        )
        compared[case] = dict(error=msg, sha=sha(f))
    js(out / "integrity.json", compared)


def supplement(root, out, base):
    d = root / "remote/runs"
    rows = []
    audits = []
    for i in (1, 2, 3):
        a, b = [Run(d / f"a{i}-{k}") for k in ("script", "policy-script")]
        for r in (a, b):
            validate(r, revision=SUPPLEMENT)
            valid(
                r.cfg["run_config"] == base.cfg["run_config"]
                and r.cfg["mode"] == "plain"
                and not r.cfg["deterministic"],
                "supplementary config",
            )
            valid(
                r.decisions == base.decisions
                and r.end["rng"] == base.end["rng"]
                and r.end["final_memory"] == base.end["final_memory"],
                "supplementary trajectory mismatch",
            )
            rows.append(r.record())
        audits.append(a.matched(b))
    file = d / "pair-policy-script-extra.json"
    trial = json.loads(file.read_bytes())
    valid(
        trial["revision"] == SUPPLEMENT
        and trial["parent"] == PARENT
        and trial["layout"] == "policy-script",
        "wrong supplementary program",
    )
    panel = trial["rows"]
    valid(
        len(panel) == 64
        and [r["states"] for r in panel]
        == [r["metrics"]["states"] for r in base.rows[:64]],
        "supplementary panel",
    )
    csvfile(out / "supplement.csv", rows)
    audit = json.loads((d / "teacher-extra.json").read_bytes())
    primary = json.loads((d / "teacher-check.json").read_bytes())
    previous = Run(root / "shm/base320")
    valid(
        audit["revision"] == "764efae7c7e953c58605c1453363f865435f157f"
        and audit["snapshots"]
        == [
            base.end["checkpoint_sha256"],
            rows[1]["checkpoint"],
            primary["snapshots"][1],
            previous.end["checkpoint_sha256"],
        ]
        and audit["decisions"] == primary["decisions"]
        and [audit["scores"][0], audit["scores"][2]] == primary["scores"]
        and audit["versus_first"][1] == primary["versus_first"][0],
        "wrong supplementary snapshot or disagreement with original paired comparison",
    )
    for cases, counts in zip(audit["changes"], audit["versus_first"], strict=True):
        valid(len(cases) == counts["top1_changes"], "missing action disagreement")
    valid(
        sha(d / "a1-policy-script" / "step-00320.pt") == rows[1]["checkpoint"],
        "saved supplementary state",
    )
    js(
        out / "supplement.json",
        dict(
            revision=SUPPLEMENT,
            pilot=base.matched(previous),
            checkpoint_order=[
                "r1-native",
                "a1-policy-script",
                "r1-script",
                "base320 pilot",
            ],
            pairs=audits,
            states=sum(r["states"] for r in panel),
            grad_relative=max(r["grad_relative"] for r in panel),
            logit_error=max(r["max_logit_error"] for r in panel),
            top1=sum(r["different_argmax"] for r in panel),
            fixed_actions=audit,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    first, runs = main_tables(args.mirror, args.output)
    diagnostics(args.mirror, args.output, first)
    verify_states(args.mirror, args.output, first, runs)
    supplement(args.mirror, args.output, first)
    shape_replay(args.mirror, args.output, first)
