"""Check the published summaries and HTML. Standard library only, no GPU or data."""

import csv
import json
import hashlib
import math
from pathlib import Path
from datetime import datetime
import re
from statistics import mean, median

from embed import payload

ROOT = Path(__file__).resolve().parents[4] / "results/20261226-gsa-cuda"


def require(ok, name):
    if not ok:
        raise ValueError(name)


def close(a, b, tol=0.00002):
    require(
        math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0),
        f"{a} differs from {b}",
    )


def check(directory):
    def rows(name):
        with (directory / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    def obj(name):
        return json.loads((directory / (name + ".json")).read_text())

    runs = {r["run"]: r for r in rows("runs")}
    pairs = rows("pairs")
    steps = rows("steps")
    require(len(steps) == 960 and len(pairs) == 3, "three 320-step pairs")
    windows = rows("first100")
    require(len(windows) == 30, "missing 100-step windows")
    for i, pair in enumerate(pairs, 1):
        s = [r for r in steps if int(r["round"]) == i]
        require([int(r["step"]) for r in s] == list(range(1, 321)), "update sequence")
        require(
            all(
                r["same_decisions"] == "1" and r["native_states"] == r["script_states"]
                for r in s
            ),
            "decision changes",
        )
        for key in ("native", "script"):
            r = runs[f"r{i}-{key}"]
            require(
                r["revision"] == obj("identity")["revision"]
                and r["deterministic"] == "0",
                "mixed revisions or runtime",
            )
            elapsed = [float(p[key + "_ms"]) for p in s]
            close(mean(elapsed), r["mean_ms"])
            close(median(elapsed), r["median_ms"])
            close(sorted(elapsed)[303], r["p95_ms"])
            close(mean(elapsed[5:]), r["steady_ms"])
            require(
                sum(int(p[key + "_states"]) for p in s) == int(r["states"]),
                "state count",
            )
            close(1000 * int(r["states"]) / sum(elapsed), r["states_per_s"], 0.0001)
            w = next(row for row in windows if row["run"] == r["run"])
            close(mean(elapsed[:100]), w["ms"])
        a, b = (runs[pair[k]] for k in ("reference", "candidate"))
        digest = hashlib.sha256(
            json.dumps([r["decisions"] for r in s], separators=(",", ":")).encode()
        ).hexdigest()
        require(
            a["decision_digest"] == digest
            and all(r["mem_queries"] == r["native_states"] for r in s),
            "online state or memory count",
        )
        for field in ("memory", "action_cuda_rng", "decision_digest"):
            require(a[field] and a[field] == b[field], field)
        close(float(a["mean_ms"]) / float(b["mean_ms"]), pair["speedup"])
        close(max(float(x["abs_delta"]) for x in s), pair["max_loss_delta"], 1e-10)
        for r in s:
            close(
                abs(float(r["native_loss"]) - float(r["script_loss"])),
                r["abs_delta"],
                2e-10,
            )
    outer = rows("process")
    require(len(outer) == 6, "missing process intervals")
    for x in outer:
        r = runs[x["run"]]
        t0, t1 = [
            datetime.strptime(x[k], "%Y/%m/%d %H:%M:%S.%f") for k in ("start", "end")
        ]
        close((t1 - t0).total_seconds(), x["elapsed_s"])
        close(r["wall_s"], x["loop_s"])
        require(
            float(x["elapsed_s"]) > float(x["loop_s"])
            and int(x["checkpoint"]) == int(bool(r["checkpoint"])),
            "process boundaries",
        )
    for pair in rows("repeats"):
        a, b = [runs[pair[k]] for k in ("reference", "candidate")]
        require(
            a["layout"] == b["layout"] and a["decision_digest"] == b["decision_digest"],
            "within-layout trial",
        )
        loss = {
            r: [float(x[a["layout"] + "_loss"]) for x in steps if x["round"] == r[1]]
            for r in [a["run"], b["run"]]
        }
        close(
            max(abs(v - w) for v, w in zip(*loss.values())),
            pair["max_loss_delta"],
            2e-10,
        )
    for r in rows("ablations"):
        w = [y for y in windows if y["layout"] == r["layout"]]
        require(
            len(w) == 3
            and sum(int(y["same_steps"]) for y in w) == int(r["same_steps"]),
            "short comparison",
        )
        for key, stat in [
            ("ms", "median_ms"),
            ("steady_ms", "steady_ms"),
            ("states_per_s", "states_per_s"),
        ]:
            close(median(float(y[key]) for y in w), r[stat])
    for r in rows("nsight"):
        require(
            int(r["states"]) == int(steps[4]["native_states"])
            and int(r["update"]) == 5,
            "trace range",
        )
    e = obj("shapes")["example"]
    require(
        sum(d[0] for d in e["dimensions"])
        == int(steps[e["update"] - 1]["native_states"])
        == e["states"],
        "state illustration",
    )
    require(
        len(e["dimensions"]) == e["calls"]["anchor"] == e["calls"]["router"]
        and e["calls"]["backward"] == 1,
        "call counts",
    )
    integrity = obj("integrity")
    require(
        all(integrity["resume"]["matched"].values())
        and integrity["full_restart_steps"] == 64,
        "restart",
    )
    fixed = integrity["fixed_actions"]
    require(
        fixed["snapshots"]
        == [runs["r1-" + k]["checkpoint"] for k in ("native", "script")],
        "incorrect snapshots",
    )
    checks = {r["run"]: r for r in rows("checkpoints")}
    raw = {r["run"]: r for r in rows("recovery-runs")}
    for k, rec in checks.items():
        item = runs.get(k) or raw[k]
        require(
            item["checkpoint"] == rec["sha256"]
            and int(rec["trained"]) == 41856 + int(rec["step"]),
            "checkpoint or step",
        )
    strict = integrity["original_reduction"]
    a, b = raw["strict-native"], raw["strict-faithful"]
    require(
        a["deterministic"] == b["deterministic"] == "1"
        and a["router"] == b["router"]
        and strict["relative_router_l2"] == 0,
        "faithful run",
    )
    require(
        all(v for k, v in strict["matched"].items() if k not in ("arm", "config")),
        "faithful state",
    )
    close(float(a["mean_ms"]) / float(b["mean_ms"]), strict["performance"]["speedup"])
    extra = obj("supplement")
    additional = {r["run"]: r for r in rows("supplement")}
    require(len(additional) == 6 and len(extra["pairs"]) == 3, "supplement")
    for x in extra["pairs"]:
        a, b = [additional[x[k]] for k in ("reference", "candidate")]
        require(
            a["decision_digest"]
            == b["decision_digest"]
            == runs["r1-native"]["decision_digest"],
            "additional decisions",
        )
        close(float(a["mean_ms"]) / float(b["mean_ms"]), x["speedup"])
    audit = extra["fixed_actions"]
    require(
        [audit["snapshots"][i] for i in (0, 2)] == fixed["snapshots"]
        and audit["snapshots"][1] == additional["a1-policy-script"]["checkpoint"]
        and audit["decisions"] == fixed["decisions"]
        and audit["versus_first"][1] == fixed["versus_first"][0],
        "supplementary snapshots",
    )
    for group, metric in zip(audit["changes"], audit["versus_first"]):
        require(len(group) == metric["top1_changes"], "missing disagreement")
        for c in group:
            require(
                c["before"] != c["after"]
                and c["base"]["p_before"] >= c["base"]["p_after"]
                and c["candidate"]["p_before"] <= c["candidate"]["p_after"],
                "action rankings",
            )
    replay = obj("router-axes")
    require(
        replay["revision"] == obj("identity")["programs"]["axes"]
        and replay["decisions"] == [x["decisions"] for x in steps[:6]]
        and replay["states"] == sum(int(x["native_states"]) for x in steps[:6]),
        "Router replay state count",
    )
    axes = rows("router-axes")
    require(len(axes) == 6 and len(replay["runs"]) == 12, "replay size")
    for r in axes:
        trials = [
            a
            for a in replay["runs"]
            if ("".join(x for x in "BTAL" if x not in a["padded"]) or "none")
            == r["variable"]
        ]
        require(
            len(trials) == 2 and all(int(r["unique"]) == t["unique"] for t in trials),
            "Router axis",
        )
        durations = [
            [a["forward_ms"] + a["backward_ms"] for a in t["rounds"]] for t in trials
        ]
        close(median(x[0] for x in durations), r["cold_ms"])
        close(median(x for t in durations for x in t[1:]), r["warm_ms"])
        for k in ("max_logit_abs", "max_grad_relative"):
            close(max(a[k] for t in trials for a in t["rounds"]), r[k], 1e-12)
    html = (directory / "training-speed.html").read_text()
    block = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', html, flags=re.S
    )
    require(block and json.loads(block[1]) == payload(directory), "HTML data mismatch")
    require(
        not re.search(r"<(?:script|link|img)[^>]+(?:src|href)=[^>]+", html),
        "external dependency",
    )
    print(
        f"Verified {len(steps)} paired updates, {len(windows)} timing windows, snapshots, traces and embedded chart data"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=ROOT)
    check(p.parse_args().directory)
