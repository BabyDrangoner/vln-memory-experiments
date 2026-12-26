"""Rebuild the offline HTML copy from the compact tables, without a server."""

import argparse
import csv
import json
from pathlib import Path
import re


def payload(out):
    def value(x):
        if not x:
            return None
        try:
            return int(x) if x.lstrip("-").isdigit() else float(x)
        except ValueError:
            return x

    def table(name, cols):
        keys = cols.split()
        with (out / (name + ".csv")).open() as f:
            return [{k: value(row[k]) for k in keys} for row in csv.DictReader(f)]

    def data(name):
        return json.loads((out / (name + ".json")).read_bytes())

    runs = table(
        "runs",
        "run layout n mean_ms median_ms p95_ms first_ms states_per_s wall_s states allocated_MiB reserved_MiB",
    )
    steps = table(
        "steps",
        "round step native_ms script_ms native_states abs_delta same_decisions mem_queries mem_writes",
    )
    check = data("integrity")
    extra = data("supplement")["fixed_actions"]
    views = []
    for i in range(1, 4):
        pair = [r for r in runs if r["run"] in [f"r{i}-native", f"r{i}-script"]]
        series = [r for r in steps if r["round"] == i]
        if (
            len(pair) != 2
            or len(series) != 320
            or not all(x["same_decisions"] for x in series)
        ):
            raise ValueError("matched full runs required")
        views.append(
            dict(
                base=pair[0],
                fast=pair[1],
                rows=[
                    [
                        round(r["native_ms"], 3),
                        round(r["script_ms"], 3),
                        r["native_states"],
                        float("%.5g" % r["abs_delta"]),
                    ]
                    for r in series
                ],
            )
        )
    return dict(
        rounds=views,
        variants=table(
            "ablations",
            "layout median_ms speedup states_per_s same_steps first_change r1_ms r2_ms r3_ms states_min states_max",
        ),
        supplement=table(
            "supplement", "run layout mean_ms states allocated_MiB reserved_MiB"
        ),
        extra_decisions=extra["versus_first"][0]["top1_changes"],
        process=table("process", "run layout elapsed_s loop_s checkpoint"),
        phases=table(
            "phases",
            "layout first last text other_online graph_encoders targets_loss backward clip_optimizer residual",
        ),
        traces=table(
            "nsight", "layout states update launch graph stream_sync kernels h2d d2h"
        ),
        shapes=data("shapes"),
        axes=table("router-axes", "variable unique cold_ms warm_ms"),
        panel_count=data("router-axes")["panels"],
        parity=data("parity"),
        audit=dict(
            states=check["fixed_actions"]["scores"][0]["states"],
            agreement=check["fixed_actions"]["versus_first"][0],
            queries=sum(r["mem_queries"] for r in steps if r["round"] == 1),
            writes=sum(r["mem_writes"] for r in steps if r["round"] == 1),
            changes=extra["changes"][1],
            pilot=extra["changes"][2],
            strict=check["original_reduction"]["performance"],
            weights=check["speed"]["relative_router_l2"],
            restart=check["full_restart_steps"],
        ),
    )


def embed(source, output, measurements):
    content = json.dumps(
        measurements, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).replace("<", "\\u003c")
    html, n = re.subn(
        r'(<script type="application/json" id="data">).*?(</script>)',
        lambda m: m[1] + content + m[2],
        source.read_text(),
        flags=re.S,
    )
    if n != 1:
        raise ValueError("expected one data block")
    with output.open("x") as stream:
        stream.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    embed(args.template, args.output, payload(args.tables))
