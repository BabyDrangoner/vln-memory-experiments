"""Summarize a CUDA-profiler-API bounded nsys SQLite export.

Quantities from this trace explain composition. Use plain runs for throughput.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def rows(folder):
    path = folder.with_suffix(".sqlite")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        identity = json.loads((folder / "identity.json").read_bytes())
        steps = [
            json.loads(line)
            for line in (folder / "steps.jsonl").read_text().splitlines()
        ]
        if identity["mode"] != "kernels" or len(steps) != identity["steps"]:
            raise ValueError("incomplete single-update trace")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        r = dict(
            run=folder.name,
            layout=identity["layout"],
            revision=identity["revision"],
            update=len(steps),
            states=steps[-1]["metrics"]["states"],
            trace_sha=sha,
        )
        prefixes = dict(
            cudaLaunchKernel="launch",
            cudaGraphLaunch="graph",
            cudaStreamSynchronize="stream_sync",
            cudaMemcpyAsync="copy_api",
        )
        for col in prefixes.values():
            r[col] = 0
            r[col + "_ms"] = 0.0
        for api, n, ms in db.execute(
            """select i.value,count(*),sum(end-start)*1e-6 from CUPTI_ACTIVITY_KIND_RUNTIME r
            join StringIds i on r.nameId=i.id group by i.value"""
        ):
            api = api.split("_v")[0]
            if api in prefixes:
                key = prefixes[api]
                r[key] += n
                r[key + "_ms"] += round(ms, 6)
        r["kernels"], ms = db.execute(
            "select count(*),sum(end-start)*1e-6 from CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        if not r["kernels"]:
            raise ValueError("no device events")
        r["kernel_sum_ms"] = round(ms, 6)
        for kind, label in [(1, "h2d"), (2, "d2h"), (8, "d2d")]:
            r[label], r[label + "_bytes"] = db.execute(
                "select count(*),coalesce(sum(bytes),0) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=?",
                (kind,),
            ).fetchone()
        return r
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    traces = [rows(d) for d in p.parse_args().folders]
    out = csv.DictWriter(sys.stdout, fieldnames=list(traces[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(traces)
