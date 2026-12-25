"""Recheck immutable paired train_dev traces and saved states as soon as the grade is registered."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import json
from pipeline import check, immutable, read, sha

root = Path(os.environ["HW"])
with (root / "post-audit.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for i in range(180):
        state = read(root / "status.json")["phase"]
        check(
            state != "error" and not (root / "study-error.json").exists(),
            "check trial logs",
        )
        if (root / "selection.json").is_file() or (root / "retained.json").is_file():
            break
        time.sleep(12)
    else:
        raise TimeoutError("no registered decision")
    registered = read(root / "development.json")
    check(len(registered) == 2, "missing grade")
    for name, target in [
        ("halfstop_verify", "verified-states"),
        ("halfstop_failures", "dev-failures"),
    ]:
        cmd = [
            sys.executable,
            "-B",
            root / "code" / (name + ".py"),
            root,
            os.environ["Z"],
            os.environ["F"],
        ]
        value = json.loads(subprocess.check_output(cmd))
        check(value["script"] == sha(root / "code" / (name + ".py")), "audit digest")
        if name == "halfstop_verify":
            check(len(value["results"]) == 1, "incomplete states")
        else:
            for k in ("halfstop",):
                d = value["results"][k]
                ref = registered[k + "-00320"]
                check(
                    d["checkpoint"] == ref["sha256"]
                    and d["identity"] == ref["identity"],
                    "trace identity",
                )
                check(
                    abs(
                        d["groups"]["all"]["counts"]["success"] * 100 / 2890 - ref["sr"]
                    )
                    < 1e-6,
                    "score",
                )
        immutable(root / (target + ".json"), value)
        print("verified", target, flush=True)
