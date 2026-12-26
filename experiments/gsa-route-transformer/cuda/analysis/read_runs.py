"""Small, verifiable exports from an offline mirror of the WSL run directory."""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def valid(test, message):
    if not test:
        raise ValueError(message)


def csvfile(path, rows):
    valid(rows, "empty table")
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.end = json.loads((self.path / "summary.json").read_bytes())
        self.cfg = json.loads((self.path / "identity.json").read_bytes())
        self.rows = [
            json.loads(line)
            for line in (self.path / "steps.jsonl").read_text().splitlines()
        ]
        end = self.end
        valid(
            end["identity_sha"] == sha(self.path / "identity.json")
            and end["metrics_sha"] == sha(self.path / "steps.jsonl"),
            self.name + " hashes",
        )
        valid(
            self.cfg["steps"] == self.rows[-1]["step"]
            and end["steps"] == len(self.rows),
            self.name + " steps",
        )
        valid(
            [x["step"] for x in self.rows]
            == list(range(1 + self.cfg.get("start", 0), self.cfg["steps"] + 1)),
            self.name + " step sequence",
        )
        valid(
            end["states"] == sum(r["metrics"]["states"] for r in self.rows),
            self.name + " states",
        )
        self.ms = [r["ms"] for r in self.rows]
        valid(
            math.isclose(end["ms_per_update"], statistics.mean(self.ms)),
            self.name + " timing",
        )
        self.decisions = [r.get("decisions") for r in self.rows]

    def record(self):
        x = self.end

        def peak(k):
            return round(x[k] / (2**20), 2)

        def mean(xs):
            return round(statistics.mean(xs), 5)

        v = self.ms
        return dict(
            run=self.name,
            layout=self.cfg["layout"],
            mode=self.cfg["mode"],
            n=x["steps"],
            states=x["states"],
            deterministic=int(self.cfg.get("deterministic", False)),
            wall_s=round(x["wall_s"], 5),
            mean_ms=mean(v),
            first_ms=round(v[0], 4),
            steady_ms=mean(v[5:]) if len(v) > 5 else "",
            median_ms=round(statistics.median(v), 5),
            p95_ms=round(sorted(v)[math.ceil(0.95 * len(v)) - 1], 5),
            states_per_s=round(1000 / x["ms_per_state"], 5),
            allocated_MiB=peak("allocated"),
            reserved_MiB=peak("reserved"),
            policy_calls=x.get("policy", {}).get("calls", ""),
            policy_fallbacks=x.get("policy", {}).get("misses", ""),
            train_calls=x.get("training", {}).get("calls", ""),
            train_fallbacks=x.get("training", {}).get("misses", ""),
            encoder_fallbacks=x.get("fallback", ""),
            revision=self.cfg["revision"],
            identity=x["identity_sha"],
            log=x["metrics_sha"],
            router=x["router"],
            checkpoint=x.get("checkpoint_sha256", ""),
            memory=x["final_memory"],
            action_cuda_rng=x["rng"],
            decision_digest=digest(self.decisions) if all(self.decisions) else "",
        )

    def matched(self, other):
        for k in (
            "parent",
            "seed",
            "original",
            "device",
            "torch",
            "cuda",
            "threads",
            "tf32",
            "steps",
        ):
            valid(self.cfg[k] == other.cfg[k], k + " mismatch")
        valid(self.end["anchor"] == other.end["anchor"], "different anchor")
        valid(all(self.decisions) and all(other.decisions), "need decision hashes")
        pairs = list(zip(self.rows, other.rows, strict=True))
        same = [a["decisions"] == b["decisions"] for a, b in pairs]
        loss = [abs(a["metrics"]["loss"] - b["metrics"]["loss"]) for a, b in pairs]
        return dict(
            reference=self.name,
            candidate=other.name,
            steps=len(pairs),
            same_decisions=sum(same),
            first_changed_step=1 + same.index(False) if False in same else "",
            same_metrics=sum(a["metrics"] == b["metrics"] for a, b in pairs),
            max_loss_delta=max(loss) if all(same) else "",
            mean_loss_delta=statistics.mean(loss) if all(same) else "",
            same_memory=int(self.end["final_memory"] == other.end["final_memory"]),
            same_rng=int(self.end["rng"] == other.end["rng"]),
            same_router=int(self.end["router"] == other.end["router"]),
            speedup=round(self.end["ms_per_update"] / other.end["ms_per_update"], 5),
            throughput_ratio=round(
                self.end["ms_per_state"] / other.end["ms_per_state"], 5
            ),
        )
