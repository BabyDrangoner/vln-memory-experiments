"""Paired closed-loop train_dev audit against the archived native H14 V2 tours."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "outputs/h14-counter-20261213/collect1"
# Only these train_dev panels feed this audit. Never substitute the recorded trial branches.
PANELS = {
    "discovery": (411, "3c6b061b4dba465cef34e3a7f227c00f7abd7d5cbb3618151776ec6b48082321",
                  "9769e201e2baf570f104829035960703a197e85e9cf80f848efc799d4c1af348"),
    "confirm": (552, "21ee2760bbf3b870f1dddef7f588d79e42e8f334db23f990c8c8c6b1490d16a6",
                "37c4c650d1b7ff73926f570c4cd0307d9afd6c349acb5763e0393f3877e6e652"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(scores):
    n = len(scores)
    hits = sum(s["success"] for s in scores)
    return dict(successes=hits, sr=100*hits/n, spl=100*math.fsum(s["spl"] for s in scores)/n,
                ne=math.fsum(s["ne"] for s in scores)/n)


def load(root, panel, native):
    folder = root / panel
    tag = str(folder)
    n, t_sha, i_sha = PANELS[panel]
    summary = json.loads((folder / "summary.json").read_bytes())
    if native:
        check((summary["timeline_sha256"], summary["identity_sha256"]) == (t_sha, i_sha), tag)
    for stem, ext in (("identity", ".json"), ("timeline", ".jsonl.gz")):
        digest = hashlib.sha256((folder / (stem + ext)).read_bytes()).hexdigest()
        check(digest == summary[stem+"_sha256"], tag + " inconsistent " + stem)
    ident = json.loads((folder / "identity.json").read_bytes())
    check(summary["split"] == ident["split"] == "train_dev" and
          ident["panel"] == summary["arm"] == panel and summary["n"] == n, tag)
    roster = [(scan, ix, iid) for scan, tours in ident["tours"].items()
              for ids in tours for ix, iid in enumerate(ids)]
    check(all(len(tours) == 1 for tours in ident["tours"].values()) and
          len(roster) == n == len({iid for _, _, iid in roster}), tag + " roster")
    rows = {}
    with gzip.open(folder / "timeline.jsonl.gz", "rt") as f:
        for key, line in zip(roster, f, strict=True):
            record = json.loads(line)
            row = record["native"] if native else record
            check((row["scan"], record["index"], row["iid"]) == key, tag + " episode order")
            score = row["score_dev"]
            check(score["n"] == 1 and math.isfinite(score["ne"]) and score["ne"] >= 0
                  and score["success"] == int(score["ne"] < 3) and 0 <= score["spl"] <= score["success"],
                  tag + " score")
            route = tuple(v for leg in row["paths"] for v in leg)
            check(route[-1] == row["virtual"][-1][-1], tag + " end")
            switched = row["counts"].get("fork_switches", 0)
            check(switched == sum(x["switch"] for x in row.get("fork_log", []))
                  and switched in (0, 1) and not (native and switched), tag + " switch")
            rows[key] = (score, route, switched)
    for k, value in metrics([s for s, _, _ in rows.values()]).items():
        if k != "ne" or not native:  # Original summary omitted NE. It is present in score_dev.
            check(math.isclose(value, summary[k], abs_tol=1e-9), tag + " " + k)
    check(sum(r[2] for r in rows.values()) == summary["counts"].get("fork_switches", 0), tag)
    return rows, ident, {key: summary[key] for key in ("identity_sha256", "timeline_sha256")}


def pair(root, panel):
    a, old, ref = load(BASE, panel, True)
    b, new, run = load(root, panel, False)
    check(list(a) == list(b) and old["model"] == new["model"], panel + " roster or backbone")
    for k in ("decoder", "head_sha256", "scope", "steps", "seed", "train_feature_drop",
              "defer", "tour_routes", "plan_aim", "pose_capacity"):
        check(old["config"][k] == new["config"][k], panel + " config: " + k)
    files = {Path(k).name: v for k, v in new["sha"].items()}
    for k, v in old["sha"].items():
        name = Path(k).name
        if name not in {"collect.py", "config.json", "policy.py", "revision.json"}:
            check(files.get(name) == v, panel + " asset: " + name)
    pairs, prior_switch = [], set()
    for key, (sa, pa, _) in a.items():
        sb, pb, switch = b[key]
        scan, _, _ = key
        check(pa[0] == pb[0], panel + " start")
        pairs.append(dict(native=sa, candidate=sb, switch=bool(switch), prior=scan in prior_switch,
                          path_changed=pa != pb, end_changed=pa[-1] != pb[-1]))
        if switch:
            prior_switch.add(scan)
    return pairs, dict(native=ref, candidate=run), set(old["tours"])


def compare(rows):
    if not rows:
        return {"n": 0}
    old, new = (metrics([r[k] for r in rows]) for k in ("native", "candidate"))
    changes = [r["candidate"]["success"] - r["native"]["success"] for r in rows]
    return dict(n=len(rows), native=old, candidate=new, rescued=changes.count(1), hurt=changes.count(-1),
                net=sum(changes), sr_delta_pp=new["sr"] - old["sr"], spl_delta_pp=new["spl"] - old["spl"],
                ne_delta_m=new["ne"] - old["ne"], path_changed=sum(r["path_changed"] for r in rows),
                end_changed=sum(r["end_changed"] for r in rows))


def report(rows):
    return dict(**compare(rows), switched=compare([r for r in rows if r["switch"]]),
                no_switch=compare([r for r in rows if not r["switch"]]),
                no_switch_before_any_switch=compare([r for r in rows if not r["switch"] and not r["prior"]]),
                no_switch_after_earlier_switch=compare([r for r in rows if not r["switch"] and r["prior"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with discovery/ and confirm/ rollouts")
    parser.add_argument("--out", type=Path, help="new JSON file, defaults to stdout")
    args = parser.parse_args()
    result = dict(split="train_dev", baseline="H14 V2 native, archived before counterfactual trials",
                  units="Episode-weighted SR and SPL in percent, NE in metres. Deltas are candidate minus native.",
                  interpretation="Switch labels refer to this instruction only. Earlier changes can affect later "
                  "memory even on switched instructions. Subgroups cannot isolate causal effects. "
                  "Discovery was used for selection. Combined is descriptive only.", inputs={})
    scans, all_rows = set(), []
    for name in PANELS:
        rows, result["inputs"][name], houses = pair(args.root, name)
        check(not scans.intersection(houses), "overlapping panels")
        scans.update(houses)
        result[name] = report(rows)
        all_rows.extend(rows)
    result["combined"] = report(all_rows)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
