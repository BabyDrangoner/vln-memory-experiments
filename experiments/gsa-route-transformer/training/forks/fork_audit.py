"""Paired reports using only completed train_dev rollouts. Never selects a candidate."""

import argparse
from collections import Counter
from pathlib import Path
import time
from audit_ablation import trajectories, compare
from fork_plan import BASE, FIRST
from pipeline import check, read, sha, save


def panels(data, identity, rows):
    (name,) = [n for n in identity["assets"] if n.startswith("annotations/")]
    check(sha(data / name) == identity["assets"][name], "training annotations")
    scans = {k[0] for k in rows}
    graphs = {}
    for scan in scans:
        name_graph = f"connectivity_full/{scan}_connectivity.json"
        check(
            sha(data / name_graph) == identity["assets"][name_graph],
            "connectivity mismatch",
        )
        raw = read(data / name_graph)
        graphs[scan] = {
            v["image_id"]: [
                raw[j]["image_id"]
                for j, a in enumerate(v["unobstructed"])
                if a and raw[j]["included"]
            ]
            for v in raw
            if v["included"]
        }
    labels = {}
    for item in read(data / name):
        s = item["scan"]
        if s not in scans:
            continue
        seen = set()
        free = set()
        count = 0
        for v in item["path"]:
            seen.add(v)
            free.update(graphs[s][v])
            free.difference_update(seen)
            count += len(free)
        for j, tokens in enumerate(item["instr_encodings"]):
            key = (s, str(item["path_id"]) + "_" + str(j))
            check(key not in labels, "duplicate dev ID")
            labels[key] = (count >= 10 * len(item["path"]), len(tokens) >= 48)
    groups = {"all": list(rows), "dense": [], "long_dense": [], "other": []}
    for key in rows:
        s, _, iid = key
        dense, long = labels[s, iid]
        groups["dense" if dense else "other"].append(key)
        if dense and long:
            groups["long_dense"].append(key)
    check(
        [len(v) for v in groups.values()] == [2890, 519, 78, 2371],
        "unmatched development groups",
    )
    return groups


def group_report(a, b, keys):
    def pick(src):
        return {k: src[k] for k in keys}

    changes = compare(pick(a), pick(b))
    count = Counter(
        (1 if v["sr_pp"] > 0 else -1 if v["sr_pp"] < 0 else 0)
        for v in changes["scenes"].values()
    )
    return dict(
        **changes["overall"],
        sr=100 * sum(b[k]["sr"] for k in keys) / len(keys),
        spl=100 * sum(b[k]["spl"] for k in keys) / len(keys),
        scenes_up=count[1],
        scenes_down=count[-1],
    )


def main(folder, parent, data, watch):
    original = parent / "scores/combined-01536/627/dev"
    ident, baseline = trajectories(original, BASE)
    groups = panels(data, ident, baseline)
    observed = {}
    control = None
    print(
        "matched train_dev groups", {k: len(v) for k, v in groups.items()}, flush=True
    )
    while True:
        path = folder / "development.json"
        scores = read(path) if path.exists() else {}
        for name in sorted(scores, key=lambda key: key != "control-00320"):
            if name in observed:
                continue
            score = scores[name]
            c = folder / "scores" / name / "627/dev"
            protocol, after = trajectories(c, score["sha256"])
            check(
                ident == protocol and list(baseline) == list(after),
                "changed dev panel or order",
            )
            check(score["identity"] == sha(c / "identity.json"), "different grade")
            record = read(
                folder / "runs" / score["arm"] / f"step-{score['step']:05d}.json"
            )
            check(score["sha256"] == record["sha256"], "different checkpoint")
            if score["arm"] == "control" and score["step"] == FIRST:
                control = after
            check(control is not None, "missing same-step control")
            entry = dict(
                sha256=score["sha256"],
                vs_parent={
                    label: group_report(baseline, after, keys)
                    for label, keys in groups.items()
                },
            )
            if score["step"] == FIRST:
                entry["vs_control"] = {
                    label: group_report(control, after, keys)
                    for label, keys in groups.items()
                }
            observed[name] = entry
            save(
                folder / "paired-dev.json",
                dict(parent=BASE, script=sha(Path(__file__)), results=observed),
            )
            print(name, entry["vs_parent"]["all"], flush=True)
        if (
            not watch
            or len(observed) == 10
            or read(folder / "status.json")["phase"] in ("hold", "error", "complete")
        ):
            break
        time.sleep(25)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "parent", "data"):
        p.add_argument(name, type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    main(args.root, args.parent, args.data, args.watch)
