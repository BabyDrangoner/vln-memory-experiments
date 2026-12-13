"""Replay planner traces without model, simulator, labels or a preloaded map.

Usage: python verify_approach.py new.jsonl.gz baseline.jsonl.gz --out audit.json
Optimality is conditional on each committed physical segment and its actual
initial camera pose. It does not imply optimality across future decisions.
"""
import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path


CAPACITY = 128


def view(index):
    assert type(index) is int and 0 <= index < 36, index
    return index


def costs(a, b):
    yaw = abs(a % 12 - b % 12)
    yaw = min(yaw, 12 - yaw)
    pitch = abs(a // 12 - b // 12)
    return max(yaw, pitch), yaw + pitch


def optimum(start, windows):
    # Backward cost-to-go on the camera lattice. Translation preserves pose.
    future = {v: 0 for v in windows[-1]}
    for choices in reversed(windows[:-1]):
        future = {u: min(costs(u, v)[0] + c for v, c in future.items()) for u in choices}
    return min(costs(start, v)[0] + c for v, c in future.items())


def greedy(start, windows):
    # Use the production tie order locally, with no look-ahead.
    total = 0
    for options in windows:
        turns, _, start = min((*costs(start, v), v) for v in options)
        total += turns
    return total, start


@dataclass
class Tour:
    scan: str
    photos: dict = field(default_factory=dict)
    windows: dict = field(default_factory=dict)
    lru: OrderedDict = field(default_factory=OrderedDict)
    members: list = field(default_factory=list)


def observe(event, tour, pose, origin, planned):
    vp = event["at"]
    assert vp not in tour.photos and event["stamp"] == len(tour.photos) + 1
    tour.photos[vp] = (*origin, event["stamp"])
    if planned:
        assert event["real_view"] == pose
        options = event["aim_windows"]
        visible = event["visible"]
        assert len(visible) == len(options) and set(options) == {v[0] for v in visible}
        for dest, point, _ in visible:
            indices = options[dest]
            assert isinstance(indices, list) and len(set(indices)) == len(indices)
            assert dest != vp and point in indices
            tour.windows[vp, dest] = tuple(map(view, indices))


def query(event, tour, iid, counts, planned):
    vp = event["virtual_vp"]
    assert tour.photos[vp] == (event["source_iid"], event["source_step"], event["source_stamp"])
    assert event["current_clock"] == len(tour.photos)
    key = event["source_stamp"], view(event["virtual_heading_view"])
    counts["queries"] += 1
    counts["off_location_queries"] += vp != event["physical_vp"]
    counts["cross_instruction_queries"] += event["source_iid"] != iid
    if planned:
        hit = key in tour.lru
        assert event["pano_hit"] is hit, (key, hit)
        if hit:
            counts["pano_hits"] += 1
            counts["hits_after_instruction_change"] += tour.lru.pop(key) != iid
        else:
            counts["pano_forwards"] += 1
            if len(tour.lru) == CAPACITY:
                tour.lru.popitem(last=False)
                counts["evictions"] += 1
        tour.lru[key] = iid


def drive(event, tour, vp, pose, continuous, counts, planned):
    edges = event["simulated_edges"]
    assert edges and vp == event["from_vp"]
    if planned:
        assert len(event["aim_views"]) == len(edges)
    start, turns, meters = pose, 0, 0.0
    segment, windows = [], []
    for k, (src, dest, index, rotations, distance) in enumerate(edges):
        assert src == vp and src in tour.photos and index > 0 and distance > 0
        assert type(rotations) is int and rotations >= 0
        if planned:
            options = tour.windows[src, dest]
            aim = view(event["aim_views"][k])
            assert aim in options and rotations == costs(pose, aim)[0], (src, dest, pose, aim)
            windows.append(options)
            pose = aim
        vp = dest
        segment.append(dest)
        turns += rotations
        meters += distance
    assert vp == event["to"] and math.isclose(meters, event["charged_m"], abs_tol=1e-6)
    if planned:
        best = optimum(start, windows)
        local, _ = greedy(start, windows)
        online, continuous = greedy(continuous, windows)
        assert turns == best <= local, (turns, best, local)
        counts["dp_minimum"] += best
        counts["greedy_same_start"] += local
        counts["greedy_continuous"] += online
        counts["segments_beating_local_greedy"] += best < local
        counts["multi_edge_segments"] += len(edges) > 1
    counts["physical_edges"] += len(edges)
    counts["physical_graph_actions"] += 1
    counts["camera_aim_rotations"] += turns
    counts["meters"] += meters
    return segment, pose, continuous


def replay(row, tours, planned):
    iid, scan, events = row["iid"], row["scan"], row["events"]
    reset = events[0]
    assert reset["event"] == "reset" and events[-1]["event"] == "physical_stop"
    tour = tours.setdefault(reset["robot_tour"], Tour(scan))
    assert tour.scan == scan and reset["clock"] == reset["previous_real_panoramas"] == len(tour.photos)
    tour.members.append(iid)
    vp = reset["at"]
    pose = continuous = view(reset["view"])
    paths, virtual = [[vp]], [[vp]]
    counts = Counter()
    decisions, acquisitions, queries = [], [], []
    terminal = False
    for event in events[1:]:
        kind = event["event"]
        if kind == "physical_panorama":
            assert vp == event["at"] and not terminal
            observe(event, tour, pose, (iid, len(queries)), planned)
            acquisitions.append((vp, event["stamp"], len(queries)))
            counts["real_panorama_acquisitions"] += 1
        elif kind == "memory_forward":
            assert vp == event["physical_vp"] and not terminal
            assert len(queries) == len(decisions) == event["decision"]
            assert event["virtual_vp"] == virtual[-1][-1]
            query(event, tour, iid, counts, planned)
            queries.append((event["virtual_vp"], event["virtual_heading_view"], event["source_iid"],
                            event["source_step"], event["source_stamp"]))
        elif kind == "thought_action":
            assert not terminal and len(decisions) == event["decision"] == len(queries) - 1
            terminal = event["terminal"]
            segment = event["virtual_segment"]
            if segment:
                virtual.append(segment)
            assert event["virtual_target"] == virtual[-1][-1]
            decisions.append((terminal, event["virtual_target"], segment))
        elif kind == "actual_graph_action":
            assert event["decision"] in (len(queries), len(queries)-1)
            segment, pose, continuous = drive(event, tour, vp, pose, continuous, counts, planned)
            paths.append(segment)
            vp = segment[-1]
        elif kind == "physical_stop":
            assert terminal and event is events[-1] and event["at"] == vp == virtual[-1][-1]
        else:
            raise ValueError(f"Unknown event {kind!r}")
    assert paths == row["paths"] and virtual == row["virtual"]
    assert 1 <= len(queries) <= 15 and len(acquisitions) <= 15 and len(paths) <= 16
    billed = ["queries", "real_panorama_acquisitions", "physical_edges", "physical_graph_actions",
              "off_location_queries", "camera_aim_rotations"]
    if planned:
        billed += ["pano_hits", "pano_forwards", "evictions"]
    for key in billed:
        assert counts[key] == row["counts"].get(key, 0), (key, counts[key], row["counts"])
        counts.setdefault(key, 0)
    return dict(scan=scan, start=(paths[0][0], reset["view"]), paths=paths, virtual=virtual,
                end=vp, decisions=decisions, acquisitions=acquisitions, queries=queries, counts=counts)


def load(path, planned):
    tours, records, totals = {}, {}, Counter()
    with gzip.open(path, "rt") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            iid = row["iid"]
            try:
                assert iid not in records
                records[iid] = replay(row, tours, planned)
                totals.update(records[iid]["counts"])
            except (AssertionError, KeyError, IndexError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number} iid={iid} failed replay: {exc}") from exc
    assert records
    return records, totals, sorted(tuple(t.members) for t in tours.values())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def reduction(old, new):
    return dict(reference=old, actual=new, saved=old-new,
                saved_pct=100*(old-new)/old if old else None)


def compare(new_path, old_path):
    new, actual, tours = load(new_path, True)
    old, prior, old_tours = load(old_path, False)
    assert new.keys() == old.keys() and all(new[i]["scan"] == old[i]["scan"] for i in new)
    n = len(new)
    paired = {}
    for key in ("start", "decisions", "virtual", "paths", "end", "acquisitions", "queries"):
        paired["same_" + key] = sum(new[i][key] == old[i][key] for i in new)
    for key, tol in (("meters", 1e-5), ("camera_aim_rotations", 0)):
        diffs = [new[i]["counts"][key] - old[i]["counts"][key] for i in new]
        paired[key] = dict(shorter=sum(d < -tol for d in diffs), longer=sum(d > tol for d in diffs),
                           equal=sum(abs(d) <= tol for d in diffs), min_delta=min(diffs), max_delta=max(diffs))
    rotations = actual["camera_aim_rotations"]
    assert rotations == actual["dp_minimum"]
    assert actual["queries"] == actual["pano_hits"] + actual["pano_forwards"]
    return dict(instructions=n, tours=len(tours), same_tours=tours == old_tours,
                same_order=list(new) == list(old), paired=paired, baseline=prior, candidate=actual,
                sha256=dict(candidate=digest(new_path), baseline=digest(old_path), audit=digest(Path(__file__))),
                lru=dict(capacity_per_tour=CAPACITY, hit_pct=100*actual["pano_hits"]/actual["queries"]),
                rotations=dict(
                    scope="Optimal per committed segment with its observed starting view",
                    greedy_ties="Fewest axis increments, then smallest view index",
                    baseline_mean=prior["camera_aim_rotations"]/n, candidate_mean=rotations/n,
                    vs_baseline=reduction(prior["camera_aim_rotations"], rotations),
                    vs_greedy_same_segment_start=reduction(actual["greedy_same_start"], rotations),
                    vs_greedy_continuous_from_reset=reduction(actual["greedy_continuous"], rotations)))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. This audit requires enabled assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.new, args.baseline)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
