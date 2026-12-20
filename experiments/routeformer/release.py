"""Verify the three-layer RouteFormer release or stage its frozen WSL files."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = REPO / "results/20261219-routeformer"
COUNTER = HERE.parent / "h14-counter"
H14 = HERE.parent / "h14-memory"
FORMAL = HERE / "formal"
DRIVERS = {"evaluate.py": FORMAL / "evaluate.py", "run.sh": FORMAL / "run.sh",
           "table2_evaluate.py": COUNTER / "runtime/ir2r.py"}
MODEL = {name: HERE / name for name in ("features.py", "policy.py", "route.py")}
MODEL.update({name: COUNTER / "core" / name for name in ("forks.py", "goal.py", "signals.py")})
MODEL["config.json"] = RESULTS / "policy.json"


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def check(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def verify():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    frozen = read("prevalidation.json")
    budget = read("budget.json")
    identity = json.loads((FORMAL / "identity.json").read_bytes())
    check(FORMAL / "identity.json", budget["frozen_identity_sha256"])
    check(RESULTS / "prevalidation.json", budget["development_sha256"])
    check(FORMAL / "experiment.py", frozen["controller_sha256"])
    check(RESULTS / "development.json", frozen["source_sha256"])
    dev = read("development.json")
    assert frozen["selection"] == dev and dev["fit"] == read("manifest.json")
    assert dev["selection"] == read("selection.json")
    check(RESULTS / "prepared.json", dev["feature_manifest"])
    for name, digest in dev["fit"]["provenance"]["code"].items():
        check(HERE / name, digest)
    checksums = read("checksums.json")
    for name in ("manifest.json", "history.json", "selection.json", "replay.json"):
        check(RESULTS / name, checksums[name])
    assert checksums["state.pt"] == dev["selection"]["state_sha256"]
    assert checksums["deploy.pt"] == dev["selection"]["weights_sha256"]
    assert dev["selection"]["epoch"] == identity["config"]["policy"]["route_epoch"] == 13
    digests = read("bundle-digests.json")
    assert dev["deployed_files"] == digests
    assert digests["deploy.pt"] == checksums["deploy.pt"]
    for name, source in MODEL.items():
        check(source, digests[name])
    for name, source in DRIVERS.items():
        check(source, frozen["drivers"][name])
    runtime = {"table2_evaluate.py": DRIVERS["table2_evaluate.py"],
               "execution_evaluate.py": DRIVERS["evaluate.py"],
               "expert.py": H14 / "expert.py", "planner.py": H14 / "planner.py",
               "utils/data.py": REPO / "utils/data.py"}
    runtime.update({p: REPO / "nav_src/envs/r2r" / p for p in ("iter_env.py", "data_utils.py")})
    runtime.update({"bundle/" + p: path for p, path in MODEL.items() if p.endswith(".py")})
    assert runtime.keys() == identity["code_files"].keys()
    for name, source in runtime.items():
        check(source, identity["code_files"][name])
    check(H14 / "config-h14-alone.json", identity["config"]["native_config_sha256"])
    assert identity["config"]["policy"] == read("policy.json")
    assert dev["split"] == "train_dev"
    assert sum(dev[p]["successes"] for p in ("discovery", "confirm")) == 934
    report = read("verified.json")
    outcome = read("outcome.json")
    registration = read("registration.json")
    paired = read("comparison.json")
    assert registration["access_id"] == outcome["access_id"] == report["access_id"]
    assert registration["event"] == "registered" and outcome["event"] == "completed"
    assert registration["request"]["parameter_fitting_split"] == "train_fit"
    for key in ("config_sha256", "code_sha256", "checkpoint_sha256"):
        assert identity[key] == registration["request"][key] == paired["identity"][key] == report[key]
    check(RESULTS / "verified.json", outcome["report_sha256"])
    check(RESULTS / "tour-metrics.json", report["tour_scores_sha256"])
    check(RESULTS / "timeline-audit.json", report["timeline_audit_sha256"])
    assert report["metrics"] == outcome["metrics"]
    assert (report["split"], report["batch"], report["seed"]) == ("val_unseen", 8, 0)
    n, hits = report["instructions"], report["successes"]
    assert (n, hits) == (2349, 1939)
    assert math.isclose(100 * hits / n, report["metrics"]["sr"])
    tours = read("tour-metrics.json")["tours"]
    assert len(tours) == 33 and sum(t["n"] for t in tours) == n
    assert math.isclose(sum(t["n"] * t["t_nDTW"] for t in tours) / n, report["metrics"]["t_ndtw"])
    for name, row in paired["records"].items():
        if name == "routeformer":
            check(RESULTS / "verified.json", row["report_sha256"])
            continue
        delta = row["routeformer_minus_reference"]
        assert delta == report["vs_" + name]
        assert hits - row["successes"] == delta["recovery"] - delta["regression"]
    print(f"Verified train_dev 934/963, val_unseen {hits}/{n}, "
          f"SR {report['metrics']['sr']:.2f}%, SPL {report['metrics']['spl']:.2f}%.")


def assemble(heads, destination):
    sources = dict(MODEL, **{name: heads / name for name in ("head.pt", "deploy.pt")})
    hashes = read("bundle-digests.json")
    if sources.keys() != hashes.keys():
        raise ValueError("Incomplete deployment manifest")
    for name, source in sources.items():
        check(source, hashes[name])
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "model").mkdir()
    for name, source in sources.items():
        check(copyfile(source, destination / "model" / name), hashes[name])
    for name, source in DRIVERS.items():
        check(copyfile(source, destination / name), read("prevalidation.json")["drivers"][name])
    print(f"Staged model and drivers at {destination}. No evaluation started.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("verify")
    pack = actions.add_parser("assemble")
    pack.add_argument("--heads", required=True, type=Path)
    pack.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify()
    if args.action == "assemble":
        assemble(args.heads, args.output)
