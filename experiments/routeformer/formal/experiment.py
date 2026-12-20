"""Freeze, register, run and settle the single RouteFormer B8 development evaluation.

Stage hashes the candidate and runtime. Append the JSON from 'revision' to the
pilot budget revisions and change the pilot variant limit from 31 to 32 before
'register'. Only 'register' consumes an access. 'collect' verifies locally.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from h14_cfmem_20261214.experiment import (
    ACTIVATE, BASE, HOST, FIELDS, FUTURE, PARENT, remote, sync, physical_tours,
    freeze, ledger_and_config, read, file_sha256, object_sha256,
)

UID = "ROUTEFORMER-20261219-B8-S0"
DEST = ROOT / "outputs/routeformer-20261219/formal" / UID
REMOTE = f"/home/xxl/runs/routeformer-20261219/formal/{UID}"
ACC, MODEL, RESULT = DEST / "access", DEST / "model", DEST / "result"
RCMA = ROOT / "outputs/h14-cfmem-20261214/formal/H14CFMEM-20261214-NOKEY-B8-S0/result"
V2 = ROOT / "outputs/h14-goal-20261213/formal/H14GOAL-20261213-PAIR-B8-S0/result"
REFERENCES = dict(memory=BASE, goal=V2, counter=PARENT, future=FUTURE, rcma=RCMA)
RAW = ("identity.json", "complete.json", "episodes.jsonl", "metrics.json",
       "predictions.json", "physical-timeline.jsonl.gz")
PROTOCOL = ROOT / "configs/research_study.json"


def references(ledger):
    ids = {}
    for name, folder in REFERENCES.items():
        report = folder / "verified.json"
        ref = read(report)
        item = ledger.lookup(ref["access_id"])
        assert item["outcome"]["event"] == "completed"
        assert item["outcome"]["report_sha256"] == file_sha256(report)
        assert item["registration"]["request"]["seed"] == 0
        assert read(folder / "identity.json")["config"]["batch"] == 8
        assert ref.get("raw", ref.get("sha256"))["episodes.jsonl"] == file_sha256(folder / "episodes.jsonl")
        ids[name] = ref["access_id"]
    return ids


def usage(ledger):
    try:
        return ledger.lookup(UID)
    except KeyError:
        used = ledger.status()["usage"]["pilot"]
        assert (used["accesses"], len(used["variants"])) == (46, 31), "Reconcile changed access ledger"
        return None


def drivers():
    # Use the existing B8 runner unchanged except for its reported method name.
    driver = (SCRIPTS / "h14_counter_20261213/evaluate.py").read_bytes()
    assert driver.count(b'arm="h14_counter"') == 2
    return {"evaluate.py": driver.replace(b'arm="h14_counter"', b'arm="routeformer"'),
            "table2_evaluate.py": (SCRIPTS / "h14_memory_table2/evaluate.py").read_bytes(),
            "run.sh": (HERE / "run.sh").read_bytes()}


def files(folder):
    result = {}
    for p in sorted(folder.rglob("*")):
        if "__pycache__" not in p.parts and p.suffix != ".pyc":
            assert not p.is_symlink()
            if p.is_file():
                result[p.relative_to(folder).as_posix()] = file_sha256(p)
    return result


def save_bytes(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes() == data, path


def validate_selection(bundle, summary):
    inputs = files(bundle)
    assert summary["split"] == "train_dev" and inputs == summary["deployed_files"]
    assert "policy.py" in inputs and "teacher.pt" not in inputs
    cfg = read(bundle / "config.json")
    assert cfg["routing"] == "routeformer" and cfg["route_sha256"] == inputs["deploy.pt"]
    selected = summary["selection"]
    assert cfg["route_sha256"] == selected["weights_sha256"]
    assert cfg["route_fit"] == selected["manifest_sha256"] and cfg["route_epoch"] == selected["epoch"]
    training = summary["fit"]["provenance"]
    assert training["train"] == ["clean", "hard", "mid", "natural", "more"]
    assert set(training["assets"]) == {*training["train"], "discovery"}
    assert all(inputs[f] == training["code"][f] for f in ("route.py", "features.py"))
    prior = read(PARENT / "identity.json")["config"]["policy"]
    assert cfg["head_sha256"] == inputs["head.pt"] == prior["head_sha256"]
    assert cfg["decoder"] == prior["decoder"]
    for phase, n in (("discovery", 411), ("confirm", 552)):
        part = summary[phase]
        assert part["n"] == n and 0 <= part["successes"] <= n
        assert math.isclose(part["sr"], 100 * part["successes"] / n, abs_tol=1e-5)
        assert all(math.isfinite(part[k]) for k in ("sr", "spl", "ne", "meters"))
        for key in ("timeline_sha256", "identity_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", part[key])
    return inputs


def audit_development(folder, selection, bundle):
    prepared = DEST.parents[1] / "prepared.json"
    assert file_sha256(prepared) == selection["feature_manifest"]
    data = read(prepared)
    assert data["assets"] == read(BASE / "identity.json")["h14"]
    for group, digest in selection["fit"]["provenance"]["assets"].items():
        assert data["groups"][group]["sha256"] == digest
    scans, checks = set(), {}
    for phase in ("discovery", "confirm"):
        part = selection[phase]
        path = folder / phase
        assert part == read(path / "summary.json")
        assert file_sha256(path / "identity.json") == part["identity_sha256"]
        assert file_sha256(path / "timeline.jsonl.gz") == part["timeline_sha256"]
        ident = read(path / "identity.json")
        assert ident["split"] == "train_dev" and ident["panel"] == phase
        assert ident["config"] == dict(read(bundle / "config.json"), train_feature_drop=0., seed=0)
        assert not scans.intersection(ident["tours"])
        scans.update(ident["tours"])
        assert selection["deployed_files"] == {Path(p).name:h for p,h in ident["sha"].items()
                                                if Path(p).parent.name == "model"}
        forks, order = audit_forks(path / "timeline.jsonl.gz")
        assert all(part["counts"].get(k,0) == forks[k] for k in ("fork_calls","fork_switches"))
        checks[phase] = dict(forks=forks, order_sha256=order)
    return checks


def remote_identity():
    command = (f"cd {REMOTE} && command -v tmux flock >/dev/null && "
               'test "$(df -B1 --output=avail /mnt/e | tail -1)" -gt 1200000000 && '
               f"source {ACTIVATE} && "
               "export MEMOIR_DATASETS=/home/xxl/projects/Memoir/datasets && "
               f"python -B -P evaluate.py --bundle model --output result/{UID} --identity-only")
    ident = json.loads(remote(command).splitlines()[-1])
    assert remote(f"sha256sum {REMOTE}/run.sh").split()[0] == file_sha256(DEST / "run.sh")
    return ident


def validate_identity(ident, inputs):
    cfg = ident["config"]
    assert cfg["batch"] == 8 and cfg["seed"] == 0 and not cfg["instruction_reset"] and cfg["robots"] == 1
    assert cfg["arm"] == "routeformer" and cfg["policy"] == read(MODEL / "config.json")
    assert ident["config_sha256"] == object_sha256(cfg)
    assert ident["code_sha256"] == object_sha256(ident["code_files"])
    assert ident["checkpoint_sha256"] == object_sha256(cfg["weights"])
    prior = read(BASE / "identity.json")
    assert cfg["native_config_sha256"] == prior["config"]["native_config_sha256"]
    sources = {k:v for k,v in inputs.items() if k.endswith(".py")}
    assets = {k:v for k,v in inputs.items() if not k.endswith(".py")}
    assert cfg["weights"] == dict(h14=prior["config"]["weights"]["h14"], bundle_assets=assets)
    assert cfg["candidate_sources"] == sources
    code = {k:v for k,v in prior["code_files"].items() if k != "evaluate.py"}
    code.update({"bundle/"+k:v for k,v in sources.items()})
    code["execution_evaluate.py"] = file_sha256(DEST / "evaluate.py")
    code["table2_evaluate.py"] = file_sha256(DEST / "table2_evaluate.py")
    assert ident["code_files"] == code


def stage(bundle, development):
    ledger, study = ledger_and_config()
    protocol = study["evaluation_protocol"]
    assert protocol["pilot_max_variants"] == 31 and protocol["pilot_seed"] == 0
    assert protocol["pilot_checkpoint_evaluations_per_variant"] == 3
    assert not usage(ledger) and not (ACC / "registration.json").exists()
    selection = read(development)
    inputs = validate_selection(bundle, selection)
    evidence = audit_development(development.parent, selection, bundle)
    for name in inputs:
        save_bytes(MODEL / name, (bundle / name).read_bytes())
    assert inputs == files(MODEL)
    for name, data in drivers().items():
        save_bytes(DEST / name, data)
    save_bytes(ACC / "study-before.json", PROTOCOL.read_bytes())
    plan = dict(split="train_dev", selection=selection, evidence=evidence, source_sha256=file_sha256(development),
                ledger_sha256=file_sha256(ledger.path), local_date=date.today().isoformat(),
                git=read(HERE.parent / "revision.json"), controller_sha256=file_sha256(Path(__file__)),
                drivers={k:file_sha256(DEST / k) for k in drivers()},
                evaluation=dict(seed=0, batch=8, n=2349, primary="SR", secondary="SPL",
                                comparisons=references(ledger), protocol=file_sha256(PROTOCOL)))
    freeze(ACC / "development.json", plan)
    freeze(ACC / "bundle-digests.json", inputs)
    remote(f"mkdir -p {REMOTE}/access {REMOTE}/model && cd {REMOTE} && "
           "test ! -e access/registration.json && test ! -e result && test ! -e control")
    sync("--exclude=__pycache__", "--exclude=*.pyc", MODEL, *(DEST / k for k in drivers()), f"{HOST}:{REMOTE}/")
    ident = remote_identity()
    validate_identity(ident, inputs)
    freeze(ACC / "identity.json", ident)
    return ident


def frozen(ledger, check_remote):
    ident = read(ACC / "identity.json")
    dev = read(ACC / "development.json")
    assert dev["evaluation"]["comparisons"] == references(ledger)
    assert dev["evaluation"]["protocol"] == file_sha256(ACC / "study-before.json")
    inputs = validate_selection(MODEL, dev["selection"])
    assert read(ACC / "bundle-digests.json") == inputs
    assert dev["drivers"] == {k:file_sha256(DEST / k) for k in drivers()}
    validate_identity(ident, inputs)
    if check_remote:
        assert ident == remote_identity()
    return ident


def revision(ident):
    dev = read(ACC / "development.json")
    stats = dev["selection"]
    evidence = "; ".join(f"{k}: {stats[k]['successes']}/{stats[k]['n']}, SPL {stats[k]['spl']:.6f}"
                         for k in ("discovery", "confirm"))
    return dict(id="routeformer-20261219", local_date=dev["local_date"],
                authorization_basis="User requested training and testing the integrated RouteFormer design on RTX 4060.",
                evidence=f"Fit only on train_fit. Frozen epoch {stats['selection']['epoch']} selected on train_dev. "
                         f"Closed-loop {evidence}. Fixed before opening val_unseen.",
                variant_id="routeformer-" + ident["config_sha256"][:16], access_id=UID,
                previous_max_variants=31, revised_max_variants=32,
                previous_derived_max_accesses=93, revised_derived_max_accesses=96,
                usage_before_revision=dict(pilot_accesses=46, pilot_variants=31),
                ledger_before_revision_sha256=dev["ledger_sha256"],
                study_before_revision_file_sha256=dev["evaluation"]["protocol"],
                method_file_sha256=file_sha256(MODEL / "config.json"),
                frozen_identity_sha256=file_sha256(ACC / "identity.json"),
                development_sha256=file_sha256(ACC / "development.json"),
                new_authorized_attempts=1,
                scope="One full seed-zero B8 val_unseen pilot for the frozen RouteFormer. No thresholds, "
                      "retries, second variant or additional seed. Preserve all previous charges.",
                **{k:ident[k] for k in FIELDS})


def authorized_study(ident):
    study = read(ACC / "study-before.json")
    protocol = study["evaluation_protocol"]
    assert protocol["pilot_max_variants"] == 31
    change = revision(ident)
    assert all(r["id"] != change["id"] and r.get("access_id") != UID for r in protocol["pilot_budget_revisions"])
    protocol["pilot_max_variants"] = 32
    protocol["pilot_budget_revisions"].append(change)
    return study


def register():
    ledger, study = ledger_and_config()
    prior = usage(ledger)
    assert prior is None or not prior["outcome"]
    ident = frozen(ledger, True)
    change = revision(ident)
    assert study == authorized_study(ident), "Append the exact revision and set pilot_max_variants to 32"
    if not prior:
        assert file_sha256(ledger.path) == change["ledger_before_revision_sha256"]
    freeze(ACC / "budget.json", change)
    save_bytes(ACC / "study-authorized.json", PROTOCOL.read_bytes())
    receipt = ledger.register(access_id=UID, category="pilot", variant_id=change["variant_id"], seed=0,
                              split="val_unseen", expected_episodes=2349,
                              parameter_fitting_split="train_fit",
                              purpose="Ordered B8 RouteFormer validation, paired SR/SPL changes against frozen H14 references.",
                              **{k:ident[k] for k in FIELDS})
    assert receipt["budget"]["study_config_sha256"] == object_sha256(study)
    freeze(ACC / "registration.json", receipt)
    sync(ACC / "registration.json", f"{HOST}:{REMOTE}/access/")
    assert remote(f"sha256sum {REMOTE}/access/registration.json").split()[0] == file_sha256(ACC / "registration.json")
    print(UID, receipt["registered_utc"])


def registered(check_remote=False):
    ledger, _ = ledger_and_config()
    item = ledger.lookup(UID)
    receipt = item["registration"]
    assert receipt == read(ACC / "registration.json")
    assert not check_remote or not item["outcome"]
    ident = frozen(ledger, check_remote)
    change = revision(ident)
    assert read(ACC / "budget.json") == change
    study = authorized_study(ident)
    assert study == read(ACC / "study-authorized.json")
    assert receipt["budget"]["study_config_sha256"] == object_sha256(study)
    req = receipt["request"]
    assert req["category"] == "pilot" and req["variant_id"] == change["variant_id"]
    assert req["seed"] == 0 and req["split"] == "val_unseen" and not req["subset"]
    assert req["expected_episodes"] == 2349 and req["parameter_fitting_split"] == "train_fit"
    assert all(ident[k] == req[k] for k in FIELDS)
    return ledger, ident


def launch():
    registered(True)
    assert remote(f"sha256sum {REMOTE}/access/registration.json").split()[0] == file_sha256(ACC / "registration.json")
    remote(f"cd {REMOTE} && test ! -e control/evaluate.log && test ! -e result && "
           f"tmux new-session -d -s {UID} 'bash {REMOTE}/run.sh'")
    print(UID, "launched")


def collect():
    registered()
    assert remote(f"cat {REMOTE}/control/done.exit") == "0"
    source = f"{REMOTE}/result/{UID}"
    checks = remote(f"cd {source} && sha256sum " + " ".join(RAW))
    observed = {name:digest for digest,name in (line.split() for line in checks.splitlines())}
    freeze(DEST / "raw-sha256.json", observed)
    RESULT.mkdir(exist_ok=True)
    sync("--ignore-existing", f"{HOST}:{source}/", str(RESULT)+"/")
    sync("--ignore-existing", f"{HOST}:{REMOTE}/control/evaluate.log", DEST)
    return verify()


def check_context(fork, bank, iid):
    """Recover each directed neighborhood from photos available at the decision."""
    a, b = fork["a"], fork["b"]
    groups = []
    for anchor, other in ((a,b), (b,a)):
        depth = {anchor:0}
        assert bank[anchor]["iid"] != iid
        frontier = {anchor}
        for hop in (1, 2, 3):
            frontier = {v for u in frontier for v, _, _ in bank[u]["visible"]
                        if v in bank and v not in depth and v not in (other, fork["origin"])
                        and bank[v]["iid"] != iid}
            depth.update(dict.fromkeys(frontier, hop))
        groups.append(depth)
    nodes = sorted(set(groups[0]) | set(groups[1]), key=lambda v:bank[v]["stamp"])
    assert fork["nodes"] == nodes and all(bank[v]["stamp"] <= fork["clock"] for v in nodes)
    assert fork["hop"] == [[g.get(v, 9) for v in nodes] for g in groups]
    for radius, value in enumerate(fork["relation"][2:], start=1):
        left, right = [{v for v,d in g.items() if d <= radius} for g in groups]
        assert math.isclose(value, len(left & right)/len(left | right), abs_tol=1.e-6)


def audit_forks(path):
    from h14_counter_20261213.proof import chart_path, check_evidence
    banks, total, order = defaultdict(dict), Counter(), []
    with gzip.open(path, "rt") as stream:
        for row in map(json.loads, stream):
            iid, events = row["iid"], row["events"]
            order.append(iid)
            bank = banks[events[0]["robot_tour"]]
            calls = {f["t"]:f for f in row["fork_log"]}
            assert len(calls) == len(row["fork_log"]) == row["counts"].get("fork_calls", 0) <= 2
            assert not any(v for k,v in row["counts"].items() if "preview" in k)
            origins, switched, used = [], False, 0
            for event in events:
                kind = event["event"]
                assert "preview" not in kind
                if kind == "physical_panorama":
                    assert event["at"] not in bank and event["stamp"] == len(bank)+1
                    bank[event["at"]] = dict(event, iid=iid)
                if kind == "memory_forward":
                    q = event
                    origins.append(q["virtual_vp"])
                if kind != "thought_action":
                    continue
                t = event["decision"]
                assert t == q["decision"] == len(origins)-1
                evidence = row["evidence"][t]
                check_evidence(bank, origins, evidence)
                signed = json.dumps(evidence["fused"], allow_nan=False).encode()
                assert hashlib.sha256(signed).hexdigest() == event["logits_sha256"]
                scores = dict(evidence["fused"])
                selected = max(scores, key=scores.get)
                assert event["terminal"] == (selected is None or t == 14)
                if event["terminal"]:
                    assert bank[event["virtual_target"]]["stamp"] == event["photo_stamp"]
                    continue
                top = sorted((v for v in scores if v is not None), key=scores.get, reverse=True)[:2]
                triggered = False
                if (not switched and used < 2 and len(top) == 2 and scores[top[0]]-scores[top[1]] < 4
                        and all(v in bank and bank[v]["iid"] != iid for v in top)):
                    one, two = [chart_path(bank, origins, v) for v in top]
                    triggered = one[0] != two[0]
                assert triggered == (t in calls)
                if triggered:
                    f = calls.pop(t)
                    used += 1
                    assert f["origin"] == origins[-1] and f["clock"] == len(bank)
                    assert f["physical"] == q["physical_vp"]
                    a, b = f["a"], f["b"]
                    assert [a,b] == top and (one,two) == (f["first_path"],f["second_path"])
                    assert f["gap"] == scores[a]-scores[b]
                    check_context(f, bank, iid)
                    ua, ub = f["utility"]
                    for p, spl, u in zip(f["p"], f["spl"], f["utility"], strict=True):
                        assert 0 <= spl <= p+1.e-6 and 0 <= p <= 1
                        assert math.isclose(u, p + .15 * spl, abs_tol=1.e-6)
                    assert f["score"] == ub-ua and f["switch"] is (ub > ua)
                    switched = f["switch"]
                    if switched:
                        selected = b
                    total["fork_calls"] += 1
                    total["route_memory_reads"] += len(f["nodes"])
                assert selected == event["virtual_target"]
            assert not calls and int(switched) == row["counts"].get("fork_switches", 0)
            total["fork_switches"] += int(switched)
            total["instructions_with_forks"] += bool(row["fork_log"])
    return dict(total), object_sha256(order)


def compare(folder, rows, metrics, successes, tours):
    ref = read(folder / "verified.json")
    assert read(folder / "identity.json")["tours"] == tours
    baseline = {r["instr_id"]:bool(r["success"]) for r in map(json.loads, (folder / "episodes.jsonl").read_text().splitlines())}
    assert baseline.keys() == rows.keys()
    paired = Counter((baseline[i], rows[i]) for i in rows)
    gain, loss = paired[False, True], paired[True, False]
    assert successes-ref["successes"] == gain-loss
    return dict(access_id=ref["access_id"], recovery=gain, regression=loss,
                sr_pp=metrics["sr"]-ref["metrics"]["sr"], spl_pp=metrics["spl"]-ref["metrics"]["spl"])


def verify():
    from h14_memory_table2 import audit as old
    from h14_plus4_formal.physical import audit as check_trace
    ledger, pre = registered()
    raw = read(DEST / "raw-sha256.json")
    assert raw == {k:file_sha256(RESULT / k) for k in RAW}
    ident, done = read(RESULT / "identity.json"), read(RESULT / "complete.json")
    assert all(ident[k] == v for k,v in pre.items())
    assert ident["registration_sha256"] == file_sha256(ACC / "registration.json")
    assert done["seed"] == ident["seed"] == 0 and done["batch_size"] == 8 and done["replicas"] == 1
    assert done["arm"] == "routeformer" and done["split"] == ident["split"] == "val_unseen"
    assert done["composite_checkpoint_sha256"] == ident["checkpoint_sha256"] and "4060" in ident["gpu"]
    assert ident["h14"] == read(BASE / "identity.json")["h14"]
    predictions, successes = old.geometry(RESULT, ident, done)
    trace = check_trace(RESULT, predictions, ident, done, old.audit_module, file_sha256)
    assert not trace["additional_memory_forwards"] and not done["head_counts"]
    freeze(RESULT / "timeline-audit.json", json.loads(json.dumps(trace, allow_nan=False)))
    forks, order = audit_forks(RESULT / "physical-timeline.jsonl.gz")
    tours = physical_tours(old, RESULT, predictions, ident)
    freeze(RESULT / "tour-metrics.json", tours)
    metrics = dict(read(RESULT / "metrics.json"), t_ndtw=tours["t_nDTW"])
    rows = {r["instr_id"]:bool(r["success"]) for r in map(json.loads, (RESULT / "episodes.jsonl").read_text().splitlines())}
    assert len(rows) == 2349 and sum(rows.values()) == successes
    comparisons = {"vs_"+k:compare(path, rows, metrics, successes, ident["tours"]) for k,path in REFERENCES.items()}
    resources = {k:done[k] for k in ("batch_size", "replicas", "elapsed_seconds", "peak_reserved_mib")}
    report = dict(access_id=UID, split=ident["split"], seed=0, batch=8, instructions=len(rows), successes=successes,
                  metrics=metrics, resources=resources, raw=raw, physical_counts=done["counts"], forks=forks,
                  cross_instruction_queries=trace["cross_instruction_queries"], execution_order_sha256=order,
                  timeline_audit_sha256=file_sha256(RESULT / "timeline-audit.json"),
                  tour_scores_sha256=file_sha256(RESULT / "tour-metrics.json"),
                  **{k:ident[k] for k in FIELDS}, **comparisons)
    freeze(RESULT / "verified.json", report)
    delta = comparisons["vs_rcma"]
    outcome = ledger.finish(UID, status="completed", metrics=metrics, resources=resources,
                            decision=f"Single-seed B8 development evaluation vs RCMA: SR {delta['sr_pp']:+.4f} pp, SPL {delta['spl_pp']:+.4f} pp.",
                            report_path=RESULT / "verified.json")
    freeze(ACC / "outcome.json", outcome)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["stage", "revision", "register", "launch", "status", "collect", "verify"])
    p.add_argument("--bundle", type=Path)
    p.add_argument("--development", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Requires enabled assertions")
    if args.action == "stage":
        if not args.bundle or not args.development:
            p.error("stage requires --bundle and --development")
        print(stage(args.bundle, args.development)["config_sha256"])
    elif args.action == "revision":
        ledger, _ = ledger_and_config()
        assert not usage(ledger)
        ident = frozen(ledger, False)
        assert file_sha256(ledger.path) == revision(ident)["ledger_before_revision_sha256"]
        print(json.dumps(revision(ident), indent=2))
    elif args.action == "register":
        register()
    elif args.action == "launch":
        launch()
    elif args.action == "status":
        print(remote(f"cd {REMOTE} && if test -f control/evaluate.log; then tail -3 control/evaluate.log; fi; "
                     "if test -f control/done.exit; then echo exit=$(cat control/done.exit); fi"))
    elif args.action == "collect":
        print(json.dumps(collect(), indent=2))
    else:
        print(json.dumps(verify(), indent=2))
