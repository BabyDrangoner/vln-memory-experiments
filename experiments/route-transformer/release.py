"""Verify the archived policy sources and assemble an isolated Linux run directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCALE = HERE.parent / "h14-memory"
RESULT = REPO / "results/20261221-routeformer-sap5"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def source(name):
    prefix, suffix = name.split("/", 1) if "/" in name else ("", name)
    if prefix == "scale":
        return SCALE / suffix
    if prefix == "Memoir":
        return REPO / suffix
    return HERE / name


def verify(reports=RESULT):
    manifest = read(HERE / "release.json")
    files = manifest["source_sha256"]
    for name, expected in files.items():
        check(source(name), expected)
    selection = read(HERE / "selection.json")
    parent = read(HERE / "parent-manifest.json")
    selected = read(HERE / "selected-manifest.json")
    cfg = read(SCALE / "config-h14-alone.json")
    assert cfg["external_assets"] == selected["collection"]["h14"]["external_assets"]
    assert cfg["external_assets"] == parent["teacher"]["h14"]["external_assets"]
    assert selected["base"] == selected["collection"]["stage3"] == manifest["stage3_parent"]
    assert selection["checkpoint"] == manifest["checkpoint"]
    assert (selection["selected"], selection["epoch"], selected["mode"]) == ("step-cover", 4, "step")
    assert parent["seed"] == selected["seed"] == manifest["train_seed"] == 417
    assert selected["trainable"] == 1864129
    assert read(HERE / "src/revision.json") == parent["revision"]
    for name, digest in selected["collection"]["files"].items():
        assert files[name] == digest, name
    for name, digest in selected["source"].items():
        folder = "lab/" if name in ("fit.py", "capture.py") else "src/"
        assert files[folder + name] == digest, name
    print(f"Verified {len(files)} source and manifest files")
    if reports is not None:
        identity = read(reports / "plan.json")["identity"]
        result = read(reports / "verified.json")
        training = read(reports / "training.json")
        dev = read(reports / "development.json")
        assert dev["selection"] == selection
        assert training["source"] == selected["collection"]
        assert training["runs"]["step"]["done"]["checkpoint"] == manifest["checkpoint"]
        for group in (identity["code_files"], dev["plan"]["sources"]):
            for name, digest in group.items():
                assert files[name] == digest, name
        assert result["verification"]["verify_scores.py"] == files["src/formal/verify_scores.py"]
        for key in ("code_sha256", "config_sha256", "checkpoint_sha256"):
            assert manifest[key] == identity[key] == result[key], key
        assert selection["decoder"] == identity["config"]["decoder"] == result["decoder"]
        assert manifest["checkpoint"] == identity["config"]["weights"]["route"]
        assert files["selected-manifest.json"] == identity["config"]["training_manifest_sha256"]
        assert result["route_calls"] == result["physical_counts"]["queries"] > 0
        assert not any(result["old_head_calls"].values())
        print(f"Verified B8 report for {result['successes']}/{result['n']} episodes")
    return manifest


def link(source_path, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source_path.resolve(strict=True), target_is_directory=source_path.is_dir())


def assemble(args):
    manifest = verify()
    native = read(SCALE / "config-h14-alone.json")
    paths = native["paths"]
    inputs = {paths["checkpoint"]: args.weights, paths["features"]: args.features}
    for name, digest in native["external_assets"].items():
        if name.startswith(paths["models"] + "/"):
            path = args.models / Path(name).relative_to(paths["models"])
        elif name in inputs:
            path = inputs[name]
        else:
            path = SCALE / name
        check(path, digest)
    if args.selected:
        check(args.selected, manifest["checkpoint"])
    else:
        for key, digest in read(HERE / "src/roster.json")["data_sha256"].items():
            check(args.datasets / "R2R" / key, digest)
    if args.parent:
        check(args.parent, manifest["stage3_parent"])
    git_sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    run = args.output
    run.mkdir(exist_ok=False, parents=True)
    for name in manifest["source_sha256"]:
        if name.startswith(("lab/", "src/", "scale/")):
            target = run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source(name), target)
    for name in ("nav_src", "utils"):
        link(REPO / name, run / "Memoir" / name)
    for name, path in inputs.items():
        link(path, run / "scale" / name)
    link(args.models, run / "scale" / paths["models"])
    link(args.datasets, run / "datasets")
    for name in ("base.sha", "remote.sha"):
        (run / name).write_text(git_sha + "\n")
    if args.parent:
        link(args.parent, run / "train1/stage3.pt")
        shutil.copyfile(HERE / "parent-manifest.json", run / "train1/manifest.json")
    if args.selected:
        link(args.selected, run / "selected/stage3.pt")
        shutil.copyfile(HERE / "selected-manifest.json", run / "selected/manifest.json")
        shutil.copyfile(HERE / "selection.json", run / "selection.json")
    table2 = HERE / "table2/evaluate_b4.py"
    if table2.is_file():
        shutil.copyfile(table2, run / "src/formal/evaluate_b4.py")
    print(f"Prepared {run}. Keep the source checkout and external assets available.")


def bind_parent(args):
    """Bind a *new* distillation run to its own checkpoint before collecting any traces."""
    run = args.run.resolve()
    folder = run / "train1"
    summary = read(folder / "stage3.json")
    epoch = summary["selected"]["epoch"]
    assert summary["stage"] == 3 and summary["checkpoint"] == args.sha256
    assert (folder / "DONE").read_text().strip() == "complete"
    assert 1 <= epoch <= read(folder / "manifest.json")["epochs"][2]
    check(folder / "stage3.pt", args.sha256)
    for name, digest in read(folder / "manifest.json")["source"].items():
        check(run / "src" / name, digest)
    if any((run / name).exists() for name in ("cache/onpolicy", "selected", "selection.json", "fit1")):
        raise ValueError("Binding requires a fresh distillation run before on-policy collection")
    manifest = verify()
    capture = run / "lab/capture.py"
    check(capture, manifest["source_sha256"]["lab/capture.py"])
    # Retain strict loading and record the new source identity only in the new run.
    src = capture.read_text()
    assert src.count(manifest["stage3_parent"]) == src.count("==(3,8)") == 1
    src = src.replace(manifest["stage3_parent"], args.sha256).replace("==(3,8)", f"==(3,{epoch})")
    with (run / "parent-binding.json").open("x") as out:
        json.dump(dict(stage3=args.sha256, epoch=epoch, capture=hashlib.sha256(src.encode()).hexdigest()), out, indent=2)
    capture.write_text(src)
    print(f"Bound new training run to Stage 3 epoch {epoch} with SHA-256 {args.sha256}")


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("verify")
    setup = cmd.add_parser("assemble")
    for flag in ("datasets", "models", "weights", "features", "output"):
        setup.add_argument("--" + flag, type=Path, required=True)
    policy = setup.add_mutually_exclusive_group()
    policy.add_argument("--selected", type=Path, help="Archived fine-tuned stage3.pt for evaluation")
    policy.add_argument("--parent", type=Path, help="Archived distilled stage3.pt for fine-tuning")
    binding = cmd.add_parser("bind-parent")
    binding.add_argument("--run", type=Path, required=True)
    binding.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.command == "assemble":
        assemble(args)
    elif args.command == "bind-parent":
        bind_parent(args)
    else:
        verify()


if __name__ == "__main__":
    main()
