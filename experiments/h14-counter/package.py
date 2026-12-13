"""Freeze one deployable H14/goal/branch model for the two train_dev panels."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def package(core, out, dest):
    config = json.loads((core / "config.json").read_text())
    choice = json.loads((out / "choice.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert choice["manifest_sha"] == sha(out / "manifest.json")
    trained = out.parent / "paired.py"
    assert manifest["code"]["paired.py"] == sha(trained)
    assert manifest["git"] == json.loads((core.parent / "revision.json").read_text())
    fork = choice["fork"]
    assert fork["kind"] in {"paired", "root", "independent", "factored", "flat", "unlinked"}
    weights = out / fork["kind"] / "branch.pt"
    assert sha(core / "head.pt") == config["head_sha256"]
    assert sha(weights) == fork["sha256"]
    dest.mkdir(parents=True, exist_ok=False)
    bundle = dest / "model"
    bundle.mkdir()
    for name in ("head.pt", "goal.py", "signals.py", "forks.py"):
        shutil.copyfile(core / name, bundle / name)
    for name in ("decision.py", "policy.py"):
        shutil.copyfile(HERE / "deploy" / name, bundle / name)
    shutil.copyfile(trained, bundle / "memoir_forknet.py")
    shutil.copyfile(weights, bundle / "branch.pt")
    for name in ("drive.py", "go.sh"):
        shutil.copy2(HERE / name, dest / name)
    shutil.copyfile(core.parent / "revision.json", dest / "revision.json")
    config['routing']='forward_complete'
    config.update(method="H14 with paired branch comparison and graph goal distribution",
                  fork=fork, fork_choice_sha256=sha(out / "choice.json"),
                  selection="train_dev discovery", max_forks=2, trigger_gap=4.)
    with (bundle / "config.json").open("x") as stream:
        json.dump(config, stream, indent=2, allow_nan=False)
    print(json.dumps({p.name: sha(p) for p in sorted(bundle.iterdir())}, indent=2))


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
