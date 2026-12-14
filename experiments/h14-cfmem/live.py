"""Assemble the cross-memory policy in a fresh 4060 WSL run directory.

    python3 live.py ../fit1/fit/exclusive.json
    bash go.sh drive.py discovery discovery 0 6 0
    bash go.sh drive.py confirm confirm 0 6 0

The driver is restricted to train_dev. It hashes every file under model/ before
the first episode and opens route labels only when scoring a finished rollout.
"""
import hashlib
import json
from pathlib import Path
import sys


RUNS = Path.home() / "runs"
BASE = RUNS / "h14-counter-20261213/check2"
WORLD = RUNS / "h14-future-20261213/query1/world.py"
SOURCE = Path(__file__).resolve().parent
EXPECTED = {
    "drive.py": "2c355ae83e8481abfc3fad1d31a6a1f93cb9c8f006bc3311f597b10f300f32ce",
    "model/policy.py": "8af82e1d7c22bb56d3d3d54d015c465f078448e6bfc45cad9025b22675715fd6",
    "model/goal.py": "5fefb345cf04f9ac2f6b2328a8abf6c15326dea0aa421a22ee7be1ef087d6168",
    "model/signals.py": "0b4b51e5422dd64d236ec3d4750e9cf39c3c92e1a34abf5e959468c7c13dbe61",
    "model/forks.py": "0dcbad8fab7cc60660e98ac3ee8f46713648ef464e0a39e0d785d9db24ea32ba",
    "model/config.json": "75dc5789785513fb59e4c398c4fef95a20ae6177bef7c8de6041ea72d2759c6a",
    "model/head.pt": "96fb45a02abfd9684304cf5572d37b1ac1508b07af86196738661aba5b0f3313",
}
WORLD_SHA = "481bc34331bad4ade200068fcb172c88849eba2086a6e8e0a1bad29b17cedb63"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected template for {old!r}")
    return text.replace(old, new)


def policy(text):
    text = replace_once(text, "from decision import load_branch, compare", "from cmdeploy import Engine")
    text = replace_once(text, '    branch = load_branch(config["fork"])',
                        '    engine = Engine(expert, config["crossmem"])')
    acquire = "                    pool.acquire(sim, reader, observe_here, iid, t, events)"
    text = replace_once(text, acquire, acquire + """
                    assert events[-1]["event"] == "physical_panorama" and events[-1]["at"] == v
                    engine.acquire(pool, events[-1], iid)""")
    return replace_once(text, '''                            record = compare(branch, config["fork"], fork, g, pool, model, reader,
                                             active, signals, origins, iid, tokens, motion.position)''',
                        '''                            record = engine.decide(pool, iid, tokens, events, fork, logits, g, reader, active, signals, origins, motion.position)
                            assert record["b"] == fork[1] and winner == fork[0]
                            record.setdefault("t", t)
                            record.setdefault("a", fork[0])''')


def signals(text):
    # These two references survive only until the next H14 forward or episode end.
    # Neither goes in the serializable signal history used by the frozen goal head.
    text = replace_once(text, "        out=original(*args)", """        out=original(*args)
        expert.current_nav_args=args
        expert.current_nav_output=out""")
    return replace_once(text, "        del model.forward_navigation_per_step",
                        """        del model.forward_navigation_per_step
        expert.current_nav_args=None
        expert.current_nav_output=None""")


def driver(text):
    # physical_cpu imports ordered_cpu, which imports its own memory.TourMemory.
    # Isolate that preloaded module before importing cmdeploy and memory.Experience.
    return replace_once(text, "from policy import Sweep, make_policy", """_tour_memory = sys.modules.pop("memory", None)
sys.path.insert(0, str(HERE / "model"))
import memory as _experience
assert Path(_experience.__file__).resolve() == HERE / "model/memory.py"
from policy import Sweep, make_policy""")


def assemble(path):
    base = {k: (BASE / k).read_bytes() for k in EXPECTED}
    for name, value in base.items():
        if digest(value) != EXPECTED[name]:
            raise ValueError(f"Upstream SHA mismatch for {name}")
    files = {k: base["model/" + k] for k in ("goal.py", "forks.py", "head.pt")}
    files["world.py"] = WORLD.read_bytes()
    if digest(files["world.py"]) != WORLD_SHA:
        raise ValueError("Unexpected Memoir implementation")
    files.update({k: (SOURCE / k).read_bytes() for k in ("cmdeploy.py", "cross.py", "memory.py", "value.py", "paired.py", "evidence.py")})
    lock=json.loads(path.with_name("frozen.json").read_bytes())
    files["teacher.pt"]=(RUNS/"h14-landmark-20261213/fit2/fit/deploy.pt").read_bytes()
    files["policy.json"] = path.read_bytes()
    assert digest(files["policy.json"])==lock["files"][path.name]
    files["deploy.pt"] = path.with_name("deploy.pt").read_bytes()
    files["policy.py"] = policy(base["model/policy.py"].decode()).encode()
    files["signals.py"] = signals(base["model/signals.py"].decode()).encode()
    drive = driver(base["drive.py"].decode()).encode()
    cfg = json.loads(base["model/config.json"])
    for key in ("fork", "fork_choice_sha256"):
        del cfg[key]
    cfg.update(method="Paired H14 V2 previews with stepwise Memoir landmark evidence",
               fit="Frozen V2 and Memoir, paired value trained on train_fit",
               crossmem=json.loads(files["policy.json"]),
               crossmem_policy_sha256=digest(files["policy.json"]),
               crossmem_deploy_sha256=digest(files["deploy.pt"]),
               assembly=digest(Path(__file__).read_bytes()), identity=EXPECTED)
    files["config.json"] = json.dumps(cfg, indent=2, allow_nan=False).encode()
    for name, data in [("drive.py", drive), *files.items()]:
        if name.endswith(".py"):
            compile(data, name, "exec")
    if Path("drive.py").exists():
        raise FileExistsError("Use a new run directory")
    model = Path("model")
    model.mkdir()
    for name, data in files.items():
        (model / name).write_bytes(data)
    with Path("drive.py").open("xb") as f:
        f.write(drive)
    print("Assembled", cfg["crossmem_policy_sha256"], cfg["crossmem_deploy_sha256"])


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
