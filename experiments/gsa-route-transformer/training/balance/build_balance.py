"""Materialize an isolated trial using the audited arrival and preserve trainers."""

from pathlib import Path
import argparse
import hashlib
import json


def build(dest, prior):
    sources = Path(__file__).resolve().parent
    parent = sources.parent / "arrival"
    target = Path(dest)
    manifest = json.loads((prior / "plan.json").read_text())
    assert (
        hashlib.sha256((prior / "plan.json").read_bytes()).hexdigest()
        == "860ccea24932da816ee14821b9a82a4a9b5f1ae3d3935a87bfe655ff008b093e"
    )

    def original(name):
        file = parent / ("arrival_" + name + ".py")
        expected = {**manifest["source"], **manifest["evaluator"]}
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected[file.name]
        return file.read_text()

    def put(name, text):
        with (target / name).open("x") as f:
            f.write(text)

    for name in ["stop_balance.py", "test_balance.py", "build_balance.py"]:
        put(name, (sources / name).read_text())
    s = original("trial").replace(
        "from arrival_loss import stop_roles, terminal_margin",
        "from arrival_loss import stop_roles\nfrom stop_balance import reweighted",
    )
    s = s.replace(
        "arrival = terminal_margin(logits, labels, roles)",
        "arrival = reweighted(logits, labels, roles, self.move_ratio)",
    )
    assert "self.move_ratio" in s
    put("balance_trial.py", s)
    s = (
        original("fit")
        .replace("arrival_plan", "balance_plan")
        .replace("arrival_trial", "balance_trial")
        .replace("arrival_fit.py", "balance_fit.py")
    )
    s = s.replace(
        'job.arrival_weight = 0.25 if arm == "arrival" else 0.0',
        'job.arrival_weight = 0.25\n    job.move_ratio = 1.0 / 7.0 if arm == "balance" else 0.0',
    )
    s = s.replace(
        "arrival_weight=job.arrival_weight,",
        "arrival_weight=job.arrival_weight,\n        move_ratio=job.move_ratio,",
    )
    assert "job.move_ratio =" in s
    put("balance_fit.py", s)
    s = original("plan").replace(
        "from preserve_plan import PARENT, BEGIN, VOLUME, VOLUME_ID, IMAGE, validate as prior",
        "from preserve_plan import PARENT, BEGIN, VOLUME_ID\nfrom arrival_plan import validate as prior, budget",
    )
    s = s[: s.index("def budget(")] + s[s.index("def validate(") :]
    s = s.replace("import shutil\nimport subprocess\n", "").replace(
        "validate as prior, budget", "validate as prior, budget as budget"
    )
    s = s.replace('("router", "arrival")', '("goal", "balance")')
    for key in ("plan", "fit", "trial", "study", "eval"):
        s = s.replace('"arrival_' + key + '.py"', '"balance_' + key + '.py"')
    s = s.replace(
        '    "arrival_loss.py",',
        '    "arrival_loss.py",\n    "stop_balance.py",\n    "build_balance.py",',
    )
    s = s.replace(
        'PRESERVE_REV = "86b82f539153aeaaab3e24d3c2d0d9f0da382c69"',
        'ARRIVAL_REV = "6fa7a69e64d08739200b51295184e2cdba419a2a"\nCONTROL = "3de7eaab8441de35b1a3b32cb3ad0013a9ebaa4abadacd5821cd638841f8dd63"',
    )
    s = s.replace("PRESERVE_REV", "ARRIVAL_REV").replace(
        'os.environ["W"]', 'os.environ["AW"]'
    )
    s = s.replace(
        "0017dd1bee5687c3ede9adfe1019c8991a18db65dd5f546b5917f331dea87d3e",
        "860ccea24932da816ee14821b9a82a4a9b5f1ae3d3935a87bfe655ff008b093e",
    )
    s = s.replace(
        "8dc253de518f8a45211f4a7615cd338da7042b6b952ad9ef7744b979a95be90f",
        "0defd5e6d9762ffe721e6d2a562b4193ffa69d9ff7191edb731b23de527ca3c6",
    )
    s = s.replace('["inherited_sources"]', '["inherited"]').replace(
        '["parent_revision"]', '["base_revision"]'
    )
    s = s.replace(
        "        start=41856,",
        "        start=41856,\n        control=CONTROL,\n        previous_states=sha(last / 'arms.json'),",
    )
    s = s.replace(
        "Arrival adds 0.25 STOP-vs-move softplus margin 0.5 at goal and outside 3 m.",
        "Both add 0.25 STOP softplus margin at the exact goal. Only balance uses 0.25/7 on outside move rows. Reuse the matched router baseline.",
    )
    assert "from arrival_plan import validate" in s and "balance_plan.py" in s
    put("balance_plan.py", s)
    s = (
        original("eval")
        .replace("arrival_plan", "balance_plan")
        .replace("    BEGIN,", "    BEGIN,\n    CONTROL,")
    )
    s = s.replace("for arm in ARMS},", 'for arm in (*ARMS, "control")},')
    s = s.replace(
        "    incumbent = read(fork",
        '    check(rows[f"control-{N:05d}"]["sha256"] == CONTROL, "control identity")\n    incumbent = read(fork',
    )
    assert '(*ARMS, "control")' in s
    put("balance_eval.py", s)
    s = (
        original("study")
        .replace("arrival_plan", "balance_plan")
        .replace("arrival_eval", "balance_eval")
        .replace("    BEGIN,", "    BEGIN,\n    CONTROL,")
    )
    a = s.index("    def update(")
    b = s.index("        self.scores[name] = row", a)
    s = (
        s[:a]
        + """        last = Path(os.environ["AW"])
        tag = f"router-{N:05d}"
        ref = read(last/"development.json")[tag]
        folder = last/"scores"/tag/"627/dev"
        check(ref==dict(read(folder/"metrics.json"), arm="router", step=N, sha256=CONTROL), "control provenance")
        panel, self.control = trajectories(folder, CONTROL)
        check(panel == self.panel and list(self.control)==list(self.base), "control panel")
        self.control_sha = CONTROL
        self.update(dict(ref,arm="control",source_arm="router"),self.control)

    def update(self, row, scores):
        name = f"{row['arm']}-{N:05d}"
"""
        + s[b:]
    )
    put("balance_study.py", s)
    s = (
        (parent / "test_arrival_protocol.py")
        .read_text()
        .replace("arrival_plan", "balance_plan")
        .replace("arrival_eval", "balance_eval")
        .replace("arrival_study", "balance_study")
    )
    s = (
        s.replace('"router"', '"goal"')
        .replace('"arrival"', '"balance"')
        .replace("ARMS, BEGIN, N,", "ARMS, BEGIN, CONTROL, N,")
    )
    s = s.replace(
        "            data = {}",
        '            data = {f"control-{N:05d}":dict(sha256=CONTROL)}',
    )
    put("test_balance_protocol.py", s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("prior", type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise ValueError("enable assertions")
    build(a.destination, a.prior)
