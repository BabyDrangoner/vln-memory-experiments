"""Derive the matched outside-STOP ablation from the authenticated halfstop control."""

from pathlib import Path
import argparse
import hashlib
import re

REV = "122a5bf9ea9b374a3a52398ecea94c15aa337035"
CONTROL = "2eee2cf81de7319bdffbf7b2e8e25dab2912b40ce942bc2a8a25dcfc8e210997"
PINS = {
    "source.sha256": "b5f53a415c8272494ae3f29f8c235fb02a1cac0e1373f520d5b2abaf10da4fb1",
    "plan.json": "6120d21597fa1dac13b4878961f7f288eb1a91f1d0356885580113a3824c32ed",
    "eval-source.json": "4067fd97329bf215afe3e4129628f3bb2a9f3628eda1f5474ae06ccacbc9629e",
    "verified-states.json": "10f3dd8baf21e92eacb559584c4d6bfa94fd75c64d9d654185a78b038cc34d37",
    "development.json": "2434738ace74d42948f1866b79c983ceabb7707400872f2aa0784dfe0347aa82",
    "dev-failures.json": "84cca8992e324d0d4746ecdcf93aa1648dbfa81fbd46ee0e0008bc1707a999d8",
}


def load(path, sha):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != sha:
        raise ValueError(f"source changed {path.name}")
    return body.decode()


def build(prior, dest):
    here = Path(__file__).resolve().parent
    for key, sha in PINS.items():
        load(prior / key, sha)
    hashes = {
        n: h
        for h, n in (
            row.split() for row in (prior / "source.sha256").read_text().splitlines()
        )
    }

    def read(key):
        name = "halfstop_" + key + ".py"
        body = load(prior / "code" / name, hashes[name])
        return (
            body.replace("halfstop", "farstop")
            .replace("HalfStopTrial", "FarStopTrial")
            .replace(
                "from farstop_diagnostics import", "from halfstop_diagnostics import"
            )
        )

    def write(name, text):
        compile(text, name, "exec")
        with (dest / (name + ".py")).open("x") as f:
            f.write(text)

    dest.mkdir()
    for key in ("build_farstop", "farstop_prefix", "farstop_loss", "test_farstop"):
        write(key, (here / (key + ".py")).read_text())
    s = read("storage").replace(
        'ROOT = VOLUME / "runs" / NAME\nSTATE =', "ROOT = STATE ="
    )
    s = s.replace("import VOLUME, VOLUME_ID", "import VOLUME_ID")
    s = s.replace(
        "    reserve_bytes=", "    prior_order_bytes=96_000_000,\n    reserve_bytes="
    )
    s = s.replace(
        '+ IDENTITY["reserve_bytes"]',
        '+ IDENTITY["prior_order_bytes"] + IDENTITY["reserve_bytes"]',
    )
    s = s.replace(
        "    # The data ext4 only receives code, logs and evaluations. No checkpoint bytes land there.",
        "    # Previous data volume remains read-only. Verify both physical drives.",
    )
    s = s.replace("score_budget(root, 0)", 'score_budget(Path(os.environ["HW"]), 0)')
    write("farstop_storage", s)

    s = read("plan").replace(
        "from nearstop_plan import (", "from halfstop_plan import ("
    )
    s = s.replace(
        '"farstop_diagnostics.py"',
        '"halfstop_plan.py", "halfstop_loss.py", "halfstop_diagnostics.py"',
    )
    s = (
        s.replace('os.environ["GW"]', 'os.environ["HW"]')
        .replace('os.environ["GS"]', 'os.environ["HS"]')
        .replace("runs/nearstop/", "runs/halfstop/")
    )
    s = re.sub('REV = "[0-9a-f]{40}"', f'REV = "{REV}"', s)
    s = re.sub('CONTROL = "[0-9a-f]{64}"', f'CONTROL = "{CONTROL}"', s)
    for name in (
        "plan.json",
        "eval-source.json",
        "dev-failures.json",
        "development.json",
        "verified-states.json",
    ):
        i = s.index(f'"{name}"')
        s = s[:i] + re.sub(r'(?<=")[0-9a-f]{64}(?=")', PINS[name], s[i:], count=1)
    s = s.replace(
        'audit=digest(("farstop_failures.py",',
        'audit=digest(("farstop_prefix.py","farstop_failures.py",',
    )
    s = s.replace(
        "move_stop_target_scale=0.5,",
        "hard_far_weight=0.25, hard_far_max_t=13, move_stop_target_scale=0.5,",
    )
    s = s.replace("exact nearstop control", "exact halfstop control")
    s = s.replace(
        "All other CE labels unchanged.",
        "All other CE labels unchanged. Only addition to halfstop: 0.25 times one continuation BCE per episode, at maximal STOP probability among movement-supervised states at least 3m from goal with t < 14. Same teacher/sample weights and normalization.",
    )
    write("farstop_plan", s)
    s = read("trial").replace(
        "from farstop_loss import near_ce",
        "from halfstop_loss import near_ce\nfrom farstop_loss import FarStop",
    )
    s = s.replace(
        "        for t in range(15):",
        """        far = FarStop(RECIPE["teacher_weight"])
        losses = []
        for t in range(15):""",
    )
    s = s.replace(
        "            loss.backward()",
        """            losses.append(loss)
            if t < 14:
                far.add(logits, active, roles)""",
    )
    s = s.replace(
        "        if text.requires_grad:",
        """        hard, count, high = far.finish(logits)
        (torch.stack(losses).sum() + 0.25 * hard).backward()
        hard_value = float(hard.detach())
        counts.update(hard_far_episodes=count,hard_far_high=high)
        if text.requires_grad:""",
    )
    s = s.replace(
        "loss=total,", "loss=total+0.25*hard_value, hard_far_loss=hard_value,"
    )
    s = s.replace(
        "anchor_kl_sum=extra,", "anchor_kl_sum=extra, hard_far_loss_sum=hard_value,"
    )
    write("farstop_trial", s)

    s = read("fit").replace(
        'os.environ["GS"]) / "runs/nearstop"', 'os.environ["HS"]) / "runs/halfstop"'
    )
    s = s.replace(
        "move_stop_target_scale=0.5,",
        "hard_far_weight=0.25, hard_far_max_t=13, move_stop_target_scale=0.5,",
    )
    s = s.replace(
        "            check(check_totals(job.result)",
        """            counts = job.result
            check(0 < counts["hard_far_episodes"] <= counts["examples"]
                  and 0 <= counts["hard_far_high"] <= counts["hard_far_episodes"]
                  and 0 < counts["hard_far_loss_sum"] < float("inf"), "missing outside supervision")
            check(check_totals(job.result)""",
    )
    write("farstop_fit", s)
    write(
        "farstop_eval",
        read("eval").replace(
            'and cfg["move_stop_target_scale"]',
            'and cfg["hard_far_weight"] == 0.25 and cfg["hard_far_max_t"]==13 and cfg["move_stop_target_scale"]',
        ),
    )
    s = (
        read("study")
        .replace('os.environ["GW"]', 'os.environ["HW"]')
        .replace('f"nearstop-', 'f"halfstop-')
        .replace('arm="nearstop"', 'arm="halfstop"')
    )
    s = s.replace("import argparse", "import argparse\nimport shutil")
    s = s.replace(
        "            wait_resources(root)",
        """            check(shutil.disk_usage("/mnt/e").free > 1.6*1024**3 + 20_000_000, "host E split reserve")
            wait_resources(root)""",
    )
    write("farstop_study", s)
    s = (
        read("verify")
        .replace('os.environ["GW"]', 'os.environ["HW"]')
        .replace('f"nearstop-', 'f"halfstop-')
    )
    s = s.replace(
        'and check_totals(ck["effect_totals"]),',
        """and check_totals(ck["effect_totals"])
                and cfg["hard_far_weight"] == 0.25 and cfg["hard_far_max_t"] == 13
                and 0 < ck["effect_totals"]["hard_far_episodes"] <= k*8
                and 0 <= ck["effect_totals"]["hard_far_high"] <= ck["effect_totals"]["hard_far_episodes"]
                and 0 < ck["effect_totals"]["hard_far_loss_sum"] < float("inf"),""",
    )
    write("farstop_verify", s)
    s = read("failures").replace(
        "from prefix_pairs import report", "from farstop_prefix import report"
    )
    s = (
        s.replace('os.environ["GW"]', 'os.environ["HW"]')
        .replace('"nearstop"', '"halfstop"')
        .replace("scores/nearstop-", "scores/halfstop-")
        .replace("vs_nearstop", "vs_halfstop")
    )
    write("farstop_failures", s)
    write(
        "farstop_audit", read("audit").replace('os.environ["HW"]', 'os.environ["IW"]')
    )
    test = "test_halfstop_protocol.py"
    write(
        "test_farstop_protocol",
        load(prior / "code" / test, hashes[test]).replace("halfstop", "farstop"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prior", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.prior, args.dest)
