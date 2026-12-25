"""Reproduce a fixed midpoint intervention from the immutable nearstop experiment."""

from pathlib import Path
import argparse
import hashlib
import re

REV = "a60405c44e72d4c71810a867f7dc44ac196a01e9"
CONTROL = "0cce3bde88f813618f76d4effd78a6aa1048d2724dd550a7b84c18ce1416d499"
PINS = {
    "source.sha256": "f8e1f021522974aa07cb85a792416e75d2f0cf75ea6b6a5311ffb94427e255c0",
    "plan.json": "c728fee786d3ca724e7e08cd7460be7eb75e83b2c55b066a9674c40b149cb2d6",
    "eval-source.json": "3d0839dac9790e131855524cd619973a7dd5c6382c922607752ffaee9c0fe08e",
    "verified-states.json": "6a08fbae784761fb2b0e2f9cb84f1e207afd9654163fe68eac012239c0878b64",
    "development.json": "eb2c72381d0b09712ae76936ebdf2156668d0a650eac5f01a5a69b75a849a9af",
    "dev-failures.json": "93a2e62247482c142a4ef2726affc9387a9b046954e206b8694b015144f5b035",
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
        name = "nearstop_" + key + ".py"
        body = load(prior / "code" / name, hashes[name])
        return body.replace("nearstop", "halfstop").replace(
            "NearStopTrial", "HalfStopTrial"
        )

    def write(name, text):
        compile(text, name, "exec")
        with (dest / (name + ".py")).open("x") as f:
            f.write(text)

    dest.mkdir()
    for key in (
        "build_halfstop",
        "prefix_pairs",
        "test_halfstop",
        "region_stats",
        "test_region_stats",
    ):
        write(key, (here / (key + ".py")).read_text())
    write("halfstop_storage", read("storage"))
    s = read("plan").replace("from scope_plan import (", "from nearstop_plan import (")
    s = s.replace(
        '"build_halfstop.py",',
        '"build_halfstop.py", "region_stats.py", "nearstop_plan.py",',
    )
    s = (
        s.replace('os.environ["FW"]', 'os.environ["GW"]')
        .replace(
            'os.environ["CW"]) / "runs/anchor', 'os.environ["GS"]) / "runs/nearstop'
        )
        .replace('os.environ["CW"]', 'os.environ["GW"]')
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
        "    cfg = dict(",
        """    check(sha(root/"prefix-prior.json")=="e5e89ee1ebaf3573ede97eeb03648b13a96b70c18eb3e513ec66634656ec2a1c","prefix audit")
    cfg = dict(
        prefix_pairs=sha(root/"prefix-prior.json"),
        prefix_source=sha(HERE/"prefix_pairs.py"),
        move_stop_target_scale=0.5,""",
    )
    s = s.replace("exact anchor control", "exact nearstop control").replace(
        "use detached parent STOP probability",
        "use half of the detached parent STOP probability",
    )
    s = s.replace(
        'sha(HERE/"halfstop_fit_audit.py")', 'sha(HERE/"nearstop_fit_audit.py")'
    )
    write("halfstop_plan", s)
    s = (
        read("loss")
        .replace(
            "Keep the parent's STOP probability",
            "Use half the parent's STOP probability",
        )
        .replace("six detached", "seven detached")
        .replace(
            "and change from ordinary CE.", "change from ordinary CE, and target mass."
        )
        .replace("scores.new_zeros(6)", "scores.new_zeros(7)")
    )
    s = s.replace("odds, q, reduction", "odds, 0.5*q, reduction").replace(
        "                (loss - base).sum(),",
        "                (loss - base).sum(),\n                0.5*q.masked_fill(~near,0.0).sum(),",
    )
    write("halfstop_loss", s)
    s = read("diagnostics").replace(
        "import math", "import math\nfrom region_stats import FIELDS,verify_counts"
    )
    s = s.replace(
        '    "near_ce_delta",', '    "near_ce_delta",\n    "near_target_sum", *FIELDS,'
    ).replace(
        "        all(math.isfinite",
        "        verify_counts(stats) and all(math.isfinite",
    )
    write("halfstop_diagnostics", s)
    s = read("trial").replace(
        "from halfstop_diagnostics import stats_dict",
        "from halfstop_diagnostics import stats_dict, STAT_NAMES\nfrom region_stats import region_stats",
    )
    s = s.replace("torch.zeros(15, device=", "torch.zeros(9+len(STAT_NAMES), device=")
    s = s.replace(
        "                        *near.unbind(),",
        '                        *near.unbind(),\n                        *region_stats(logits,reference,x["gm"],labels,roles).unbind(),',
    )
    write("halfstop_trial", s)
    s = (
        read("fit")
        .replace(
            'os.environ["CW"]) / "runs/anchor', 'os.environ["GS"]) / "runs/nearstop'
        )
        .replace(
            "        teacher_dropout=0.4,",
            "        move_stop_target_scale=0.5, teacher_dropout=0.4,",
        )
    )
    write("halfstop_fit", s)
    s = read("eval").replace(
        'and cfg["teacher_dropout"] == 0.4',
        'and cfg["move_stop_target_scale"]==0.5 and cfg["teacher_dropout"] == 0.4',
    )
    write("halfstop_eval", s)
    s = (
        read("study")
        .replace('os.environ["CW"]', 'os.environ["GW"]')
        .replace('f"anchor-', 'f"nearstop-')
        .replace('arm="anchor"', 'arm="nearstop"')
    )
    s = s.replace(
        "        self.control_sha = CONTROL",
        """        from nearstop_plan import CONTROL as anchor_sha
        anchor_dir=Path(os.environ["CW"])/"scores/anchor-00320/627/dev"
        anchor_panel,self.anchor=trajectories(anchor_dir,anchor_sha)
        check(anchor_panel==self.panel and list(self.anchor)==list(self.base),"anchor panel")
        self.control_sha = CONTROL""",
    ).replace(
        '("vs_control", self.control)]',
        '("vs_control", self.control),("vs_anchor",self.anchor)]',
    )
    write("halfstop_study", s)
    s = read("failures").replace(
        "from halfstop_plan import CONTROL,",
        "from nearstop_plan import CONTROL as ANCHOR\nfrom prefix_pairs import report\nfrom halfstop_plan import CONTROL,",
    )
    s = s.replace(
        '"scores/anchor-00320", CONTROL))',
        '"scores/anchor-00320", ANCHOR))\n    paths.append(("nearstop",Path(os.environ["GW"])/"scores/nearstop-00320",CONTROL))',
    )
    s = s.replace(
        '        if label=="anchor":',
        '        if label=="nearstop":\n            full=details\n        if label=="anchor":',
    )
    s = s.replace(
        '            out[label]["vs_anchor"]=',
        '            out[label]["vs_nearstop"]={g:transitions(full,details,keys) for g,keys in groups.items()}\n            out[label]["vs_anchor"]=',
    )
    s = s.replace(
        'split="train_dev", script=',
        'split="train_dev", prefixes=report(out["halfstop"]["checkpoint"]), script=',
    )
    write("halfstop_failures", s)
    write(
        "halfstop_verify",
        read("verify")
        .replace('os.environ["CW"]', 'os.environ["GW"]')
        .replace('f"anchor-', 'f"nearstop-'),
    )
    write(
        "halfstop_audit", read("audit").replace('os.environ["GW"]', 'os.environ["HW"]')
    )
    test = "test_nearstop_protocol.py"
    write(
        "test_halfstop_protocol",
        load(prior / "code" / test, hashes[test]).replace("nearstop", "halfstop"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prior", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.prior, args.dest)
