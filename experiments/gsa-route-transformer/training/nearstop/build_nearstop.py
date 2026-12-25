"""Materialize a single near-goal CE ablation using pinned training and report sources."""

import argparse
import hashlib
from pathlib import Path
import re

SCOPE_REV = "10ed45b56713ccbba9a733b96954aaecd61b6b5a"
SCOPE_FILES = {
    "plan.json": "78963b9b5c57313cde7907001d6ccbc9dbd57e065c05e84c4a9cc0bd5c208825",
    "development.json": "399e21d74fc3a70d9ad55740cc5e85de79bfbe9002e09f3c682b33939ac548b4",
    "dev-failures.json": "9a895eacc4121da11041bb492ee337ffc3b5244c5b5f3d1bf50a416314ff5a3a",
    "verified-states.json": "df33f4f3718d3d52c815ef07971e2a6204ba474e3f48c62d105b11f6b4ff1c57",
    "eval-source.json": "a84deb75411d8bd7e948e844d5b7cf907e2babb5c18dc14013b08121bcc95bea",
}
CLEAN_SOURCE = "bbe129c1d3b2f0fbc3a9c469bdea02e041d72ef97fee970567fbe193fdf0489b"
ANCHOR_TRIAL = "7329f15b74b3d627dd0014c52e220c5a18eef174bdcbd13b2f10b27ccdbd8bef"


def source(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return data.decode()


def cut(s, begin, end, value):
    start = s.index(begin)
    return s[:start] + value + s[s.index(end, start) :]


def build(prior, clean, target):
    here = Path(__file__).resolve().parent
    for name, digest in SCOPE_FILES.items():
        source(prior / name, digest)
    manifest = source(clean / "source.sha256", CLEAN_SOURCE)
    expected = {n: h for h, n in (row.split() for row in manifest.splitlines())}

    def read(name):
        p = here.parent / "clean" / (name + ".py")
        s = source(p, expected[p.name])
        return (
            re.sub(
                r"clean_(plan|fit|eval|storage|study|audit|failures|trial)\b",
                r"nearstop_\1",
                s,
            )
            .replace("CleanTrial", "NearStopTrial")
            .replace('"clean"', '"nearstop"')
            .replace("verify_parts", "nearstop_verify")
        )

    def put(key, code):
        compile(code, key, "exec")
        with (target / (key + ".py")).open("x") as file:
            file.write(code)

    target.mkdir()
    for module in (
        "build_nearstop",
        "nearstop_fit_audit",
        "nearstop_loss",
        "nearstop_diagnostics",
        "test_nearstop",
        "test_nearstop_stats",
    ):
        put(module, (here / (module + ".py")).read_text())
    put(
        "nearstop_storage",
        read("clean_storage")
        .replace("gsa-rt-clean-", "gsa-rt-nearstop-")
        .replace("runs/clean", "runs/nearstop"),
    )
    s = read("clean_plan").replace(
        "from stoprank_plan import (", "from scope_plan import ("
    )
    s = s.replace(
        '    "clean_teacher.py",',
        '    "nearstop_loss.py", "nearstop_diagnostics.py", "build_nearstop.py", "scope_plan.py", "clean_plan.py",',
    )
    s = s.replace('os.environ["DW"]', 'os.environ["FW"]')
    s = re.sub('REV = "[0-9a-f]{40}"', f'REV = "{SCOPE_REV}"', s)
    for name in (
        "plan.json",
        "eval-source.json",
        "dev-failures.json",
        "development.json",
    ):
        idx = s.index(f'sha(last / "{name}")')
        s = s[:idx] + re.sub(
            r'(?<=")[0-9a-f]{64}(?=")', SCOPE_FILES[name], s[idx:], count=1
        )
    s = s.replace(
        'check(read(ctrl)["sha256"] == CONTROL, "matched control")',
        f'check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="{SCOPE_FILES["verified-states.json"]}", "matched control")',
    )
    s = cut(
        s,
        "        supervision=",
        "        selection=",
        """        supervision="Same shared 40% image perturbation, parent KL and hard-move ranking as anchor. Only at supervised nonterminal moves less than 3m from the endpoint, retain conditional movement CE and use detached parent STOP probability at T=1 as Bernoulli target. All other CE labels unchanged.",
""",
    )
    s = s.replace(
        "    cfg = dict(",
        """    check(sha(root/"fit-audit.json")=="a9dcc84bc2bd10250c479c38e516b4f42cc87fff016a51690bb983a70f204ac4", "fit diagnostic identity")
    cfg = dict(
        fit_audit=sha(root/"fit-audit.json"),
        fit_script=sha(HERE/"nearstop_fit_audit.py"),""",
    )
    put("nearstop_plan", s)
    s = source(here.parent / "anchor/anchor_trial.py", ANCHOR_TRIAL)
    s = s.replace("AnchorTrial", "NearStopTrial").replace(
        "import torch.nn.functional as F",
        "from nearstop_loss import near_ce\nfrom nearstop_diagnostics import stats_dict",
    )
    s = s.replace("torch.zeros(9,", "torch.zeros(15,")
    s = s.replace(
        '            ce = F.cross_entropy(logits, labels, reduction="none")\n', ""
    )
    s = s.replace(
        "            kl, accept = masked_anchor(",
        """            ce,near=near_ce(logits,reference,x["gm"],labels,roles)
            kl, accept = masked_anchor(""",
    )
    s = s.replace(
        "                        pair.sum(),",
        "                        pair.sum(),\n                        *near.unbind(),",
    )
    s = s.replace(
        "            rank_sum,\n        ) = sums.tolist()",
        """            rank_sum, *window
        ) = sums.tolist()
        counts.update(stats_dict(window))""",
    )
    put("nearstop_trial", s)
    s = read("clean_fit").replace(
        "from nearstop_trial import NearStopTrial",
        "from nearstop_trial import NearStopTrial\nfrom nearstop_diagnostics import check_totals",
    )
    s = s.replace(
        "teacher_dropout=0.0,",
        "teacher_dropout=0.4, soft_stop_radius_m=3.0, soft_stop_temperature=1.0,",
    ).replace("independent_history=True", "independent_history=False")
    s = cut(
        s,
        '            check(\n                job.result["clean_disagree"]',
        "            compare = control",
        """            check(check_totals(job.result), "invalid near-goal counts")
            for k in ("examples","dense_samples","long_dense"):
                check(job.result[k]==control["effect_totals"][k],"exposure mismatch")
""",
    )
    put("nearstop_fit", s)
    s = (
        read("clean_eval")
        .replace(
            'cfg["teacher_dropout"] == 0.0',
            'cfg["teacher_dropout"] == 0.4 and cfg["soft_stop_radius_m"]==3.0 and cfg["soft_stop_temperature"]==1.0',
        )
        .replace(
            'cfg["independent_history"] is True', 'cfg["independent_history"] is False'
        )
    )
    put("nearstop_eval", s)
    put("nearstop_study", read("clean_study"))
    s = read("clean_failures").replace(
        "from nearstop_storage import state_dir",
        "from nearstop_storage import state_dir\nfrom nearstop_diagnostics import transitions",
    )
    s = s.replace(
        "        out[label] = dict(",
        """        if label=="anchor":
            matched=details
        out[label] = dict(""",
    )
    s = s.replace(
        '    return dict(\n        split="train_dev"',
        '''        if label in ARMS:
            out[label]["vs_anchor"]={g: transitions(matched,details,keys) for g,keys in groups.items()}
    return dict(
        split="train_dev"''',
    )
    put("nearstop_failures", s)
    s = read("verify_parts").replace(
        "from nearstop_storage import state_dir",
        "from nearstop_storage import state_dir\nfrom nearstop_diagnostics import check_totals",
    )
    s = s.replace(
        'and ck["effect_totals"]["clean_disagree"] > 0',
        'and check_totals(ck["effect_totals"])',
    )
    put("nearstop_verify", s)
    put(
        "nearstop_audit",
        read("clean_audit").replace('os.environ["EW"]', 'os.environ["GW"]'),
    )
    put("test_nearstop_protocol", read("test_clean_protocol"))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    for k in ("scope", "clean", "target"):
        arg.add_argument(k, type=Path)
    opts = arg.parse_args()
    build(opts.scope, opts.clean, opts.target)
