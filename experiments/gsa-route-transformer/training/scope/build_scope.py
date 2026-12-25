"""Build the single scope intervention from immutable clean sources in a fresh directory."""

import argparse
import hashlib
import re
from pathlib import Path

REV = "bb67d57e09d5baddc0d642486548642510f2561c"
CHECKPOINT = "fdaa64363540bf9bf9b76f84302d13b3a50a1529f677e77d4ce452381de5cfa1"
PINS = {
    "source.sha256": "bbe129c1d3b2f0fbc3a9c469bdea02e041d72ef97fee970567fbe193fdf0489b",
    "plan.json": "8e31500020b6480b691a748bf4a14f4560bf6702aebbc6f57e68a4498c755a9b",
    "eval-source.json": "b18ed0460fbb791025398b27366f910b0059146858d0c058d8b4aaf4c219574d",
    "dev-failures.json": "bfe706db3bf2c6827fc64856f3c56bde756d69eff23cd67d5c03cb11537e861c",
    "development.json": "9be2630056f99c9e275f6d35ce1e9ed6793f7da63a3a56b6d1abeb916b695806",
    "verified-states.json": "2ec613ad33c775f340fd39215ae291ee034ea23f99401a98317e35523e073566",
}


def cut(src, start, end, value):
    i = src.index(start)
    return src[:i] + value + src[src.index(end, i) :]


def build(prior, target):
    here = Path(__file__).resolve().parent
    parent = here.parent / "clean"
    for name, checksum in PINS.items():
        if hashlib.sha256((prior / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("unverified control file " + name)
    expected = {
        n: h
        for h, n in (
            row.split() for row in (prior / "source.sha256").read_text().splitlines()
        )
    }

    def read(name):
        path = parent / (name + ".py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
            raise ValueError("changed template " + name)
        return (
            re.sub(
                r"clean_(plan|storage|trial|study|fit|eval|audit|failures|teacher)\b",
                r"scope_\1",
                path.read_text(),
            )
            .replace("CleanTrial", "ScopeTrial")
            .replace('"clean"', '"scope"')
            .replace("verify_parts", "scope_verify")
        )

    def write(name, text):
        compile(text, name, "exec")
        with (target / (name + ".py")).open("x") as f:
            f.write(text)

    target.mkdir()
    for key in ["scope_teacher", "test_scope", "build_scope"]:
        write(key, (here / (key + ".py")).read_text())
    write(
        "scope_storage",
        read("clean_storage")
        .replace("gsa-rt-clean-", "gsa-rt-scope-")
        .replace("runs/clean", "runs/scope"),
    )
    s = read("clean_plan").replace(
        "from stoprank_plan import (", "from clean_plan import ("
    )
    s = s.replace(
        '"stoprank_plan.py",', '"stoprank_plan.py", "clean_plan.py", "build_scope.py",'
    )
    s = (
        s.replace('os.environ["DW"]', 'os.environ["EW"]')
        .replace('os.environ["CW"]) / "runs/anchor', 'os.environ["ES"]) / "runs/clean')
        .replace('os.environ["CW"]', 'os.environ["EW"]')
    )
    s = re.sub('CONTROL = "[0-9a-f]{64}"', f'CONTROL = "{CHECKPOINT}"', s)
    s = re.sub('REV = "[0-9a-f]{40}"', f'REV = "{REV}"', s)
    for name in (
        "plan.json",
        "eval-source.json",
        "dev-failures.json",
        "development.json",
    ):
        i = s.index(f'sha(last / "{name}")')
        s = s[:i] + re.sub(r'(?<=")[0-9a-f]{64}(?=")', PINS[name], s[i:], count=1)
    s = s.replace(
        'check(read(ctrl)["sha256"] == CONTROL, "matched control")',
        f'check(read(ctrl)["sha256"] == CONTROL and sha(last/"verified-states.json")=="{PINS["verified-states.json"]}", "matched control")',
    )
    s = s.replace("exact anchor control", "exact clean control")
    s = cut(
        s,
        "        supervision=",
        "        selection=",
        """        supervision="CE + 0.25 hard move ranking + T^2 KL for teacher-correct multi-action states, T=2. In train_fit use the clean-view parent if the reference path has a mean of at least 10 distinct unvisited frontier nodes, otherwise use the same noisy input as the student. Student dropout is always 0.4. No inference switch.",
""",
    )
    write("scope_plan", s)
    s = read("clean_trial").replace(
        "from scope_teacher import paired_loss",
        "from scope_teacher import paired_loss, row_mask, FIELDS",
    )
    s = s.replace(
        "        counts = exposure(examples, L.geom)",
        """        counts = exposure(examples, L.geom)
        dense = [bool(exposure([item], L.geom)["dense_samples"]) for item in examples]
        require(RECIPE["min_frontier"]==10 and sum(dense)==counts["dense_samples"],"training groups")
""",
    ).replace(
        'torch.zeros(15, device="cuda")', 'torch.zeros(9+len(FIELDS), device="cuda")'
    )
    s = s.replace(
        'clean["gm"], labels',
        'clean["gm"], labels, row_mask(dense,active,logits.device)',
    )
    s = cut(
        s,
        "            noisy_n,",
        "        metrics = dict(",
        """            *paired_counts,
        ) = sums.tolist()
        counts.update(dict(zip(FIELDS,map(int,paired_counts),strict=True)))
""",
    )
    write("scope_trial", s)
    s = read("clean_fit").replace(
        "from scope_trial import ScopeTrial",
        "from scope_trial import ScopeTrial\nfrom scope_teacher import check_totals",
    )
    s = s.replace('os.environ["CW"]) / "runs/anchor', 'os.environ["ES"]) / "runs/clean')
    s = s.replace(
        "teacher_dropout=0.0,",
        "dense_teacher_dropout=0.0, other_teacher_dropout=0.4, training_min_frontier=10,",
    )
    s = cut(
        s,
        '            check(\n                job.result["clean_disagree"]',
        "            compare = control",
        """            check(check_totals(job.result), "paired teacher counts")
            for stat in ("examples","dense_samples","long_dense"):
                check(job.result[stat]==control["effect_totals"][stat], "different training exposure")
""",
    )
    write("scope_fit", s)
    s = read("clean_eval").replace(
        'cfg["teacher_dropout"] == 0.0',
        'cfg["dense_teacher_dropout"] == 0.0 and cfg["other_teacher_dropout"]==0.4 and cfg["training_min_frontier"]==10',
    )
    write("scope_eval", s)
    s = (
        read("clean_study")
        .replace('os.environ["CW"]', 'os.environ["EW"]')
        .replace('f"anchor-', 'f"clean-')
        .replace('arm="anchor"', 'arm="clean"')
    )
    s = s.replace(
        "        self.control_sha = CONTROL",
        """        # Reuse the fixed noisy arm for an additional paired breakdown only.
        from anchor_plan import ARMS as noisy_arms
        from clean_plan import CONTROL as noisy_sha
        check(noisy_arms==("anchor",),"unexpected noisy control")
        anchor_dir=Path(os.environ["CW"])/"scores/anchor-00320/627/dev"
        anchor_panel,self.noisy=trajectories(anchor_dir,noisy_sha)
        check(anchor_panel==self.panel and list(self.noisy)==list(self.base), "noisy control panel")
        self.control_sha = CONTROL""",
    )
    s = s.replace(
        '("vs_control", self.control)]',
        '("vs_control", self.control), ("vs_anchor",self.noisy)]',
    )
    write("scope_study", s)
    s = read("clean_failures").replace(
        "from scope_plan import CONTROL,",
        "from clean_plan import CONTROL as ANCHOR\nfrom scope_plan import CONTROL,",
    )
    s = s.replace(
        '"scores/anchor-00320", CONTROL))',
        '"scores/anchor-00320", ANCHOR))\n    paths.append(("clean", Path(os.environ["EW"]) / "scores/clean-00320", CONTROL))',
    )
    write("scope_failures", s)
    s = (
        read("verify_parts")
        .replace('os.environ["CW"]', 'os.environ["EW"]')
        .replace('f"anchor-', 'f"clean-')
    )
    s = s.replace(
        "from scope_storage import state_dir",
        "from scope_storage import state_dir\nfrom scope_teacher import check_totals",
    ).replace(
        'and ck["effect_totals"]["clean_disagree"] > 0',
        'and check_totals(ck["effect_totals"])',
    )
    write("scope_verify", s)
    write(
        "scope_audit",
        read("clean_audit").replace('os.environ["EW"]', 'os.environ["FW"]'),
    )
    write("test_scope_protocol", read("test_clean_protocol"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prior", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    build(a.prior, a.target)
