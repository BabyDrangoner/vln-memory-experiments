"""Train the published B16 + Route Transformer in place, without changing the deployed policy."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

import batch
from gr import GRExpert
from model import Router
from train_gsa_rt import Learner, ROOT, emit, read, sha

BASE = "bb099841033f898f8144a281d6803055515a12a1"
ROSTER = ROOT / "src/roster.json"
OLD_CONFIG = ROOT / "runs/b16-627/config.json"
PINS = {
    "src/roster.json": "9e196f2f993188d4078a51c48580bf4e23d4ef2db88b6cde0ba46510d246ae7d",
    "runs/b16-627/config.json": "8b070663e55289e6761a3fd6083550a8d2266f75a98436eeea8203556e3297cf",
    "src/fast_val.py": "38ad37feb341226eff78509db32f06674f374f14742a7da149ddc7eee37f6fdd",
    "src/gsa_eval.py": "e347180e0a80792672ddc7c1dab8acb99a3883769bcbb5a34432fb454b00d904",
    "src/terminal.py": "3c66779d22e642c9953cd8add4c4ac36ff5fac3e0109547a7dad2d72ee98543d",
}
SEED = 627
WARM = 256
PAIR = 512
TOTAL = 40000
CONFIG = dict(
    seed=SEED,
    warm=WARM,
    pair=PAIR,
    max_steps=TOTAL,
    batch=4,
    horizon=15,
    peak_lr=dict(router=1.6e-4, graph=1.0e-5, language=4.0e-6),
    warm_lr_steps=96,
    min_lr_ratio=0.1,
    weight_decay=0.01,
    clip=40.0,
    dropout=0.4,
    language_layers=3,
    teacher_start=1.0,
    teacher_end=0.2,
    teacher_anneal=2000,
    schedule="warmup-cosine",
    optimizer="AdamW",
    precision="bf16 autocast encoder, fp32 master/router",
    objective="DAgger CE",
    sampling="alternate train_fit and aug_fit, 4 teacher + 4 policy",
    checkpoint_steps=[WARM, PAIR, 2000, 8000, 16000, 28000, TOTAL],
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin():
    for name, h in PINS.items():
        require(sha(ROOT / name) == h, name)
    cfg = read(OLD_CONFIG)
    for name, h in cfg["source"].items():
        require(sha(ROOT / "src" / name) == h, name)
    require(sha(ROOT / "gsa-data.json") == cfg["data_manifest"], "manifest")
    require(read(ROOT / "fit/identity.json") == cfg["train_assets"], "train assets")
    require(
        read(ROOT / "geom/train-ready.json")["hashes"] == cfg["train_geometry"],
        "geometry",
    )
    return cfg


def split_streams(learner):
    panels = read(ROSTER)["panels"]
    fit = set(panels["train_fit"])
    dev = set(panels["discovery"] + panels["confirm"])
    require(
        len(fit) == 49
        and len(dev) == 12
        and not fit & dev
        and set(learner.dist) == fit | dev,
        "scan membership",
    )
    summary = {}
    for stream, key, count in zip(
        learner.streams, ["train_fit", "aug_fit"], [11149, 912876]
    ):
        # Keep the original token offsets. Only the permutation is over the fit subset.
        keep = np.array([s in fit for s, p, h in stream.r], dtype=bool)[stream.idx]
        lookup = np.flatnonzero(keep).astype(np.int32)
        require(len(lookup) == count, "unexpected fit split")
        stream.N = stream.pos = len(lookup)
        stream.perm = None
        stream.lookup = lookup
        summary[key] = dict(
            n=count,
            excluded=int((~keep).sum()),
            indices=hashlib.sha256(lookup.tobytes()).hexdigest(),
        )
    return fit, summary


def draw(stream, fit):
    result = []
    for _ in range(8):
        if stream.pos == stream.N:
            stream.perm = np.random.permutation(stream.N).astype(np.int32)
            stream.pos = 0
        j = stream.lookup[stream.perm[stream.pos]]
        stream.pos += 1
        s, p, h = stream.r[stream.idx[j]]
        require(s in fit, "dev leak")
        result.append((s, p, h, stream.ids[stream.offset[j] : stream.offset[j + 1]]))
    return result


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def encoder_groups(m):
    return {
        "graph": [m.global_encoder, m.local_encoder],
        "language": list(m.lang_encoder.layer[-CONFIG["language_layers"] :]),
    }


def set_mode(m, net, tune):
    m.requires_grad_(False).eval()
    net.requires_grad_(True).train()
    if tune:
        for modules in encoder_groups(m).values():
            for sub in modules:
                sub.requires_grad_(True).train()
    require(
        not any(p.requires_grad for p in m.img_embeddings.parameters()),
        "panorama must stay frozen",
    )
    require(
        not any(p.requires_grad for p in m.embeddings.parameters()),
        "embedding must stay frozen",
    )


def delta_keys(model):
    return [
        k
        for k in model.state_dict()
        if k.startswith(
            (
                "global_encoder.",
                "local_encoder.",
                "lang_encoder.layer.6.",
                "lang_encoder.layer.7.",
                "lang_encoder.layer.8.",
            )
        )
    ]


def restore_models(ex, net, ck):
    net.load_state_dict(ck["router"], strict=True)
    m = ex.model
    state = ck["encoder"]
    expected = set(delta_keys(m)) if ck["branch"] == "adapt" else set()
    require(set(state) == expected, "partial encoder")
    # The other entries came from the hash-pinned, strictly loaded GR-DUET snapshot.
    m.load_state_dict({**m.state_dict(), **state}, strict=True)


def restore_policy(ck):
    cfg = pin()
    ex = GRExpert("cuda")
    require(ex.identity == cfg["pretrained"], "evaluation encoder")
    net = Router()
    del net.g_read, net.l_read
    restore_models(ex, net, ck)
    return ex, net.cuda().eval()


def schedule(i, group):
    start = 0 if group == "router" else WARM
    u = max(
        0.0,
        (i - start - CONFIG["warm_lr_steps"])
        / (TOTAL - start - CONFIG["warm_lr_steps"]),
    )
    factor = min(1.0, max(0.0, (i - start) / CONFIG["warm_lr_steps"]))
    floor = CONFIG["min_lr_ratio"]
    return (
        CONFIG["peak_lr"][group]
        * factor
        * (floor + (1 - floor) * (1 + math.cos(math.pi * u)) / 2)
    )


def save_rng(learner, action_rng):
    return dict(
        random=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
        action_rng=action_rng.get_state(),
        stream=[s.state() for s in learner.streams],
    )


def load_rng(learner, action_rng, ck):
    random.setstate(ck["random"])
    np.random.set_state(ck["numpy"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["gpu"])
    action_rng.set_state(ck["action_rng"])
    for s, state in zip(learner.streams, ck["stream"], strict=True):
        s.load(state)
        require(0 <= s.pos <= s.N and (s.perm is None or len(s.perm) == s.N), "sampler")


class Run:
    def __init__(self, branch):
        seed()
        previous = pin()
        self.branch = branch
        self.adapt = branch == "adapt"
        self.learner = L = Learner(SEED)
        require(L.config == previous, "training implementation or assets changed")
        self.fit, splits = split_streams(L)
        self.net, self.model = L.net, L.model
        self.action_rng = torch.Generator(device="cuda").manual_seed(SEED + 1)
        self.groups = {"router": list(self.net.parameters())}
        for key, modules in encoder_groups(self.model).items():
            self.groups[key] = [p for m in modules for p in m.parameters()]
        self.opt = torch.optim.AdamW(
            [dict(params=v, name=k) for k, v in self.groups.items()],
            lr=0.0,
            weight_decay=CONFIG["weight_decay"],
            fused=True,
        )
        set_mode(self.model, self.net, self.adapt)
        self.counts = {
            k: sum(p.numel() for p in v if p.requires_grad)
            for k, v in self.groups.items()
        }
        require(self.counts["router"] == 1864129, "unexpected route policy")
        self.config = dict(
            base=BASE,
            source=sha(Path(__file__)),
            program=CONFIG,
            pins=PINS,
            split=splits,
            original=previous,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
        )
        self.step = 0
        self.elapsed = 0.0
        self.parent = None
        self.initial = None
        self.names = list(delta_keys(self.model)) if self.adapt else []
        require(
            set(self.names)
            == {n for n, p in self.model.named_parameters() if p.requires_grad},
            "checkpoint key set",
        )
        self.witness = {
            k: next(p for p in self.groups[k] if p.requires_grad and p.ndim == 2)
            for k, v in self.counts.items()
            if v
        }
        self.witness["frozen"] = self.model.img_embeddings.img_linear.weight

    def resume(self, path, digest, fork):
        require(sha(path) == digest, "resume SHA")
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        require(ck["config"] == self.config, "strict resume config")
        if fork:
            require(
                ck["branch"] == "shared"
                and self.branch in ["adapt", "frozen"]
                and ck["step"] == WARM,
                "invalid fork",
            )
        else:
            require(ck["branch"] == self.branch, "branch mismatch")
        self.initial = digest if fork else ck["initial"]
        self.parent = digest
        restore_models(self.learner.ex, self.net, ck)
        # AdamW moves CPU states to the parameter device on load.
        self.opt.load_state_dict(ck["optimizer"])
        self.step, self.elapsed = ck["step"], ck["elapsed"]
        require(ck["scheduler_step"] == self.step, "scheduler")
        load_rng(self.learner, self.action_rng, ck)
        require(
            all(
                self.opt.state[p]["step"].item() == self.step
                for p in self.groups["router"]
            ),
            "optimizer steps",
        )
        if not fork:
            require(self.counts == ck["counts"], "gradient groups")
        require(
            torch.equal(self.action_rng.get_state(), ck["action_rng"]), "action sampler"
        )

    def update(self):
        i = self.step + 1
        L = self.learner
        for group in self.opt.param_groups:
            group["lr"] = (
                schedule(i, group["name"]) if self.counts[group["name"]] else 0.0
            )
        self.opt.zero_grad(set_to_none=True)
        examples = draw(L.streams[(i - 1) % 2], self.fit)
        states = [batch.State(L.ex.graph_type, s, p[0], h) for s, p, h, _ in examples]
        hist = torch.zeros(8, 15, 16, 768, device="cuda")
        # Same forward as batch.py. Keep only a single navigation step on the
        # autograd tape, accumulate gradients into a leaf for the shared text.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lang, tm = batch.text_emb.__wrapped__(self.model, [v[3] for v in examples])
        ctx = lang.detach().requires_grad_(lang.requires_grad)
        active = list(range(8))
        w = CONFIG["teacher_end"] + (
            CONFIG["teacher_start"] - CONFIG["teacher_end"]
        ) * max(0.0, 1 - i / CONFIG["teacher_anneal"])
        totals = torch.zeros(5, device="cuda")
        n = 0
        for t in range(15):
            live, photos, gold = [], [], []
            for j in active:
                s = states[j]
                s.enter(L.geom[s.scan][s.v], t)
                photos.append(L.views[s.scan + "_" + s.v])
                live.append(s)
                gold.append(s.target(L.dist, examples[j][1], j < 4, t))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = batch.features.__wrapped__(
                    self.model,
                    live,
                    L.images[photos],
                    ctx,
                    tm,
                    hist,
                    active,
                    t,
                    CONFIG["dropout"],
                )
            require(
                not hist.requires_grad, "frozen panorama history built a gradient graph"
            )
            logits = self.net(x)["f"].masked_fill(~x["gm"], -torch.inf)
            labels = torch.tensor(gold, device="cuda")
            ce = F.cross_entropy(logits, labels, reduction="none")
            nt = sum(j < 4 for j in active)
            loss = (w * ce[:nt].sum() + ce[nt:].sum()) / 4
            with torch.no_grad():
                sampled = (
                    logits
                    - torch.empty_like(logits)
                    .exponential_(generator=self.action_rng)
                    .log()
                ).argmax(1)
                totals += torch.stack(
                    [
                        loss.detach(),
                        ce.sum(),
                        (logits.argmax(1) == labels).sum(),
                        (sampled == 0).sum(),
                        (labels == 0).sum(),
                    ]
                )
            loss.backward()
            n += len(active)
            keep = []
            for j, a, y in zip(active, sampled.tolist(), gold, strict=True):
                a = y if j < 4 else a
                if y and a and t < 14:
                    s = states[j]
                    s.move(s.acts[a])
                    keep.append(j)
            active = keep
            if not active:
                break
        if lang.requires_grad:
            lang.backward(ctx.grad)
        norms = {}
        for k, params in self.groups.items():
            if self.counts[k]:
                grads = [p.grad for p in params if p.grad is not None]
                require(len(grads) == len(params), f"missing gradient in {k}")
                norms[k] = torch.linalg.vector_norm(
                    torch.stack(torch._foreach_norm(grads))
                )
        norm = torch.nn.utils.clip_grad_norm_(
            [p for ps in self.groups.values() for p in ps],
            CONFIG["clip"],
            error_if_nonfinite=True,
        )
        if i in (1, WARM + 1):
            before = {k: p.detach().clone() for k, p in self.witness.items()}
        else:
            before = None
        self.opt.step()
        self.step = i
        if before is not None:
            changed = {
                k: float((self.witness[k] - p).detach().abs().max())
                for k, p in before.items()
            }
            require(
                changed["frozen"] == 0
                and all(v > 0 for k, v in changed.items() if k != "frozen"),
                str(changed),
            )
            print("update check", changed, flush=True)
        loss_val, ce_sum, right, stops, gold_stops = totals.tolist()
        return dict(
            loss=loss_val,
            ce=ce_sum / n,
            accuracy=right / n,
            states=n,
            draw_stops=stops / n,
            expert_stops=gold_stops / n,
            grad=float(norm),
            **{"grad_" + k: float(v) for k, v in norms.items()},
        )

    def save(self, out):
        p = out / f"step-{self.step:05}.pt"
        require(not p.exists(), "immutable checkpoint")
        require(shutil.disk_usage(out).free > 4 * 1024**3, "low WSL disk space")
        for drive in ["/mnt/c", "/mnt/d"]:
            if os.path.ismount(drive):
                require(shutil.disk_usage(drive).free > 5 * 1024**3, "low host space")
        enc = self.model.state_dict()
        ck = dict(
            config=self.config,
            branch=self.branch,
            initial=self.initial,
            parent=self.parent,
            step=self.step,
            scheduler_step=self.step,
            elapsed=self.elapsed,
            counts=self.counts,
            router=self.net.state_dict(),
            encoder={k: enc[k] for k in self.names},
            optimizer=self.opt.state_dict(),
            **save_rng(self.learner, self.action_rng),
        )
        tmp = p.with_suffix(".partial")
        with tmp.open("xb") as f:
            torch.save(ck, f)
            f.flush()
            os.fsync(f.fileno())
        digest = sha(tmp)
        copy = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)
        require(
            copy["step"] == self.step and copy["config"] == self.config,
            "checkpoint readback",
        )
        require(set(copy["encoder"]) == set(self.names), "checkpoint encoder readback")
        require(
            len(copy["optimizer"]["state"]) == len(self.opt.state), "optimizer readback"
        )
        tmp.rename(p)
        rec = dict(
            file=p.name,
            step=self.step,
            sha256=digest,
            elapsed=self.elapsed,
            bytes=p.stat().st_size,
            branch=self.branch,
            parent=self.parent,
        )
        emit(p.with_suffix(".json"), rec)
        emit(out / "latest.json", rec)
        self.parent = digest
        print("saved", json.dumps(rec), flush=True)


def main():
    require(__debug__, "assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--branch", choices=["shared", "frozen", "adapt"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--end", type=int, required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--fork", type=Path)
    ap.add_argument("--sha")
    args = ap.parse_args()
    require(bool(args.resume or args.fork) == bool(args.sha), "checkpoint SHA required")
    require(
        args.end <= dict(shared=WARM, frozen=PAIR, adapt=TOTAL)[args.branch],
        "stage bound",
    )
    require(args.branch == "shared" or args.fork or args.resume, "fork required")
    require(args.end in CONFIG["checkpoint_steps"], "unsupported endpoint")
    torch.cuda.set_per_process_memory_fraction(0.59)
    out = args.out
    out.mkdir(exist_ok=bool(args.resume), parents=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = Run(args.branch)
    if args.resume:
        last = read(out / "latest.json")
        require(
            last["sha256"] == args.sha
            and (out / last["file"]).resolve() == args.resume.resolve(),
            "resume must use latest verified checkpoint",
        )
        run.resume(args.resume, args.sha, False)
        require(run.config == read(out / "config.json"), "directory identity")
    else:
        if args.fork:
            run.resume(args.fork, args.sha, True)
        emit(out / "config.json", run.config)
    require(args.end > run.step, "completed segment")
    print(
        "begin",
        run.branch,
        run.step,
        args.end,
        run.counts,
        run.config["split"],
        flush=True,
    )
    sums = Counter()
    start = run.step
    last_step = start
    elapsed = run.elapsed
    tick = time.monotonic()
    while run.step < args.end:
        row = run.update()
        run.elapsed = elapsed + time.monotonic() - tick
        sums.update(row)
        k = run.step - start
        if k in (1, 2, 5, 10) or run.step % 25 == 0 or run.step == args.end:
            stats = {
                key: round(v / (run.step - last_step), 6) for key, v in sums.items()
            }
            stats.update(
                step=run.step,
                branch=run.branch,
                elapsed=round(run.elapsed, 3),
                sec_per_step=round((run.elapsed - elapsed) / k, 4),
                lr={g["name"]: g["lr"] for g in run.opt.param_groups},
                gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
            print(json.dumps(stats), flush=True)
            with (out / "train.jsonl").open("a") as f:
                print(json.dumps(stats), file=f)
            emit(out / "progress.json", stats)
            last_step = run.step
            sums.clear()
        if run.step in CONFIG["checkpoint_steps"] or run.step == args.end:
            run.save(out)


if __name__ == "__main__":
    main()
