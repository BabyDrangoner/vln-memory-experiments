"""Training-only paired interventions on the frozen-identity GR-DUET B16 policy."""

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F

import batch
import gr
import refit
from refit import draw, emit, load_rng, read, require, save_rng, sha
from teacher import FrozenActions, kd_loss
from tour_train import TourMemory

CODE = Path(__file__).resolve().parent
REV = "9f85a1e24de775d9bf35cea56a256959ed9560e0"
SHA = "83a99771bb23c6a63bfc8beae4c4aa356c2ed3cf07f075c82201a8d60057fa7b"
ARMS = ("control", "kd", "memory", "staged", "combined")
FIRST = 256
ENDS = (FIRST, 1536, 4096, 8192)
RECIPE = dict(
    parent_revision=REV,
    parent=SHA,
    parent_step=40000,
    batch=4,
    seed=627,
    horizon=15,
    teacher_weight=0.2,
    dropout=0.4,
    gradient_clip=40.0,
    kd_weight=0.35,
    temperature=2.0,
    kd_gate="teacher top1 equals expert",
    lr={"router": 4.0e-5, "graph": 4.0e-6, "language": 1.6e-6},
    schedule="16-step linear ramp from previous LR then cosine to 0.2 peak",
    start=[1, 33, 97, 161],
    phases=["router", "upper graph 2", "all graph", "language last 3"],
    checkpoints=list(ENDS),
    optimizer="inherited AdamW",
    memory="acquired per-scan, cost-aware sampled targets",
)


def source():
    return {
        f: sha(CODE / f)
        for f in ("continue_train.py", "teacher.py", "tour_train.py", "refit.py")
    }


def weights(path, digest):
    require(sha(path) == digest, "mismatched SHA: " + path.name)
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def lr(i, name):
    peak = RECIPE["lr"][name]
    if i <= 16:
        start = refit.schedule(40000, name)
        return start + (peak - start) * i / 16
    return peak * (0.6 + 0.4 * math.cos(math.pi * (i - 16) / (ENDS[-1] - 16)))


def phase(arm, i):
    if arm not in ("staged", "combined"):
        return 3
    return sum(i >= s for s in RECIPE["start"][1:])


def mode(model, net, idx):
    refit.set_mode(model, net, idx == 3)
    if idx == 1:
        for branch in (model.global_encoder, model.local_encoder):
            for layer in branch.encoder.x_layers[-2:]:
                layer.requires_grad_(True).train()
    if idx == 2:
        for branch in (model.global_encoder, model.local_encoder):
            branch.requires_grad_(True).train()
    require(
        not model.img_embeddings.training and not model.embeddings.training,
        "fixed inputs",
    )


def verify_parent(parent):
    rec = read(parent / "selection.json")
    require(
        rec["sha256"] == SHA and rec["step"] == 40000 and rec["branch"] == "adapt",
        "wrong parent",
    )
    require(
        sha(parent / "plan.json") == rec["plan_sha256"]
        and sha(parent / "development.json") == rec["dev_sha256"],
        "parent selection",
    )
    require(
        sha(CODE / "refit.py")
        == "d59c315e2b47f278731447270a8ba40a4d94948d31975d4b81f287e5e332d340",
        "previous trainer",
    )
    return parent / "runs/adapt/step-40000.pt"


class Trial(refit.Run):
    def __init__(self, parent, arm, resume=None):
        require(arm in ARMS, "unknown arm")
        path = verify_parent(parent)
        super().__init__("adapt")
        self.arm = arm
        self.memory = TourMemory(self.fit) if arm in ("memory", "combined") else None
        self.teacher = None
        if arm in ("kd", "combined"):
            self.teacher = gr.load_encoders(
                gr.DATA / gr.WEIGHTS, gr.ROOT / "scale/bert-config.json", "cuda"
            )
            self.head = FrozenActions(gr.DATA / gr.WEIGHTS).cuda().eval()
            require(
                not any(p.requires_grad for p in self.teacher.parameters())
                and not any(p.requires_grad for p in self.head.parameters()),
                "teacher gradient",
            )
        config = dict(arm=arm, base=self.config, recipe=RECIPE, source=source())
        if resume is None:
            super().resume(path, SHA, False)
            require(self.step == 40000, "incomplete parent")
            self.step = 0
            self.elapsed = 0.0
        else:
            path, digest = resume
            ck = weights(path, digest)
            require(
                ck["config"] == config and ck["arm"] == arm and ck["initial"] == SHA,
                "strict config required",
            )
            refit.restore_models(self.learner.ex, self.net, ck)
            self.opt.load_state_dict(ck["optimizer"])
            load_rng(self.learner, self.action_rng, ck)
            self.step = ck["step"]
            self.elapsed = ck["elapsed"]
            self.parent = digest
            require(
                ck["scheduler_step"] == self.step and self.step in ENDS,
                "scheduler state",
            )
            require(
                (ck["memory"] is not None) == (self.memory is not None),
                "memory presence",
            )
            if self.memory is not None:
                self.memory.load_state_dict(ck["memory"])
                require(self.memory.clock == self.step, "memory clock")
        self.config = config
        self.idx = -1
        require(self.parent is not None, "missing parent")
        require(
            len(self.opt.state) == sum(len(ps) for ps in self.groups.values()),
            "optimizer incomplete",
        )
        require(
            all(
                self.opt.state[p]["step"].item() == 40000 + self.step
                for p in self.groups["router"]
            ),
            "adam progress",
        )
        self.opt.zero_grad(set_to_none=True)
        self.result = Counter() if resume is None else Counter(ck["effect_totals"])

    def change_mode(self, i):
        level = phase(self.arm, i)
        if self.idx == level:
            return False
        self.idx = level
        mode(self.model, self.net, level)
        self.active_groups = {
            k: [p for p in v if p.requires_grad] for k, v in self.groups.items()
        }
        self.counts = {
            k: sum(p.numel() for p in v) for k, v in self.active_groups.items()
        }
        require(self.counts["router"] == 1864129, "architecture")
        print("stage", self.arm, i, level, self.counts, flush=True)
        return True

    def advance(self):
        i = self.step + 1
        L = self.learner
        self.opt.zero_grad(set_to_none=True)
        transition = self.change_mode(i)
        for pg in self.opt.param_groups:
            pg["lr"] = lr(i, pg["name"]) if self.counts[pg["name"]] else 0.0
        examples = draw(L.streams[(i - 1) % 2], self.fit)
        states = [batch.State(L.ex.graph_type, s, p[0], h) for s, p, h, _ in examples]
        if self.memory is not None:
            self.memory.begin(states)
        history = torch.zeros((8, 15, 16, 768), device="cuda")
        seq = [e[3] for e in examples]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text, mask = batch.text_emb.__wrapped__(self.model, seq)
        ctx = text.detach().requires_grad_(text.requires_grad)
        if self.teacher is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tctx, tmask = batch.text_emb(self.teacher, seq)
                teacher_history = torch.zeros_like(history)
        active = list(range(8))
        sums = torch.zeros(7, device="cuda")
        n = 0
        for t in range(15):
            live, photos, gold = [], [], []
            for j in active:
                s = states[j]
                if self.memory is None:
                    s.enter(L.geom[s.scan][s.v], t)
                    photos.append(L.views[s.scan + "_" + s.v])
                else:
                    photos.append(self.memory.enter(j, s, t, L.geom, L.views))
                live.append(s)
                route = examples[j][1]
                y = s.target(L.dist, route, j < 4, t)
                if self.memory is not None:
                    y = self.memory.correct(j, s, y, L.dist, route[-1], j < 4)
                gold.append(y)
            raw = L.images[photos]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = batch.features.__wrapped__(
                    self.model,
                    live,
                    raw,
                    ctx,
                    mask,
                    history,
                    active,
                    t,
                    RECIPE["dropout"],
                )
            require(not history.requires_grad, "panorama history gradients")
            logits = self.net(x)["f"].masked_fill(~x["gm"], -torch.inf)
            labels = torch.tensor(gold, device="cuda")
            ce = F.cross_entropy(logits, labels, reduction="none")
            kd = torch.zeros_like(ce)
            agrees = ce.new_zeros(())
            teacher_active = ce.new_zeros(())
            if self.teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tx = batch.features(
                        self.teacher,
                        live,
                        raw,
                        tctx,
                        tmask,
                        teacher_history,
                        active,
                        t,
                        0.0,
                    )
                    teacher_logits = self.head(tx)
                    agrees = (teacher_logits.argmax(1) == labels).sum()
                    teacher_active = (
                        (teacher_logits.argmax(1) == labels) & (x["gm"].sum(1) > 1)
                    ).sum()
                kd = kd_loss(
                    logits, teacher_logits, x["gm"], labels, RECIPE["temperature"]
                )
            aux = ce + RECIPE["kd_weight"] * kd
            nt = sum(j < 4 for j in active)
            loss = (RECIPE["teacher_weight"] * aux[:nt].sum() + aux[nt:].sum()) / 4
            with torch.no_grad():
                acts = (
                    logits
                    - torch.empty_like(logits)
                    .exponential_(generator=self.action_rng)
                    .log()
                ).argmax(1)
                sums += torch.stack(
                    [
                        loss.detach(),
                        ce.sum(),
                        (logits.argmax(1) == labels).sum(),
                        kd.sum(),
                        agrees,
                        teacher_active,
                        (labels == 0).sum(),
                    ]
                )
            loss.backward()
            n += len(active)
            keep = []
            for j, a, y in zip(active, acts.tolist(), gold, strict=True):
                if j < 4:
                    a = y
                if y and a and t < 14:
                    s = states[j]
                    s.move(s.acts[a])
                    keep.append(j)
            active = keep
            if not active:
                break
        if text.requires_grad:
            text.backward(ctx.grad)
        if transition:
            # Verify that frozen and unfrozen parameters have the expected gradient state.
            require(
                all(
                    (p.grad is not None) == p.requires_grad
                    for ps in self.groups.values()
                    for p in ps
                ),
                "gradient scope",
            )
            require(
                all(p.grad is None for p in self.model.img_embeddings.parameters()),
                "image gradient",
            )
        norm = torch.nn.utils.clip_grad_norm_(
            [p for ps in self.active_groups.values() for p in ps],
            RECIPE["gradient_clip"],
            error_if_nonfinite=True,
        )
        self.opt.step()
        self.step = i
        total, ce_sum, correct, kd_sum, agree, kd_accepted, stops = sums.tolist()
        aux_counts = {}
        row = dict(
            loss=total,
            ce=ce_sum / n,
            accuracy=correct / n,
            states=n,
            grad=float(norm),
            expert_stops=stops / n,
        )
        if self.memory is not None:
            hits = self.memory.commit()
            aux_counts.update(hits)
            row.update(hits, hit_rate=hits["mem_hits"] / hits["mem_queries"])
        if self.teacher is not None:
            row.update(
                kd=kd_sum / n, teacher_accuracy=agree / n, kd_accepted=kd_accepted
            )
            aux_counts.update(
                kd_sum=kd_sum, kd_accepted=kd_accepted, teacher_correct=agree
            )
        self.result.update(states=n, **aux_counts)
        return row

    def snapshot(self, out):
        require(self.step in ENDS and self.idx == 3, "all training phases required")
        require(
            self.teacher is None
            or (self.result["kd_sum"] > 0 and self.result["kd_accepted"] > 0),
            "no KD signal",
        )
        require(
            self.memory is None
            or (self.result["mem_hits"] > 0 and self.result["mem_corrected"] > 0),
            "no memory corrections",
        )
        for dest in (out, Path("/mnt/c"), Path("/mnt/d")):
            if dest.is_dir():
                require(
                    shutil.disk_usage(dest).free > 5 * 1024**3, "low disk: " + str(dest)
                )
        path = out / f"step-{self.step:05}.pt"
        require(not path.exists(), "immutable checkpoint")
        params = self.model.state_dict()
        ck = dict(
            config=self.config,
            branch="adapt",
            arm=self.arm,
            parent=self.parent,
            initial=SHA,
            step=self.step,
            scheduler_step=self.step,
            elapsed=self.elapsed,
            counts=self.counts,
            router=self.net.state_dict(),
            encoder={k: params[k] for k in self.names},
            optimizer=self.opt.state_dict(),
            memory=None if self.memory is None else self.memory.state_dict(),
            effect_totals=dict(self.result),
            **save_rng(self.learner, self.action_rng),
        )
        tmp = path.with_suffix(".partial")
        with tmp.open("xb") as f:
            torch.save(ck, f)
            f.flush()
            os.fsync(f.fileno())
        digest = sha(tmp)
        check = weights(tmp, digest)
        require(
            check["config"] == self.config
            and len(check["optimizer"]["state"]) == len(self.opt.state)
            and set(check["encoder"]) == set(self.names)
            and check["step"] == self.step,
            "bad readback",
        )
        if self.memory is not None:
            test = TourMemory(self.fit)
            test.load_state_dict(check["memory"])
            require(test.clock == self.step, "memory readback")
        tmp.rename(path)
        rec = dict(
            arm=self.arm,
            step=self.step,
            file=path.name,
            sha256=digest,
            bytes=path.stat().st_size,
            elapsed=self.elapsed,
            parent=self.parent,
            initial=SHA,
            effect_totals=dict(self.result),
        )
        emit(path.with_suffix(".json"), rec)
        emit(out / "latest.json", rec)
        print("saved", json.dumps(rec), flush=True)


def train(root, parent, arm, end, resume_sha):
    out = root / "runs" / arm
    out.mkdir(exist_ok=bool(resume_sha), parents=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    resume = None
    if resume_sha:
        last = read(out / "latest.json")
        require(
            last["sha256"] == resume_sha and last["step"] == ENDS[ENDS.index(end) - 1],
            "strict resume mismatch",
        )
        resume = out / last["file"], resume_sha
    else:
        require(end == FIRST, "missing resume checkpoint")
    job = Trial(parent, arm, resume)
    if resume:
        require(read(out / "config.json") == job.config, "recipe mismatch")
    else:
        emit(out / "config.json", job.config)
    start = job.step
    tick = time.monotonic()
    elapsed = job.elapsed
    last_step = start
    window = Counter()
    while job.step < end:
        window.update(job.advance())
        job.elapsed = elapsed + time.monotonic() - tick
        if job.step - start in (1, 2, 5, 10) or job.step % 20 == 0 or job.step == end:
            stats = {k: round(v / (job.step - last_step), 7) for k, v in window.items()}
            stats.update(
                step=job.step,
                arm=arm,
                lr={g["name"]: g["lr"] for g in job.opt.param_groups},
                phase=job.idx,
                elapsed=round(job.elapsed, 2),
                trainable=sum(job.counts.values()),
                sec_per_step=round((job.elapsed - elapsed) / (job.step - start), 4),
                gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
            if job.memory is not None:
                stats["hit_rate"] = window["mem_hits"] / window["mem_queries"]
            print(json.dumps(stats), flush=True)
            with (out / "train.jsonl").open("a") as f:
                print(json.dumps(stats), file=f)
            emit(out / "progress.json", stats)
            window.clear()
            last_step = job.step
    job.snapshot(out)


if __name__ == "__main__":
    require(__debug__, "assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("end", type=int, choices=ENDS)
    p.add_argument("--resume-sha")
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.79)
    train(a.root.resolve(), a.parent.resolve(), a.arm, a.end, a.resume_sha)
