"""Train the same policy on new hard examples. No change to the evaluation path."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F

import batch
import refit
import continue_train as prior
from refit import draw, emit, load_rng, read, require, save_rng, sha
from teacher import kd_loss
from tour_train import TourMemory
from fork_sampler import ForkSampler
from fork_signals import negatives, ranking, rescue
from fork_plan import (
    ARMS,
    BASE,
    ENDS,
    FIRST,
    PRIMARY,
    RECIPE,
    policy,
    verify_parent,
    verify_plan,
)


def exposure(examples, geom):
    dense = long_dense = 0
    for scan, path, _, tokens in examples:
        free = set()
        visited = set()
        total = 0
        for v in path:
            visited.add(v)
            free.update(neighbor[0] for neighbor in geom[scan][v][1])
            free.difference_update(visited)
            total += len(free)
        if total >= RECIPE["min_frontier"] * len(path):
            dense += 1
            long_dense += int(len(tokens) >= RECIPE["min_tokens"])
    return dict(dense_samples=dense, long_dense=long_dense, examples=len(examples))


class ForkTrial(prior.Trial):
    def __init__(self, folder, original, parent, arm, base, resume=None):
        verify_plan(folder, parent)
        old = verify_parent(parent)
        # Strictly restore the previous experiment first. Frozen tensors are pinned by refit.pin.
        super().__init__(original, "combined", resume=(old, BASE))
        require(
            self.step == 1536
            and self.memory.clock == 1536
            and self.config == read(old.parent / "config.json"),
            "wrong initial state",
        )
        self.arm = arm
        self.options = policy(arm, base)
        self.sampler = (
            ForkSampler(self.learner, self.fit, RECIPE["sampler_seed"])
            if self.options["dense"]
            else None
        )
        self.config = dict(
            parent_config=sha(old.parent / "config.json"),
            parent=BASE,
            arm=arm,
            base=base,
            options=self.options,
            recipe=RECIPE,
            original=self.config["base"],
            plan=sha(folder / "plan.json"),
            sampler=self.sampler.identity if self.sampler is not None else None,
            source=read(folder / "plan.json")["train_code"],
        )
        self.step = 0
        self.elapsed = 0.0
        self.result = Counter()
        self.initial = self.parent = BASE
        if resume is not None:
            path, digest = resume
            ck = prior.weights(path, digest)
            require(
                ck["config"] == self.config
                and ck["arm"] == arm
                and ck["initial"] == BASE
                and ck["branch"] == "adapt",
                "resume identity",
            )
            require(
                ck["step"] in ENDS and ck["scheduler_step"] == 1536 + ck["step"],
                "resume scheduler",
            )
            refit.restore_models(self.learner.ex, self.net, ck)
            self.opt.load_state_dict(ck["optimizer"])
            self.step = ck["step"]
            self.elapsed = ck["elapsed"]
            self.result = Counter(ck["effect_totals"])
            self.memory.load_state_dict(ck["memory"])
            require(
                (ck["fork_sampler"] is None) == (self.sampler is None),
                "sampler presence",
            )
            if self.sampler is not None:
                self.sampler.load_state_dict(ck["fork_sampler"])
            load_rng(self.learner, self.action_rng, ck)
            self.parent = digest
        self.idx = -1
        self.check_state()
        self.opt.zero_grad(set_to_none=True)
        print(
            "restored",
            arm,
            base,
            self.step,
            self.memory.clock,
            self.parent,
            self.config["sampler"],
            flush=True,
        )

    def check_state(self):
        require(self.memory.clock == 1536 + self.step, "memory clock")
        require(
            len(self.opt.state) == sum(len(ps) for ps in self.groups.values()),
            "optimizer state",
        )
        expected = {"router": {41536}, "graph": {41184, 41248}, "language": {41120}}
        for k, ps in self.groups.items():
            steps = {int(self.opt.state[p]["step"].item()) - self.step for p in ps}
            require(steps == expected[k], f"{k} Adam steps {steps}")

    def advance(self):
        i = self.step + 1
        L = self.learner
        self.opt.zero_grad(set_to_none=True)
        transition = self.change_mode(i)
        for pg in self.opt.param_groups:
            pg["lr"] = (
                prior.lr(1536 + i, pg["name"]) if self.counts[pg["name"]] else 0.0
            )
        index = (i - 1) % 2
        examples = (
            self.sampler.draw(index)
            if self.sampler is not None
            else draw(L.streams[index], self.fit)
        )
        require(
            len(examples) == 8 and all(e[0] in self.fit for e in examples), "fit batch"
        )
        counts = exposure(examples, L.geom)
        if self.options["tour"] and (i - 1) % RECIPE["tour_updates"] == 0:
            self.memory = TourMemory(self.fit)
            self.memory.clock = 1536 + i - 1
            counts["tour_resets"] = 1
        kd_weight = RECIPE["kd_weight"]
        if self.options["anneal"]:
            kd_weight *= max(0.0, 1 - i / RECIPE["anneal_steps"])
        rescued = set()
        counts.update(hard_rows=0, rescues=0, invalid_stops=0)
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
        sums = torch.zeros(8, device="cuda")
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
            aux = ce + kd_weight * kd
            pair = torch.zeros_like(ce)
            if self.options["ranking"]:
                allowed = negatives(
                    live, gold, [examples[j][1][-1] for j in active], L.dist
                )
                counts["hard_rows"] += sum(bool(x) for x in allowed)
                pair = ranking(logits, labels, allowed)
                aux = aux + RECIPE["rank_weight"] * pair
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
                        pair.sum(),
                    ]
                )
            loss.backward()
            n += len(active)
            keep = []
            for j, a, y in zip(active, acts.tolist(), gold, strict=True):
                if j < 4:
                    a = y
                elif not a and y and t < 14:
                    s = states[j]
                    goal = examples[j][1][-1]
                    counts["invalid_stops"] += int(L.dist[s.scan][s.v][goal] >= 3.0)
                    if self.options["rescue"]:
                        a, changed = rescue(s, a, y, goal, L.dist, j in rescued)
                        if changed:
                            rescued.add(j)
                            counts["rescues"] += 1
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
        total, ce_sum, correct, kd_sum, agree, kd_accepted, stops, rank_sum = (
            sums.tolist()
        )
        aux_counts = dict(counts, rank_sum=rank_sum)
        row = dict(
            loss=total,
            ce=ce_sum / n,
            accuracy=correct / n,
            states=n,
            grad=float(norm),
            expert_stops=stops / n,
            ranking=rank_sum / n,
            kd_weight=kd_weight,
            **counts,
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
        self.check_state()
        for flag, k in [
            ("ranking", "hard_rows"),
            ("rescue", "rescues"),
            ("tour", "tour_resets"),
        ]:
            require(
                (self.result[k] > 0) == self.options[flag],
                f"no effect or unexpected effect: {flag}",
            )
        require(
            self.result["examples"] == self.step * 8
            and self.result["states"] == self.result["mem_queries"],
            "counter integrity",
        )
        if self.options["dense"]:
            require(
                self.result["dense_samples"] >= 4 * self.step
                and self.result["long_dense"] >= self.step,
                "inactive stratification",
            )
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
                    shutil.disk_usage(dest).free > 6.3 * 1024**3,
                    "low disk: " + str(dest),
                )
        path = out / f"step-{self.step:05}.pt"
        require(not path.exists(), "immutable checkpoint")
        params = self.model.state_dict()
        ck = dict(
            config=self.config,
            branch="adapt",
            arm=self.arm,
            parent=self.parent,
            initial=BASE,
            step=self.step,
            scheduler_step=1536 + self.step,
            fork_sampler=None if self.sampler is None else self.sampler.state_dict(),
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
        check = prior.weights(tmp, digest)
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
            require(test.clock == 1536 + self.step, "memory readback")
        if self.sampler is not None:
            self.sampler.load_state_dict(check["fork_sampler"])
        require(
            check["effect_totals"] == dict(self.result)
            and check["scheduler_step"] == 1536 + self.step,
            "state readback",
        )
        tmp.rename(path)
        rec = dict(
            arm=self.arm,
            step=self.step,
            file=path.name,
            sha256=digest,
            bytes=path.stat().st_size,
            config_sha256=sha(out / "config.json"),
            elapsed=self.elapsed,
            parent=self.parent,
            initial=BASE,
            effect_totals=dict(self.result),
        )
        emit(path.with_suffix(".json"), rec)
        emit(out / "latest.json", rec)
        print("saved", json.dumps(rec), flush=True)


def train(root, original, parent, arm, base, end, resume_sha):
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
    job = ForkTrial(root, original, parent, arm, base, resume)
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
    p.add_argument("original", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("base", choices=PRIMARY)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("end", type=int, choices=ENDS)
    p.add_argument("--resume-sha")
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.65)
    train(
        a.root.resolve(),
        a.original.resolve(),
        a.parent.resolve(),
        a.arm,
        a.base,
        a.end,
        a.resume_sha,
    )
