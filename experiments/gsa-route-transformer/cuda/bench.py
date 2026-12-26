"""Train_fit profiling only. Each invocation starts from the original verified anneal snapshot."""

import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch
from profile_tools import Phases

HERE = Path(__file__).resolve().parent
PARENT_SHA = "4574cc63f99ec4187a5724fe4dcdbff200c2c30f47c5dc435fdeb3214b59b188"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


NATIVE = ("native", "faithful", "faithful-script", "faithful-kv")
OPTIMIZED = (
    "batch",
    "cache",
    "transfer",
    "dynamic",
    "policy",
    "replay",
    "script",
    "policy-script",
    "kv",
)
PADDED = ("packed", "graph", "split", "cached-graph", "cached-split", "throughput")


def checkpoint_source():
    path = Path(os.environ["A"])
    check(
        sha(path / "plan.json")
        == "7fdf78f1b827d14bc24db59b8fe14c5ba1bb7b5c1185d8e4efa0d701df03640f",
        "archive identity",
    )
    check(
        sha(path / "source.sha256")
        == "935258848e16a2857b681e47d8e7b46055a8ca3df5c9391cd7effa7e354554b9",
        "archive manifest",
    )
    for line in (path / "source.sha256").read_text().splitlines():
        h, f = line.split()
        check(sha(path / "code" / f) == h, f)
    for k, h in json.loads((HERE / "pinned.json").read_text()).items():
        check(sha(path / "code" / k) == h, k)
    return path


def restore():
    path = checkpoint_source()
    import farstop_trial
    from anchor_loss import frozen_parent
    from preserve_plan import previous, BEGIN

    check(
        Path(farstop_trial.__file__).resolve() == path / "code/farstop_trial.py",
        "unexpected trainer",
    )
    f, y, z = [Path(os.environ[k]) for k in "FYZ"]
    job = farstop_trial.FarStopTrial(
        f, y, z, "anneal", "ranking", resume=previous(f, BEGIN)
    )
    check(
        job.parent == PARENT_SHA
        and job.step == 320
        and job.memory.clock == 1856
        and job.sampler is None,
        "parent state",
    )
    job.anchor = frozen_parent(job.net)
    job.result = Counter()
    return job


def tensor_sha(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def revision():
    if (HERE / "REVISION").exists():
        rev = (HERE / "REVISION").read_text().strip()
    else:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip()
    return dict(
        revision=rev,
        files={
            p.name: sha(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in (".py", ".json", ".sh")
        },
    )


def run(args):
    import farstop_trial
    from fork_plan import RECIPE

    j = restore()
    out = args.output
    impl = farstop_trial
    step = j.advance
    if args.layout in ("faithful", "faithful-script", "faithful-kv"):
        from native_shape import faithful

        step = faithful(j, args.layout != "faithful", args.layout == "faithful-kv")
    elif args.layout != "native":
        import fast

        impl = fast
        step = fast.Rollout(j, args.layout).advance
    cfg = dict(
        **revision(),
        parent=PARENT_SHA,
        original=j.config,
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        layout=args.layout,
        mode=args.mode,
        seed=627,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        trainable=j.net.__class__.__name__,
        run_config=dict(
            parent_step=41856,
            teachers=4,
            sampled=4,
            horizon=15,
            fit_scenes=len(j.fit),
            dropout=RECIPE["dropout"],
            gradient_clip=RECIPE["gradient_clip"],
            teacher_weight=RECIPE["teacher_weight"],
            rank_weight=RECIPE["rank_weight"],
            far_weight=0.25,
            parameters=sum(p.numel() for p in j.net.parameters()),
            optimizer=type(j.opt).__name__,
        ),
        reference_plan=sha(Path(os.environ["A"]) / "plan.json"),
        reference_source=sha(Path(os.environ["A"]) / "source.sha256"),
        precision="BF16 encoder autocast, FP32 Router",
        steps=args.steps,
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )
    import restart

    start_at, prior = 0, 0.0
    if args.resume is not None:
        start_at, prior = restart.restore(j, cfg, args.resume, args.sha256)
        check(start_at < args.steps, "target already reached")
    cfg.update(start=start_at, resume=args.sha256)
    tracker = restart.Decisions(j.memory)
    out.mkdir(parents=True, exist_ok=False)
    if args.save:
        restart.budget(out)
    write(out / "identity.json", cfg)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with (out / "steps.jsonl").open("x", buffering=1) as f:
        start = time.perf_counter()
        for k in range(start_at + 1, args.steps + 1):
            phases = Phases() if args.mode == "phases" else None

            with phases.install(j, impl) if phases else nullcontext():
                tick = time.perf_counter()
                if args.mode == "kernels" and k == args.steps:
                    torch.cuda.cudart().cudaProfilerStart()
                    m = step()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                else:
                    m = step()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - tick) * 1000
            check(
                m["states"] == m["mem_queries"]
                and m["examples"] == 8
                and m["grad"] > 0
                and j.step == 320 + k
                and j.memory.clock == 1856 + k,
                "update",
            )
            row = dict(step=k, ms=ms, metrics=m, decisions=tracker.take(m["states"]))
            if phases:
                row.update(phases.report(ms))

            rows.append(row)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if k in (1, 6, 24, 100, args.steps) or k % 50 == 0:
                print(
                    args.layout,
                    k,
                    round(ms, 2),
                    m["states"],
                    round(m["loss"], 5),
                    flush=True,
                )
    elapsed = time.perf_counter() - start
    st = sum(r["metrics"]["states"] for r in rows)
    ms = sum(r["ms"] for r in rows)
    end = dict(
        steps=len(rows),
        wall_s=elapsed,
        ms_per_update=ms / len(rows),
        ms_per_state=ms / st,
        states=st,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        final_memory=j.memory.state_dict()["sha256"],
        router=tensor_sha(j.net.parameters()),
        anchor=tensor_sha(j.anchor.parameters()),
        rng=tensor_sha([j.action_rng.get_state(), torch.cuda.get_rng_state()]),
        metrics_sha=sha(out / "steps.jsonl"),
        identity_sha=sha(out / "identity.json"),
    )
    if impl is not farstop_trial and step.__self__.encoder is not None:
        enc = step.__self__.encoder
        end.update(
            online_calls=enc.calls, fallback=enc.fallback, capacities=sorted(enc.panels)
        )
        if getattr(enc, "bank", None) is not None:
            end.update(kv_reuses=enc.bank.reuses)
        for k, route in [
            ("policy", getattr(enc, "router", None)),
            ("training", step.__self__.train_graph),
        ]:
            if route is not None:
                end[k] = dict(calls=route.calls, misses=route.misses)
    if args.save:
        marker = restart.save(out, j, cfg, prior + elapsed)
        end["checkpoint_sha256"] = marker["sha256"]
    write(out / "summary.json", end)
    print("finished", end, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--layout",
        default="native",
        choices=NATIVE + OPTIMIZED + PADDED,
        help="native baseline, script for fast training, faithful-script to keep per-step gradients. Padded encoder layouts may change sampled actions.",
    )
    p.add_argument("--mode", choices=("plain", "phases", "kernels"), default="plain")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument(
        "--save", action="store_true", help="write complete state at the target"
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic algorithms for both matched trials",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    if args.deterministic:
        check(not torch.cuda.is_initialized(), "set cuBLAS workspace before CUDA init")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    check(
        (args.resume is None) == (args.sha256 is None),
        "supply both resume and its SHA-256",
    )
    check(
        args.mode == "plain" or not (args.save or args.resume),
        "diagnostic run cannot publish state",
    )
    check(__debug__ and 1 <= args.steps <= 320, "1..320 updates")
    if args.layout in PADDED:
        print("Experimental BF16 encoder padding can change trajectories.", flush=True)
    checkpoint_source()
    with (Path("/dev/shm") / f"farstop-cuda-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
