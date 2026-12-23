"""Closed-loop training-panel evaluation. -1 runs H14; 0 checks the reconstruction."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch

import collector
import env
from expert import Expert


HEADS = ("global_sap_head", "local_sap_head", "sap_fuse_linear")
CONFIG = env.ROOT / "scale/config-h14-alone.json"


def encode(model, args):
    """Unpack one observation from the standard Expert.scores interface."""
    text, tm, img, step, pos, gm, dist, visited, _, local, loc_pos, lm = args[:12]
    return encode_batch(model, text, tm, img, step, pos, gm, dist, visited, local, loc_pos, lm)


def encode_batch(model, text, tm, img, step, pos, gm, dist, visited, local, loc_pos, lm,
                 *, node_types=None):
    """Encode padded global and local tensors. Valid masks are True at real tokens.

    Both input views include STOP in column zero. GR-DUET distinguishes STOP
    (0), visited (1), prompted (2) and frontier (3). A fresh instruction graph
    has no prompted nodes. Explicit node_types can represent a prompted graph.
    """
    ge, le = model.global_encoder, model.local_encoder
    g = img + ge.gmap_step_embeddings(step) + ge.gmap_pos_embeddings(pos)
    if hasattr(ge, "node_type_embeddings"):
        if node_types is None:
            node_types = torch.where(visited.bool(), 1, 3).masked_fill(~gm.bool(), 0)
            node_types[:, 0] = 0
        g = g + ge.node_type_embeddings(node_types)
    elif node_types is not None:
        raise ValueError("This encoder does not support node types")
    bias = None
    if ge.sprel_linear is not None:
        bias = ge.sprel_linear(dist.unsqueeze(3)).squeeze(3).unsqueeze(1)
    g = ge.encoder(text, tm, g, gm, graph_sprels=bias)
    local = local + le.vp_pos_embeddings(loc_pos)
    local = le.encoder(text, tm, local, lm)
    return g, local


def compact(g, local, args):
    text, tm, _, _, pos, gm, dist, visited, keys, _, _, _, nav, obj, candidates = args
    # Expert.scores uses a single unpadded graph and places navigable views first.
    assert text.shape[0] == 1 and obj is None and len(keys[0]) == gm.shape[1]
    n = len(candidates[0])
    assert gm.all() and nav[:, :n].all() and not nav[:, n:].any()
    choices, a, d = collector.alignment(keys[0], visited[0].tolist(), candidates[0], text.device)
    assert choices[0] == 0 and candidates[0][0] is None
    # Replay the same feature quantization used to fit the student. The retained
    # H14 heads use the unquantized encoder outputs below.
    x = dict(g=g[:, choices], l=local[:, :n], p=pos[:, choices],
             dist=dist[:, choices][:, :, choices], text=text)
    x = {name: value.half().float() for name, value in x.items()}
    x.update(gm=gm[:, choices], lm=nav[:, :n], tm=tm, a=a[None], d=d[None])
    return choices, x


@contextmanager
def intercept(model, net, stage):
    """Block a transferred head before execution, including accidental side calls."""
    assert stage in (-1, 0, 1, 2, 3) and (net is None) == (stage <= 0)
    encoders_only = getattr(model, "encoders_only", False)
    if encoders_only and (stage != 3 or any(hasattr(model, name) for name in HEADS)):
        raise ValueError("The GR-DUET encoders require the full Route Transformer policy")
    original = model.forward_navigation_per_step
    had_override = "forward_navigation_per_step" in vars(model)
    calls = dict.fromkeys(HEADS, 0)
    info = dict(head_calls=calls, route_calls=0, parity_steps=0, max_logit_error=0.)
    hooks = []

    def count(name, index):
        def guard(module, inputs):
            calls[name] += 1
            if stage > index:
                raise RuntimeError(f"Stage {stage} called transferred H14 head {name}")
        return guard

    def forward(*args):
        g, local = encode(model, args)
        choices, x = compact(g, local, args)
        if stage > 0:
            out = net(x, stage)
            info["route_calls"] += 1
        if stage == 3:
            action = out["f"]
        else:
            w = model.sap_fuse_linear(torch.cat([g[:, 0], local[:, 0]], dim=1)).sigmoid()
            gs = model.global_sap_head(g).squeeze(-1)[:, choices] if stage == 0 else out["g"]
            ls = (model.local_sap_head(local).squeeze(-1)[:, :x["l"].shape[1]]
                  if stage < 2 else out["l"])
            assert gs.shape == x["gm"].shape and ls.shape == x["lm"].shape
            # A direct frontier (including STOP) reads one local action. For a
            # remote frontier, sum the weighted bearings to all visited neighbors.
            action = w * gs + torch.bmm(x["a"].float(), ((1 - w) * ls).unsqueeze(-1)).squeeze(-1)
        if action.shape != x["gm"].shape or not torch.isfinite(action).all():
            raise ValueError("Invalid action logits")
        fused = g.new_full(g.shape[:2], -float("inf"))
        fused[:, choices] = action
        if stage == 0:
            ref = original(*args)
            torch.testing.assert_close(g, ref["gmap_embeds"], atol=0., rtol=0.)
            torch.testing.assert_close(local, ref["vp_embeds"], atol=0., rtol=0.)
            target = ref["fused_logits"]
            torch.testing.assert_close(fused, target, atol=1e-4, rtol=0.)
            assert torch.equal(fused.argmax(-1), target.argmax(-1))
            err = (action - target[:, choices]).abs().max().item()
            info["max_logit_error"] = max(info["max_logit_error"], err)
            info["parity_steps"] += 1
        return {"fused_logits": fused}

    try:
        if not encoders_only:
            for i, name in enumerate(HEADS):
                hooks.append(getattr(model, name).register_forward_pre_hook(count(name, i)))
        if stage >= 0:
            model.forward_navigation_per_step = forward
        yield info
    finally:
        for hook in hooks:
            hook.remove()
        if stage >= 0:
            if had_override:
                model.forward_navigation_per_step = original
            else:
                del model.forward_navigation_per_step


def evaluate(expert, net, stage, split, limit, output, checkpoint):
    name = f"stage{stage}-{split}"
    n = sum(len(ids) for _, ids in env.panel(split, limit))
    started = 0
    expert.text.cache_clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    def progress(done):
        data = dict(stage=stage, split=split, completed=done, total=n,
                    seconds=time.monotonic() - start, **info)
        tmp = output / "progress.tmp"
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(output / "progress.json")
        print(name, f"{done}/{n}", round(data["seconds"], 2), "seconds", info["head_calls"], flush=True)

    def begin(iid, scan):
        nonlocal started
        if started in (0, 5) or started % 50 == 0:
            progress(started)
        started += 1

    with intercept(expert.model, net, stage) as info:
        rows = env.run_panel(expert, split, limit, begin)
    torch.cuda.synchronize()
    stats = collector.metrics(rows)
    q = stats["queries"]
    assert n == stats["n"] == started
    assert info["head_calls"] == {k: (0 if stage > i else (2 if stage == 0 else 1) * q)
                                  for i, k in enumerate(HEADS)}
    assert info["route_calls"] == (q if stage > 0 else 0)
    assert info["parity_steps"] == (q if stage == 0 else 0)
    result = dict(stage=stage, split=split, limit=limit, checkpoint_sha256=checkpoint,
                  seconds=time.monotonic() - start, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  **stats, **info)
    collector.save(output / (name + ".json"), dict(**result, rows=rows))
    progress(n)
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Evaluation requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stages", type=int, choices=[-1, 0, 1, 2, 3], nargs="+", default=[1, 2, 3])
    parser.add_argument("--panels", choices=["discovery", "confirm"], nargs="+", default=["discovery", "confirm"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    src = env.ROOT / "src"
    files = [src / name for name in ("collector.py", "env.py", "roster.json", "evaluate.py")]
    if max(args.stages) > 0:
        files.append(src / "model.py")
    files.extend([CONFIG, env.ROOT / "scale/planner.py"])
    expert = Expert("cuda", CONFIG)
    try:
        expert.model.requires_grad_(False)
        collector.save(args.output / "identity.json",
                       dict(h14=expert.identity, pytorch=torch.__version__, stages=args.stages,
                            panels=args.panels, limit=args.limit, native_stop=True,
                            sources={str(f.relative_to(env.ROOT)): collector.sha(f) for f in files}))
        for stage in args.stages:
            net = digest = None
            if stage > 0:
                from model import Router
                path = args.train / f"stage{stage}.pt"
                digest = collector.sha(path)
                state = torch.load(path, map_location="cpu", weights_only=False)
                if "stage" in state and int(state["stage"]) != stage:
                    raise ValueError(f"Unexpected stage in {path}")
                net = Router()
                net.load_state_dict(state["model"], strict=True)
                net.eval().requires_grad_(False).to(expert.device)
                del state
            for split in args.panels:
                evaluate(expert, net, stage, split, args.limit, args.output, digest)
    finally:
        expert.close()


if __name__ == "__main__":
    main()
