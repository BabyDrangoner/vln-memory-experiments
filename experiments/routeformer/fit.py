"""Fit a two-route decoder on frozen H14 prefixes. No simulator, holdout data or teacher at fit time."""
import argparse
import copy
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from route import RouteFormer, collate


HERE = Path(__file__).resolve().parent
TRAIN = ("clean", "hard", "mid", "natural", "more")
EXPECTED = dict(clean=(449,528), hard=(714,1072), mid=(324,361), natural=(709,820),
                more=(521,770), discovery=(411,438), confirm=(552,587))
MODES = ("full", "no_memory", "no_relation")
TERMS = ("loss", "sr", "spl", "utility", "rank", "diff", "prior_kl")
RULE = "first B utility strictly greater than A; maximize discovery successes, SPL, then fewer switches and earlier epoch"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def save(path, state):
    with path.open("xb") as f:
        torch.save(state, f)


def read_panel(data, name, seen):
    path = data / (name + ".pt")
    src = torch.load(path, weights_only=True, map_location="cpu")
    split = "train_fit" if name in TRAIN else "train_dev"
    if src["split"] != split:
        raise ValueError(f"{name}: expected {split}")
    base, rows = src["baseline"], src["rows"]
    assert (len(base), len(rows)) == EXPECTED[name]
    assert not seen["iid"].intersection(base)
    scenes = set(r["scan"] for r in rows)
    assert not seen["scan"].intersection(scenes)
    seen["iid"].update(base)
    seen["scan"].update(scenes)
    times = {}
    for r in rows:
        iid = r["iid"]
        assert 0 <= r["t"] < 14 and r["t"] > times.get(iid, -1)
        times[iid] = r["t"]
        y = r["label"].float()
        assert y.shape == (2, 2) and torch.isfinite(y).all()
        assert (y >= 0).all() and (y[:, 1] <= y[:, 0]+1e-6).all()
        assert ((y[:, 0] == 0) | (y[:, 0] == 1)).all()
        torch.testing.assert_close(y[0], torch.as_tensor(base[iid]).float(), atol=1e-6, rtol=0)
        assert r["x"]["prior"].shape == (2,)
    return rows, base


def batch(rows, device):
    # Neither target labels nor acquisition outcomes are forwarded to RouteFormer.
    x = collate([r["x"] for r in rows], device)
    y = torch.stack([r["label"] for r in rows]).to(device=device, dtype=torch.float32)
    return x, y


def objective(out, x, y, c):
    success, spl = y.unbind(2)
    unequal = (success[:, 0] != success[:, 1]).float()
    weight = 1. + (c["discordant_weight"]-1.) * unequal
    def avg(v):
        return (weight*v).sum()/weight.sum()
    logits = out["sr"].float()
    sr = avg(F.binary_cross_entropy_with_logits(logits, success, reduction="none").mean(1))
    eff = avg(F.smooth_l1_loss(out["spl"].float(), spl, reduction="none", beta=c["beta"]).mean(1))
    target = success + c["lambda_spl"] * spl
    util = avg(F.smooth_l1_loss(out["utility"].float().diff(dim=1).flatten(),
                                target.diff(dim=1).flatten(), beta=c["beta"], reduction="none"))
    rank = F.binary_cross_entropy_with_logits(logits[:,1]-logits[:,0], success[:,1], reduction="none")
    rank = (rank * unequal).sum()/unequal.sum().clamp_min(1)
    diff = avg(F.binary_cross_entropy_with_logits(out["diff"].float().reshape(-1), unequal, reduction="none"))
    kl = F.kl_div(logits.log_softmax(-1), x["prior"].float().softmax(-1), reduction="none").sum(1)
    prior = (kl * (1.-unequal)).sum()/(1.-unequal).sum().clamp_min(1)
    losses = torch.stack([sr, eff, util, rank, diff, prior])
    return (losses * losses.new_tensor(c["coeff"])).sum(), losses.detach()


def replay(rows, base, utils, detail=False):
    """Only the first alternate continuation can be scored from a frozen prefix."""
    assert len(rows) == len(utils)
    used = set()
    rescued = lost = 0
    cases = []
    scores = {iid: (int(v[0]), float(v[1])) for iid,v in base.items()}
    for r, (a, b) in zip(rows, utils):
        assert math.isfinite(a) and math.isfinite(b)
        iid = r["iid"]
        if iid in used or b <= a:
            continue
        used.add(iid)
        old = scores[iid]
        y = r["label"][1]
        scores[iid] = int(y[0]), float(y[1])
        change = scores[iid][0] - old[0]
        rescued += int(change > 0)
        lost += int(change < 0)
        if detail:
            cases.append(dict(iid=iid, t=r["t"], utility=[a,b], delta_success=change, delta_spl=scores[iid][1]-old[1]))
    n = len(scores)
    hits = sum(s[0] for s in scores.values())
    assert hits == sum(int(v[0]) for v in base.values()) + rescued - lost
    result = dict(n=n, successes=hits, sr=100*hits/n, spl=100*sum(s[1] for s in scores.values())/n,
                  switches=len(used), rescued=rescued, lost=lost, net=rescued-lost, pairs=len(rows))
    if detail:
        result["cases"] = cases
    return result


@torch.inference_mode()
def evaluate(net, rows, base, batches, mode="full", detail=False):
    net.eval()
    values = torch.cat([net(x, mode=mode)["utility"] for x in batches])
    return replay(rows, base, values.tolist(), detail)


def criterion(row):
    d = row["discovery"]
    return d["successes"], d["spl"], -d["switches"], -row["epoch"]


def state(net, opt, history, identity, step):
    n = np.random.get_state()
    return dict(format=1, command=list(sys.argv), epoch=len(history), step=step, history=copy.deepcopy(history), provenance=identity,
                model=copy.deepcopy(net.state_dict()), optimizer=copy.deepcopy(opt.state_dict()),
                python_rng=random.getstate(), numpy_rng=(n[0],n[1].tolist(),*n[2:]),
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if identity["device"]=="cuda" else [])


def restore(st, net, opt, identity):
    if st["provenance"] != identity or st["format"] != 1:
        raise ValueError("checkpoint code, training data, runtime or configuration changed")
    assert 1 <= st["epoch"] == len(st["history"]) <= identity["recipe"]["epochs"]
    assert st["step"] == st["epoch"] * math.ceil(3551 / identity["recipe"]["batch"])
    net.load_state_dict(st["model"], strict=True)
    # Keep the selected state immutable if the continuation never beats its score.
    opt.load_state_dict(copy.deepcopy(st["optimizer"]))
    random.setstate(st["python_rng"])
    n = st["numpy_rng"]
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    torch.set_rng_state(st["cpu_rng"])
    if identity["device"] == "cuda":
        assert len(st["cuda_rng"]) == torch.cuda.device_count()
        torch.cuda.set_rng_state_all(st["cuda_rng"])


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.00018)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    a = parser.parse_args()
    if bool(a.resume) != bool(a.resume_sha256) or (a.resume and sha(a.resume) != a.resume_sha256):
        parser.error("strict resume requires a matching --resume and --resume-sha256")
    assert a.epochs>0 and a.batch>0 and 0<a.lr<1
    device, out = a.device, a.out
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    if device == "cuda":
        assert torch.cuda.is_available()
        torch.cuda.manual_seed_all(a.seed)
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr, weight_decay=.04,
               beta=.15, discordant_weight=2.5, lambda_spl=.15, clip=1.,
               terms=TERMS[1:], coeff=[1.,.65,.4,.25,.25,.2])
    cfg["terms"] = list(cfg["terms"])
    source = [HERE/"fit.py", HERE/"route.py"]
    source += [HERE/k for k in ("revision.json","go.sh","features.py","prepare.py") if (HERE/k).is_file()]
    identity = dict(recipe=cfg, code={p.name:sha(p) for p in source}, train=list(TRAIN),
                    assets={k:sha(a.data/(k+".pt")) for k in (*TRAIN,"discovery")},
                    selection_rule=RULE, python=platform.python_version(), torch=str(torch.__version__),
                    device=device, gpu=torch.cuda.get_device_name() if device=="cuda" else None)
    if (HERE/"revision.json").exists():
        identity["revision"] = json.loads((HERE/"revision.json").read_bytes())
    seen = {"scan":set(), "iid":set()}
    records = [read_panel(a.data, k, seen)[0] for k in TRAIN]
    fit = [r for rows in records for r in rows]
    dev, base = read_panel(a.data, "discovery", seen)
    hist = torch.stack([r["label"][:,0] for r in fit]).long()
    counts = torch.bincount(hist[:,0] + 2*hist[:,1], minlength=4).tolist()
    assert counts[1:3] == [243,166]
    net = RouteFormer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    manifest = dict(provenance=identity, command=sys.argv, parameters=sum(p.numel() for p in net.parameters()),
                    count_neither_a_b_both=counts, fit_pairs=len(fit))
    write(out/"manifest.json",manifest)
    print("fit", len(fit), "classes",counts, "parameters",manifest["parameters"], flush=True)
    def split(rows):
        return [batch(rows[i:i+a.batch], device)[0] for i in range(0,len(rows),a.batch)]
    dev_batches = split(dev)
    best = None
    history, step = [], 0
    if a.resume:
        best = torch.load(a.resume, weights_only=True, map_location="cpu")
        restore(best, net, opt, identity)
        history, step = copy.deepcopy(best["history"]), best["step"]
    for ep in range(len(history)+1,a.epochs+1):
        start = time.monotonic()
        net.train()
        totals = []
        order = torch.randperm(len(fit)).tolist()
        for j in range(0,len(fit),a.batch):
            ix = order[j:j+a.batch]
            x,y = batch([fit[k] for k in ix],device)
            opt.zero_grad(set_to_none=True)
            pred = net(x, mode="full")
            loss, parts = objective(pred,x,y,cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
            opt.step()
            totals.append(torch.cat([loss.detach().view(1),parts])*len(ix))
            step+=1
        losses = dict(zip(TERMS,(torch.stack(totals).sum(0)/len(fit)).tolist()))
        metrics = evaluate(net,dev,base,dev_batches)
        row = dict(epoch=ep, step=step, losses=losses, discovery=metrics, seconds=time.monotonic()-start)
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        if best is None or criterion(row)>criterion(best["history"][-1]):
            best = state(net,opt,history,identity,step)
    write(out/"history.json",history)
    save(out/"state.pt",best)
    check = torch.load(out/"state.pt",map_location="cpu",weights_only=True)
    for k in ("step","history","python_rng","numpy_rng","command"):
        assert best[k]==check[k]
    assert torch.equal(best["cpu_rng"],check["cpu_rng"])
    assert all(torch.equal(a,b) for a,b in zip(best["cuda_rng"],check["cuda_rng"]))
    assert best["optimizer"]["param_groups"]==check["optimizer"]["param_groups"]
    for k,v in best["model"].items():
        assert torch.equal(check["model"][k],v.cpu())
    for key, buf in best["optimizer"]["state"].items():
        for field,v in buf.items():
            assert torch.equal(check["optimizer"]["state"][key][field],v.cpu())
    restore(check,net,opt,identity)
    save(out/"deploy.pt",{k:v.cpu() for k,v in net.state_dict().items()})
    net.load_state_dict(torch.load(out/"deploy.pt",map_location="cpu",weights_only=True),strict=True)
    selected = dict(epoch=check["epoch"], step=check["step"], criterion=RULE,
                    discovery=check["history"][-1]["discovery"], weights_sha256=sha(out/"deploy.pt"),
                    state_sha256=sha(out/"state.pt"), manifest_sha256=sha(out/"manifest.json"),
                    history_sha256=sha(out/"history.json"))
    write(out/"selection.json",selected)
    print("frozen", selected, flush=True)
    # Only after freezing the checkpoint do we open the second development panel.
    result = dict(selection_sha256=sha(out/"selection.json"), confirm_sha256=sha(a.data/"confirm.pt"),
                  protocol="fixed native prefix, first switch only, no cross-instruction feedback")
    for name in ("discovery","confirm"):
        rows,ref,batches = (dev,base,dev_batches) if name=="discovery" else (*read_panel(a.data,name,seen),None)
        if batches is None:
            batches=split(rows)
        stats = {"native":replay(rows,ref,[(0,0)]*len(rows))}
        for mode in MODES:
            stats[mode] = evaluate(net,rows,ref,batches,mode,detail=True)
        if name=="discovery":
            assert all(stats["full"][k]==v for k,v in selected["discovery"].items())
        result[name]=stats
        print(name,{m:(d["successes"],d["spl"],d["switches"]) for m,d in stats.items()},flush=True)
    if device=="cuda":
        result["peak_reserved_mib"]=torch.cuda.max_memory_reserved()/2**20
    write(out/"replay.json",result)
    write(out/"checksums.json",{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})


if __name__=="__main__":
    main()
