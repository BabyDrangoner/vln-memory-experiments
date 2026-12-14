"""Closed-loop train_dev rollouts. The scorer reads labels only after navigation."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "runs/memoir-4060-target806-20261205"
SCALE = ROOT / "scalevln"
PLAN = SCALE / "remembered-planning"
sys.path[:0] = [str(HERE/"model"), str(PLAN)]
from physical_cpu import (DATA, Expert, IR2RNavBatch, Pool, ReadBank, annotations,
                          graph, new_simulator, read)
_tour_memory = sys.modules.pop("memory", None)
sys.path.insert(0, str(HERE / "model"))
import memory as _experience
assert Path(_experience.__file__).resolve() == HERE / "model/memory.py"
from policy import Sweep, make_policy

import os
from physical_cpu import hashname

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)

def main():
    panel, out, lo, hi, drop = sys.argv[1:]
    drop=float(drop)
    path=ROOT / {"confirm":"duet-confirm/native","discovery":"menu-eval-v2/discovery/native"}[panel] / "identity.json"
    roster=Path(os.environ["MEMOIR_DATASETS"])/"R2R/tours_iVLN.json"
    identity=read(path)
    assert identity["split"] == "train_dev"
    assert panel in ("discovery","confirm") and drop==0
    data=read(roster)["train"]
    houses=sorted(identity["tours"],key=hashname)[int(lo):int(hi)]
    tours={s:[data[s][0]] for s in houses}
    assert tours
    print(panel,drop,len(tours),sum(len(g[0]) for g in tours.values()),flush=True)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    expert = Expert("cuda", SCALE / "config-h14-alone.json")
    reader = ReadBank(expert.features)
    expert.features = reader
    base = read(HERE / "model/config.json")
    files = [Path(__file__), HERE/"revision.json", HERE/"go.sh", roster,
             *(p for p in sorted((HERE/"model").iterdir()) if p.is_file()),
             PLAN/"planner.py", PLAN/"physical_cpu.py", SCALE/"expert.py", path,
             SCALE/"config-h14-alone.json", DATA/"annotations/R2R_train_enc.json",
             *(DATA/f"connectivity/{s}_connectivity.json" for s in tours)]
    for arm in [panel]:
        config = dict(base, train_feature_drop=drop, seed=0)
        expert.text.cache_clear()
        dest = Path(out)
        dest.mkdir(parents=True,exist_ok=False)
        save(dest/"identity.json",dict(split=identity["split"],panel=panel,tours=tours,model=expert.identity,config=config,
                                      sha={str(p):sha(p) for p in files},git=read(HERE/"revision.json")))
        policy = make_policy(config, expert)
        sim, sensor = [new_simulator(str(DATA/"connectivity")) for _ in range(2)]
        counts, metrics = Counter(), Counter()
        start = time.monotonic()
        with gzip.open(dest/"timeline.jsonl.gz","xt",compresslevel=2) as f, torch.inference_mode():
            for scan, groups in tours.items():
                for j, ids in enumerate(groups):
                    pool = Pool(scan, f"{scan}/{j}")
                    for ix,iid in enumerate(ids):
                        path_id, version = iid.split("_")
                        row = annotations()[path_id]
                        assert row["scan"] == scan
                        tokens = row["instr_encodings"][int(version)][:200]
                        sim.newEpisode([scan],[row["path"][0]],[row["heading"]],[0.])
                        def sense(v, view):
                            state = sim.getState()[0]
                            assert state.scanId == scan and state.location.viewpointId == v
                            sweep = Sweep(sensor, scan, v)
                            maker = SimpleNamespace(buffered_state_dict={},angle_feat_size=4,sim=sweep)
                            return sweep.attach(IR2RNavBatch.make_candidate(maker,np.zeros((36,1),np.float32),scan,v,view))
                        r = policy(expert,0,sim,pool,reader,sense,iid,tokens)
                        assert r["counts"]["head_calls"]==1
                        gt = row["path"]
                        flat = sum(r["paths"],[])
                        assert sim.getState()[0].location.viewpointId == flat[-1] == r["virtual"][-1][-1]
                        ds, edges = graph(scan)
                        length = lambda seq: sum(edges[a,b] for a,b in zip(seq,seq[1:]) if a!=b)
                        ne = ds(gt[-1])[flat[-1]]
                        success = int(ne < 3)
                        ref, meters = length(gt), length(flat)
                        item = dict(n=1,success=success,ne=ne,spl=success*ref/max(.01,meters,ref),meters=meters)
                        metrics.update(item)
                        counts.update(r["counts"])
                        f.write(json.dumps(dict(r,score_dev=item,index=ix),allow_nan=False,separators=(",",":"))+"\n")
                    f.flush()
                    print(arm,scan,j,metrics["n"],flush=True)
        n = metrics["n"]
        summary = dict(arm=arm,split=identity["split"],n=n,successes=metrics["success"],sr=100*metrics["success"]/n,
                       spl=100*metrics["spl"]/n,ne=metrics["ne"]/n,meters=metrics["meters"]/n,counts=counts,elapsed=time.monotonic()-start,
                       timeline_sha256=sha(dest/"timeline.jsonl.gz"),identity_sha256=sha(dest/"identity.json"))
        save(dest/"summary.json",summary)
        print(json.dumps(summary),flush=True)
    expert.close()
if __name__=="__main__":
    main()
