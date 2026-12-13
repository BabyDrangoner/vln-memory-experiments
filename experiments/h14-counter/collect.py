"""Independent train_dev rollouts with frozen policy, actuator and cache ablations."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["H14_LAB"])
SCALE = ROOT / "scalevln"
PLAN = SCALE / "remembered-planning"
sys.path[:0] = [str(HERE/"core"), str(PLAN)]
from physical_cpu import (DATA, Expert, IR2RNavBatch, Pool, ReadBank, annotations,
                          graph, new_simulator, read)
from policy import Sweep, make_policy

from physical_cpu import hashname

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)

def main():
    panel, out, lo, hi, drop = sys.argv[1:]
    drop=float(drop)
    path=ROOT / {"fit":"semantic/train_fit","confirm":"duet-confirm/native","discovery":"menu-eval-v2/discovery/native"}[panel] / "identity.json"
    roster=Path(os.environ["MEMOIR_DATASETS"])/"R2R/tours_iVLN.json"
    identity=read(path)
    assert identity["split"]==("train_fit" if panel=="fit" else "train_dev")
    assert (panel=="fit" and 0<=drop<1) or (panel in ("discovery","confirm") and drop==0)
    data=read(roster)["train"]
    houses=sorted(identity["tours"],key=hashname)[int(lo):int(hi)]
    tours={s:[data[s][0]] for s in houses}
    assert tours
    print(panel,drop,len(tours),sum(len(g[0]) for g in tours.values()),flush=True)
    class Sensor(ReadBank):
        def acquire(self, sim, scan, vp):
            raw=super().acquire(sim,scan,vp)
            if drop:
                # Static visual channel dropout for hard-example generation, scoped to observed images.
                seed=int(hashlib.sha256((scan+vp+"-hard-13").encode()).hexdigest()[:16],16)
                mask=(np.random.default_rng(seed).random(raw.shape[1])>=drop).astype(np.float32)/(1.-drop)
                raw=raw*mask
                raw.setflags(write=False)
            return raw
    torch.manual_seed(0)
    torch.set_num_threads(1)
    expert = Expert("cuda", SCALE / "config-h14-alone.json")
    reader = Sensor(expert.features)
    expert.features = reader
    base = read(HERE / "core/config.json")

    files = [Path(__file__), HERE/"core/signals.py", HERE/"core/goal.py", HERE/"core/head.pt", roster, HERE/"core/policy.py", HERE/"core/config.json", PLAN/"planner.py", path,
             SCALE/"config-h14-alone.json", DATA/"annotations/R2R_train_enc.json",
             *(DATA/f"connectivity/{s}_connectivity.json" for s in tours)]
    files.extend([HERE/"core/forks.py",HERE/"revision.json"])
    files.extend(p for p in (HERE/"core").glob("*") if p.is_file())
    for arm in [panel]:
        config = dict(base, train_feature_drop=drop, seed=0, max_forks=2, trigger_gap=4.)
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
                        forks=[]
                        native=policy(expert,0,sim,pool,reader,sense,iid,tokens,collect=forks)
                        assert sim.getState()[0].location.viewpointId==native['paths'][-1][-1]
                        trials=[]
                        for snap in forks:
                            branch=snap['pool']
                            assert branch.clock==snap['clock'] and branch is not pool and branch.pose_lru is not pool.pose_lru
                            sim.newEpisode([scan],[snap['physical']],[snap['heading']],[snap['elevation']])
                            assert sim.getState()[0].viewIndex==snap['physical_view']
                            alt=policy(expert,1,sim,branch,reader,sense,iid,tokens,resume=snap)
                            assert sim.getState()[0].location.viewpointId==alt['paths'][-1][-1]
                            t=snap['t']
                            assert native['evidence'][:t+1]==alt['evidence'][:t+1]
                            trials.append(dict(fork={k:snap[k] for k in ('a','b','origin','t','first_path','second_path','clock')},second=alt))
                        # Only the evaluator has labels. Both rollouts are fully committed first.
                        gt=row['path']
                        ds,edges=graph(scan)
                        length=lambda seq:sum(edges[a,b] for a,b in zip(seq,seq[1:]) if a!=b)
                        def score(r):
                            flat=sum(r['paths'],[])
                            assert r['virtual'][-1][-1]==flat[-1] and flat[0]==gt[0]
                            meters=length(flat);ref=length(gt);d=ds(gt[-1])[flat[-1]]
                            hit=int(d<3)
                            return dict(n=1,success=hit,ne=d,spl=hit*ref/max(.01,meters,ref),meters=meters)
                        native['score_dev']=score(native)
                        metrics.update(native['score_dev'])
                        counts.update(native['counts'])
                        for trial in trials:
                            alt=trial['second']
                            alt['score_dev']=score(alt)
                            counts['pairs']+=1
                            delta=alt['score_dev']['success']-native['score_dev']['success']
                            counts['rescued_pairs']+=delta==1;counts['hurt_pairs']+=delta==-1
                        f.write(json.dumps(dict(native=native,trials=trials,index=ix,words=len(tokens)),separators=(",",":"),allow_nan=False)+"\n")
                    f.flush()
                    print(arm,scan,metrics["n"],counts["pairs"],counts["rescued_pairs"],counts["hurt_pairs"],flush=True)
        n = metrics["n"]
        summary = dict(arm=arm,split=identity["split"],n=n,successes=metrics["success"],sr=100*metrics["success"]/n,
                       spl=100*metrics["spl"]/n,meters=metrics["meters"]/n,counts=counts,elapsed=time.monotonic()-start,
                       timeline_sha256=sha(dest/"timeline.jsonl.gz"),identity_sha256=sha(dest/"identity.json"))

        save(dest/"summary.json",summary)
        print(json.dumps(summary),flush=True)
    expert.close()
if __name__=="__main__":
    main()
