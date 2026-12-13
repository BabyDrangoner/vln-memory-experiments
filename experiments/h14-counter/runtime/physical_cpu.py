"""Small dependency surface for the train_fit collector and train_dev runner."""
from functools import lru_cache
import hashlib
import heapq
import math
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ["H14_LAB"])
DATA = Path(os.environ["MEMOIR_DATASETS"]) / "R2R"
sys.path[:0] = [str(LAB / "gate-training/kit/Memoir"), str(LAB / "scalevln")]
from nav_src.envs.r2r.iter_env import IR2RNavBatch
from utils.data import new_simulator
from expert import Expert
from planner import Pool, ReadBank


def read(path):
    return json.loads(path.read_bytes())


def hashname(scan):
    return hashlib.sha256(("warm-semantic-tours-v1|" + scan).encode()).hexdigest()


def distances(path):
    raw=read(path)
    edges={}
    for row in raw:
        if row["included"]:
            edges[row["image_id"]]={other["image_id"]:math.dist(row["pose"][3:12:4],other["pose"][3:12:4])
                for other,allowed in zip(raw,row["unobstructed"]) if allowed and other["included"]}
    result={}
    def distances_to(goal):
        if goal not in result:
            q=[(0.,goal)];best={goal:0.}
            while q:
                d,n=heapq.heappop(q)
                if d>best[n]:continue
                for c,w in edges[n].items():
                    nxt=d+w
                    if nxt<best.get(c,math.inf):
                        best[c]=nxt
                        heapq.heappush(q,(nxt,c))
            result[goal]=best
        return result[goal]
    return distances_to


@lru_cache(None)
def graph(scan):
    path = DATA / f'connectivity/{scan}_connectivity.json'
    raw = read(path)
    included = [item['included'] for item in raw]
    edges = {(item['image_id'], other['image_id']): sum((a-b)**2 for a,b in zip(item['pose'][3:12:4],other['pose'][3:12:4]))**.5
             for item in raw if item['included'] for j,other in enumerate(raw) if included[j] and item['unobstructed'][j]}
    return distances(path), edges


@lru_cache(1)
def annotations():
    return {str(r['path_id']):r for r in read(DATA/'annotations/R2R_train_enc.json')}
