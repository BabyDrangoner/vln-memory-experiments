"""Matched retraining for the post-hoc landmark-prior ablation. No change to original lock."""
from pathlib import Path
import torch
import train
from refine import OLD,BASE
from data import read,save,sha

if __name__=='__main__':
    torch.set_num_threads(1)
    dst=Path('without_prior')
    dst.mkdir()
    assert sha(OLD/'frozen.json')==BASE
    assert sha(OLD/'recipe.json')==read(OLD/'frozen.json')['recipe']
    recipe=read(OLD/'recipe.json')
    assert all(sha(k)==v for k,v in recipe['code'].items())
    assert all(sha(train.CACHE/(n+'.json'))==recipe['training'][n] for n in train.FIT)
    assert train.CFG==recipe['recipe'] and train.SEEDS==recipe['seeds']
    train.OUT=dst
    panels=[train.load(n,'train_fit') for n in train.FIT]
    X={k:torch.cat([p[0][k] for p in panels]).cuda() for k in panels[0][0]}
    y,d=[torch.cat([p[j] for p in panels]).cuda() for j in (1,2)]
    save(dst/'recipe.json',dict(base=BASE,arm='nokey',seeds=train.SEEDS,recipe=train.CFG,
                code={p.name:sha(p) for p in Path('.').glob('*.py')},git=read('revision.json')))
    identity=sha(dst/'recipe.json')
    logs={str(seed):train.train('nokey',seed,X,y,d,identity) for seed in train.SEEDS}
    save(dst/'frozen.json',dict(recipe=identity,training=logs))
    print('FROZEN',sha(dst/'frozen.json'))
