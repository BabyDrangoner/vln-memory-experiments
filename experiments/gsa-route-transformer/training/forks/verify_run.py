"""On the 4060, read and verify the saved training states. Does not run any policy."""
import json,hashlib,sys
from pathlib import Path
import torch
import numpy as np

def read(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def summary(root,parent):
    plan=read(root/'plan.json')
    target=plan['parent_sha256']
    source=parent/'runs/combined/step-01536.pt'
    assert sha(source)==target
    orig=torch.load(source,map_location="cpu",weights_only=False,mmap=True)
    def signature(ck):
        return {key: sorted((name,list(t.shape),str(t.dtype)) for name,t in ck[key].items()) for key in ['router','encoder']}
    ref=signature(orig)
    out={}
    for meta in sorted(root.glob('runs/*/step-*.json')):
        row=read(meta)
        path=meta.parent/row['file']
        assert sha(path)==row['sha256']
        ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        n=row['step']
        assert ck['config']==read(meta.parent/'config.json')
        assert row['config_sha256']==sha(meta.parent/'config.json')
        assert ck['config']['plan']==sha(root/'plan.json')
        assert ck['config']['source']==plan['train_code']
        assert ck['step']==n and ck['arm']==row['arm'] and ck['initial']==target
        assert signature(ck)==ref
        for p in ('cpu','gpu','stream','random','numpy','action_rng'):
            assert ck[p] is not None
        assert ck['scheduler_step']==ck['memory']['clock']==1536+n
        groups=ck['optimizer']['param_groups']
        steps={g['name']:sorted({int(ck['optimizer']['state'][j]['step']) for j in g['params']}) for g in groups}
        assert steps=={'router':[41536+n],'graph':[41184+n,41248+n],'language':[41120+n]}
        if n==320:
            assert ck['parent']==target
            per_stream=640 if ck['config']['options']['dense'] else 1280
            expected_rng=np.random.RandomState()
            expected_rng.set_state(orig['numpy'])
            for (pos,perm),(prior,perm0) in zip(ck['stream'],orig['stream'],strict=True):
                expected=prior+per_stream
                if expected>len(perm0):
                    expected-=len(perm0)
                    perm0=expected_rng.permutation(len(perm0)).astype(np.int32)
                assert pos==expected and np.array_equal(perm,perm0),(row['arm'],prior,expected,pos)
        assert (ck['fork_sampler'] is not None)==ck['config']['options']['dense']
        z=ck['effect_totals']
        assert z==row['effect_totals']
        out[row['arm']+'-'+str(n)]=dict(sha256=row['sha256'],optimizer_steps=steps,stream_progress=[pos for pos,_ in ck['stream']],effects=z)
        del ck
    return dict(parent=target,revision=(root/'revision.txt').read_text().strip(),signature_sha256=hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest(),checkpoints=out)

if __name__=='__main__':
    print(json.dumps(summary(*map(Path,sys.argv[1:])),indent=2))
