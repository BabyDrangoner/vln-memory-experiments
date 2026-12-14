"""Post-hoc architecture experiment. Lock the old risk and retrain only the direction."""
import random
import numpy as np
from pathlib import Path
import torch
import torch.nn.functional as F
from direction import Direction
from train import FIT,SEEDS,load,CACHE
from data import read,save,sha

OLD=Path('../fit1/fit')
DST=Path('refit')
ARMS=['address','key','nomem','soft']
CFG=dict(epochs=16,batch=128,lr=.003,weight_decay=.04,clip=1.,soft_weight=.35,
         success_boundary_m=3.,temperature_m=1.,offset_limit=1.5)
MAIN=dict(arm='address',seed=417,weight=.15,threshold=.01)
BASE='feeb86e596a4c2fa73e63377c66c019a00d7335cf3080f4e20c23cd6d792e353'

def run(seed,arm,raw,y,soft,identity,old):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=Direction().cuda()
    path=OLD/f'off-{seed}.pt'
    assert sha(path)==old['training'][f'off-{seed}']['sha']
    base=torch.load(path,map_location='cpu',weights_only=False)
    assert base['identity']==old['recipe'] and base['arm']=='off' and base['seed']==seed
    model.base.load_state_dict(base['model'],strict=True)
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    x=model.prefix(raw)
    history=[];step=0
    decisive=(y==1)|(y==2)
    useful=decisive|(soft.abs()>.001) if arm=='soft' else decisive
    indices=useful.nonzero().flatten()
    for epoch in range(CFG['epochs']):
        total=[]
        for j in torch.randperm(len(indices),device='cuda').split(CFG['batch']):
            i=indices[j]
            opt.zero_grad(set_to_none=True)
            pred,_=model({k:t[i] for k,t in x.items()},arm)
            b=pred[:,2]-pred[:,1]
            # y==1: A alone succeeds. y==2: only B succeeds. Equal-success decisions
            # receive zero weight except in the explicit soft-boundary ablation.
            target=torch.where(decisive[i],(y[i]==2).float(),(soft[i]+1)/2)
            weight=torch.where(decisive[i],1.,CFG['soft_weight']*soft[i].abs())
            loss=(F.binary_cross_entropy_with_logits(b,target,reduction='none')*weight).sum()/weight.sum()
            loss.backward();torch.nn.utils.clip_grad_norm_(params,CFG['clip'],error_if_nonfinite=True)
            opt.step();total.append(loss.detach());step+=1
        history.append(float(torch.stack(total).mean()))
    state=DST/f'{arm}-{seed}.pt'
    torch.save(dict(arm=arm,seed=seed,step=step,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),
        identity=identity,recipe=CFG,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        random_state=random.getstate(),numpy_rng=np.random.get_state(),history=history),state)
    check=torch.load(state,map_location='cpu',weights_only=False)
    model.load_state_dict(check['model'],strict=True);opt.load_state_dict(check['optimizer'])
    assert check['step']==step and check['identity']==identity
    assert all(torch.equal(v,check['model']['base.'+k]) for k,v in base['model'].items())
    if seed==MAIN['seed'] and arm==MAIN['arm']:torch.save(check['model'],DST/'deploy.pt')
    print(seed,arm,step,history[0],history[-1],flush=True)
    return dict(sha=sha(state),loss=history,steps=step,n=len(indices),params=sum(p.numel() for p in params))

def main():
    DST.mkdir();torch.set_num_threads(1)
    assert sha(OLD/'frozen.json')==BASE
    lock=read(OLD/'frozen.json')
    assert lock['recipe']==sha(OLD/'recipe.json')
    rec=read(OLD/'recipe.json')
    assert all(sha(k)==v for k,v in rec['code'].items())
    assert all(sha(CACHE/(n+'.json'))==rec['training'][n] for n in FIT)
    data=[load(n,'train_fit') for n in FIT]
    x={k:torch.cat([p[0][k] for p in data]).cuda() for k in data[0][0]}
    y=torch.cat([p[1] for p in data]).cuda()
    ne=torch.tensor([[r['score']['ne'],b['second']['ne']] for p in data for r in p[3] for b in r['trials']],device='cuda')
    s=torch.sigmoid((CFG['success_boundary_m']-ne)/CFG['temperature_m'])
    z=s[:,1]-s[:,0]
    save(DST/'recipe.json',dict(base=BASE,recipe=CFG,code={p.name:sha(p) for p in Path('.').glob('*.py')},
        seeds=SEEDS,arms=ARMS,live=MAIN,git=read('revision.json')))
    identity=sha(DST/'recipe.json')
    logs={f'{a}-{s}':run(s,a,x,y,z,identity,lock) for s in SEEDS for a in ARMS}
    source=read(OLD/'exclusive.json')
    source['code']['direction.py']=sha('direction.py')
    source.update(**MAIN,method='Fixed outcome risk with conditional landmark direction',train_sha=identity,
                  weights_sha=sha(DST/'deploy.pt'),mode=MAIN['arm'])
    save(DST/'address.json',source)
    save(DST/'frozen.json',dict(recipe=identity,training=logs,files={p.name:sha(p) for p in DST.glob('*') if '-' not in p.name}))
    print('FROZEN',sha(DST/'frozen.json'))
if __name__=='__main__':main()
