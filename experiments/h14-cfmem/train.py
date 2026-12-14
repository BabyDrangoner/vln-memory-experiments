"""Train all arms on train_fit only. Fixed seed, policy and thresholds for deployment."""
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from value import Value
from data import read,save,sha

CACHE=Path('../prep1/features')
LAND=Path.home()/'runs/h14-landmark-20261213/fit2/fit'
OUT=Path('fit')
FIT=['clean','hard','mid','natural','more']
ARMS=['exclusive','off','all','unlinked']
SEEDS=[417,418,419]
CFG=dict(epochs=16,batch=64,lr=.0025,weight_decay=.04,flip_weight=1.5,
         spl_weight=1.25,conditional_weight=.12,beta=.2,clip=1.)
LIVE=dict(threshold=.01,weight=.15,seed=417,arm='exclusive')
def load(name,split):
    idx=read(CACHE/(name+'.json'))
    assert idx['split']==split
    x=CACHE/(name+'.pt');y=CACHE/(name+'-labels.json')
    assert sha(x)==idx['inputs'] and sha(y)==idx['labels']
    rows=read(y)
    X=torch.load(x,map_location='cpu',weights_only=True)
    pairs=[(r['score'],b['second']) for r in rows for b in r['trials']]
    assert [b['j'] for r in rows for b in r['trials']]==list(range(len(pairs)))
    assert all(len(v)==len(pairs) for v in X.values())
    Y=torch.tensor([a['success']+2*b['success'] for a,b in pairs])
    D=torch.tensor([b['spl']-a['spl'] for a,b in pairs],dtype=torch.float32)
    return X,Y,D,rows

def train(arm,seed,X,y,d,identity):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=Value().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    w=torch.tensor([1.,CFG['flip_weight'],CFG['flip_weight'],1.],device='cuda')
    step=0;history=[]
    for ep in range(CFG['epochs']):
        losses=[]
        for idx in torch.randperm(len(y),device='cuda').split(CFG['batch']):
            opt.zero_grad(set_to_none=True)
            pred,delta=model({k:v[idx] for k,v in X.items()},arm)
            labels=y[idx]
            cls=F.cross_entropy(pred,labels,weight=w)
            diff=F.smooth_l1_loss(delta,d[idx],beta=CFG['beta'])
            decisive=((labels==1)|(labels==2)).float()
            pair=F.binary_cross_entropy_with_logits(pred[:,2]-pred[:,1],(labels==2).float(),reduction='none')
            rank=(pair*decisive).sum()/decisive.sum().clamp(min=1)
            loss=cls+CFG['spl_weight']*diff+CFG['conditional_weight']*rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['clip'],error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack([loss,cls,diff,rank]).detach());step+=1
        history.append(torch.stack(losses).mean(0).tolist())
    path=OUT/f'{arm}-{seed}.pt'
    torch.save(dict(arm=arm,seed=seed,recipe=CFG,identity=identity,step=step,epoch=ep+1,
        model=model.state_dict(),optimizer=opt.state_dict(),numpy_rng=np.random.get_state(),
        random_state=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        history=history),path)
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['identity']==identity and state['step']==step==896
    model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer'])
    print(arm,seed,'loss',history[0][0],history[-1][0],flush=True)
    if arm==LIVE['arm'] and seed==LIVE['seed']:
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},OUT/'deploy.pt')
    return dict(sha=sha(path),step=step,history=history,parameters=sum(p.numel() for p in model.parameters()))

def main():
    torch.set_num_threads(1)
    OUT.mkdir()
    base=read(CACHE/'manifest.json')
    assert base['train']==FIT
    assert all(sha(k)==v for k,v in base['code'].items() if k in ('paired.py','data.py','evidence.py','cross.py'))
    data=[load(name,'train_fit') for name in FIT]
    X={k:torch.cat([p[0][k] for p in data]).cuda() for k in data[0][0]}
    y,d=[torch.cat([p[j] for p in data]).cuda() for j in (1,2)]
    assert len(y)==3551
    save(OUT/'recipe.json',dict(assets=base,training={name:sha(CACHE/(name+'.json')) for name in FIT},
        code={x.name:sha(x) for x in Path('.').glob('*.py')},go=sha('go.sh'),
        labels=torch.bincount(y).tolist(),arms=ARMS,seeds=SEEDS,recipe=CFG,live=LIVE,
        grid=[0.,.01,.025,.05,.075,.1,.15,.2,.3,.4,.55],criteria=['mean_success','mean_spl','higher_threshold']))
    identity=sha(OUT/'recipe.json')
    logs={}
    for seed in SEEDS:
        for arm in ARMS:
            logs[f'{arm}-{seed}']=train(arm,seed,X,y,d,identity)
    src=read(LAND/'memory.json')
    assert sha(LAND/'deploy.pt')==base['teacher']==src['weights_sha']
    assert all(sha(k)==v for k,v in src['code'].items())
    conf=dict(**LIVE,method='Memoir evidence conditioned paired H14 previews',train_sha=identity,
        weights_sha=sha(OUT/'deploy.pt'),teacher=base['teacher'],world_sha=src['world_sha'],
        assets=src['assets'],code={k:sha(k) for k in ('value.py','paired.py','evidence.py','cross.py','memory.py')})
    for mode in ['exclusive','shuffle']:
        save(OUT/(mode+'.json'),dict(**conf,mode=mode))
    save(OUT/'frozen.json',dict(recipe=identity,training=logs,files={k.name:sha(k) for k in OUT.glob('*') if '-' not in k.name}))
    print('FROZEN',sha(OUT/'frozen.json'))
if __name__=='__main__':main()
