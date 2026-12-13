"""One frozen training recipe per encoder. No formal scores or validation-based gradient updates."""
import sys,random,platform
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from paired import ForkNet,tensors
from data import panel,read,sha,save

SEED=417
KINDS=['paired','independent','root']
GRID=[0.,.01,.025,.05,.075,.1,.15,.2,.3,.4,.55]
WEIGHT=.15
RECIPE=dict(seed=SEED,epoch=26,batch=64,lr=.0025,weight_decay=.04,flip_weight=3.,
            spl_weight=1.25,conditional_weight=.3,beta=.2,clip=1.)

def prepare(rows,device):
    xs=[];y=[];diff=[]
    for r in rows:
        for item in r['items']:
            xs.append(item['inputs'])
            y.append(r['score']['success']+2*item['score']['success'])
            diff.append(item['score']['spl']-r['score']['spl'])
    return tensors(xs,device),torch.tensor(y,device=device),torch.tensor(diff,device=device,dtype=torch.float32)

def fit(kind,folder,batch,identity,device):
    cfg=RECIPE
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    net=ForkNet(kind).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    X,y,d=batch
    losses=[];step=0
    w=torch.tensor([1.,cfg['flip_weight'],cfg['flip_weight'],1.],device=device)
    for epoch in range(cfg['epoch']):
        acc=[]
        for ix in torch.randperm(len(y),device=device).split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            pred,delta=net(*(x[ix] for x in X))
            labels=y[ix]
            cls=F.cross_entropy(pred,labels,weight=w)
            diff=F.smooth_l1_loss(delta,d[ix],beta=cfg['beta'])
            decisive=((labels==1)|(labels==2)).float()
            pair=F.binary_cross_entropy_with_logits(pred[:,2]-pred[:,1],(labels==2).float(),reduction='none')
            rank=(pair*decisive).sum()/decisive.sum().clamp(min=1)
            loss=cls+cfg['spl_weight']*diff+cfg['conditional_weight']*rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
            opt.step()
            acc.append(torch.stack([loss,cls,diff,rank]).detach());step+=1
        losses.append(torch.stack(acc).mean(0).tolist())
    folder.mkdir()
    state=dict(kind=kind,epoch=epoch+1,step=step,recipe=cfg,identity=identity,
               model=net.state_dict(),optimizer=opt.state_dict(),numpy_rng=np.random.get_state(),
               random_state=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
    torch.save(state,folder/'state.pt')
    torch.save({k:v.cpu() for k,v in net.state_dict().items()},folder/'branch.pt')
    # Strict readback of the trusted checkpoint written by this process.
    stored=torch.load(folder/'state.pt',map_location=device,weights_only=False)
    assert stored['step']==step and stored['identity']==identity
    net.load_state_dict(stored['model'],strict=True);opt.load_state_dict(stored['optimizer'])
    save(folder/'log.json',dict(config=cfg,training=identity,n_parameters=sum(p.numel() for p in net.parameters()),
        state_sha=sha(folder/'state.pt'),weights_sha=sha(folder/'branch.pt'),
        fields=['loss','four_way_ce','spl_huber','conditional_bce'],epochs=losses))
    return net.cpu().eval()

@torch.no_grad()
def predict(net,rows):
    x,y,d=prepare(rows,'cpu')
    pred,delta=net(*x)
    p=pred.softmax(1)
    s=p[:,2].double()-p[:,1].double()+WEIGHT*delta.double()
    return s.tolist()

def replay(rows,scores,threshold,detail=False):
    ii=iter(scores);traces=[]
    successes=spl=meters=rescue=lost=changes=ne=0
    for r in rows:
        base=out=r['score'];chosen=None
        for item in r['items']:
            score=next(ii)
            if chosen is None and score>=threshold:
                chosen=item['t'];out=item['score']
                changes+=1;rescue+=out['success']>base['success'];lost+=out['success']<base['success']
                if detail:traces.append([r['iid'],chosen,score,base['success'],out['success']])
        successes+=out['success'];spl+=out['spl'];meters+=out['meters'];ne+=out['ne']
    assert next(ii,None) is None
    n=len(rows)
    out=dict(threshold=threshold,n=n,switches=changes,rescued=rescue,lost=lost,net=rescue-lost,
             successes=successes,sr=100*successes/n,spl=100*spl/n,ne=ne/n,meters=meters/n)
    if detail:out['switch_log']=traces
    return out

def rank(r):
    return r['net'],r['spl'],-r['switches'],r['threshold']

def main():
    root=Path(sys.argv[1]);names=sys.argv[2:]
    assert names and len(names)==len(set(names)) and not set(names)&{'discovery','confirm'}
    out=Path('out');out.mkdir()
    torch.set_num_threads(1)
    device='cuda'
    assert torch.cuda.is_available()
    here=Path(__file__).resolve().parent
    ids={n:read(root/n/'identity.json') for n in names+['discovery']}
    rosters=[set(i['tours']) for i in ids.values()]
    assert sum(map(len,rosters))==len(set.union(*rosters))
    manifest=dict(git=read(root/'revision.json'),code={p.name:sha(p) for p in here.glob('*.py')},
                  summaries={n:read(root/n/'summary.json') for n in names},
                  train=names,recipe=RECIPE,torch=str(torch.__version__),python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(),choice_rule='paired only, maximize discovery net then SPL then fewer switches, relative SPL floor .975',
                  other_arms='match paired threshold for ablations; independent optima descriptive only',
                  grid=GRID,weight=WEIGHT)
    save(out/'manifest.json',manifest)
    train=[r for n in names for r in panel(root,n)]
    batch=prepare(train,device)
    print('class counts',torch.bincount(batch[1]).tolist(),flush=True)
    models={k:fit(k,out/k,batch,sha(out/'manifest.json'),device) for k in KINDS}
    dev=panel(root,'discovery');results={}
    for kind,net in models.items():
        scores=predict(net,dev)
        baseline=replay(dev,scores,2.)
        grid=[replay(dev,scores,t) for t in GRID]
        allowed=[a for a in grid if a['spl']>=baseline['spl']*.975 and a['switches']>0]
        best=max(allowed,key=rank) if allowed else baseline
        print(kind,best,flush=True)
        results[kind]=dict(best=best,grid=grid)
    t=results['paired']['best']['threshold']
    assert t in GRID
    choice=dict(fork=dict(kind='paired',threshold=t,weight=WEIGHT,sha256=sha(out/'paired/branch.pt')),
                baseline=baseline,discovery=results,discovery_sha=sha(root/'discovery/summary.json'),
                manifest_sha=sha(out/'manifest.json'))
    save(out/'choice.json',choice)
    print('frozen',sha(out/'choice.json'),flush=True)

if __name__=='__main__':main()
