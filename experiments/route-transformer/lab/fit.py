"""Train the existing stage-3 scorer on its own visits. No extra model parameters."""
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import env, capture, collector, train
from model import Router

ROOT = env.ROOT
DATA = ROOT/'cache/onpolicy'
sha = collector.sha
SEED = 417
RECIPES = {
    # step correction, temporal STOP ordering, goal posterior, learning rate
    'step': (1., 0., 0., 1.5e-5),
    'temporal': (1., .40, 0., 1.5e-5),
    'region': (1., .40, .55, 1.5e-5),
}
def read(path):return json.loads(path.read_bytes())

def pack(eps):
    texts,rows,ends,offsets,ok=[],[],[],[],[]
    for i,e in enumerate(eps):
        assert e['iid'].split('_')[0] in env.annotations()
        ref=env.annotations()[e['iid'].split('_')[0]]
        assert ref['scan']==e['scan']
        distances=env._distances(e['scan'])[ref['path'][-1]]
        texts.append(e['text'])
        latest={s['q']:t for t,s in enumerate(e['steps'])}
        offsets.append([len(rows)+t for t in latest.values()])
        ok.append(e['success'])
        for s in e['steps']:
            assert s['keys'][0] is None and len(s['keys'])==len(s['tf'])
            ds=torch.tensor([distances[v] for v in [s['q'],*s['keys'][1:]]])
            rows.append(dict(**s,i=i,distances=ds,tg=s['tf'],tl=torch.zeros(len(s['l'])),w=torch.tensor(.5)))
        ends.append(len(rows)-1)
    x=train.pack(rows,texts,'cpu')
    for k in ('tg','tl','w'): del x[k]
    x['meters']=pad_sequence([r['distances'] for r in rows],batch_first=True,padding_value=1e4)
    x['idx']=pad_sequence([torch.tensor(t) for t in offsets],batch_first=True,padding_value=-1)
    x['end']=torch.tensor(ends)
    x['success']=torch.tensor(ok,dtype=torch.bool)
    return {k:v.cuda() for k,v in x.items()}

def batches(split,batch):
    assert split in ('train_fit','discovery')
    folder=DATA/split
    meta=read(folder/'manifest.json')
    assert meta['panel']==split and not any(meta['calls']['head_calls'].values())
    expected=[(s,iid) for s,ids in env.panel(split) for iid in ids]
    episodes=read(folder/'episodes.json')
    assert [(r['scan'],r['iid']) for r in episodes]==expected
    done=0
    result=[]
    for name,h in meta['parts'].items():
        assert h==sha(folder/name)
        items=torch.load(folder/name,map_location='cpu',weights_only=False)
        for e in items:
            row=episodes[done]
            assert (e['scan'],e['iid'])==expected[done] and len(e['steps'])==row['queries']
            e['success']=bool(row['success'])
            done+=1
        items.sort(key=lambda e:(len(e['text'])//16,max(len(s['g']) for s in e['steps'])))
        for j in range(0,len(items),batch): result.append(pack(items[j:j+batch]))
    assert done==len(expected)==meta['counts']['n']
    return result

def objectives(z,x):
    mask=x['gm']
    pred=z.float().masked_fill(~mask,-1.e4)
    ref=x['tf'].float().masked_fill(~mask,-1.e4)
    ds=x['meters']
    # Keep the high-confidence decisions, especially moves on already successful trajectories.
    kl=F.kl_div((pred/2).log_softmax(1),(ref/2).softmax(1),reduction='batchmean')*4.
    anchor=kl+.012*((pred-ref)**2).sum()/mask.sum()
    # Correct moves whose better alternatives bring the agent substantially closer.
    # A correct STOP inside 3m is never penalized here. Use the SET of good actions.
    pick=ref.argmax(1)
    gap=ds.gather(1,pick[:,None]).squeeze(1)
    best=ds.min(1).values
    good=((ds<3.) | (ds<=best[:,None]+.5)) & mask
    fix=(gap>=3.) & ((gap>best+1.5)|(best<3.))
    gain=(pred.logsumexp(1)-pred.masked_fill(~good,-1e4).logsumexp(1))
    step=(gain*fix.float()).mean()
    # Match historical max STOP probability, comparing only the last visit per viewpoint.
    idx=x['idx']
    kept=idx>=0
    stop=pred.log_softmax(1)[:,0][idx].masked_fill(~kept,-1.e4)
    visited=ds[:,0][idx].masked_fill(~kept,1.e4)
    hit=(visited<3.)
    gap=stop.logsumexp(1)-stop.masked_fill(~hit,-1e4).logsumexp(1)
    time_rank=(gap*hit.any(1)).mean()
    # At termination a viewpoint is either visited (its STOP score) or still a frontier.
    # Train a distribution on the same logits. Exclude unobserved goals from this loss.
    end=x['end']
    logits=torch.cat((pred[:,0][idx].masked_fill(~kept,-1.e4),pred[end,1:]),1)
    d=torch.cat((visited,ds[end,1:]),1)
    target=(d<3.).float()*torch.exp(-d/1.25)
    target=target/target.sum(1,keepdim=True).clamp_min(1.e-6)
    post=(-(logits/2.).log_softmax(1)*target).sum(1)
    region=(post*torch.where(x['success'],.15,1.)).mean()
    return torch.stack((anchor,step,time_rank,region))

@torch.no_grad()
def validate(net,dev,weights):
    net.eval()
    agg=torch.zeros(4,device='cuda')
    stats=torch.zeros(4,device='cuda')
    for b in dev:
        x=train.cast(b)
        z=net(x,3)['f']
        agg+=objectives(z,x)*len(x['end'])
        choice=z.masked_fill(~x['gm'],-1e4).argmax(1)
        baseline=x['tf'].masked_fill(~x['gm'],-1e4).argmax(1)
        now=x['meters'].gather(1,choice[:,None]).squeeze(1)
        before=x['meters'].gather(1,baseline[:,None]).squeeze(1)
        stats+=torch.stack([(choice!=baseline).sum(),((now<3)&(before>=3)).sum(),
                            ((now>=3)&(before<3)).sum(),x['gm'][:,0].sum()])
    avg=agg/sum(len(b['end']) for b in dev)
    return dict(loss=float(avg@weights),components=avg.tolist(),
                **dict(zip(('changed','to_near','from_near','decisions'),map(int,stats.tolist()))))

def fit(mode,args,data,dev):
    step,temporal,region,lr=RECIPES[mode]
    out=args.output/mode
    out.mkdir(exist_ok=False,parents=True)
    weights=torch.tensor([1.0,step,temporal,region],device='cuda')
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    assert sha(capture.CK)==capture.digest
    parent=torch.load(capture.CK,map_location='cpu',weights_only=False)
    assert parent['stage']==3 and parent['epoch']==8 and parent['config']==read(ROOT/'train1/manifest.json')
    net=Router()
    net.load_state_dict(parent['model'],strict=True);net.configure(3,initialize=False)
    assert all(torch.equal(v,parent['model'][k]) for k,v in net.state_dict().items())
    net.cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    cfg=dict(base=capture.digest,mode=mode,seed=SEED,lr=lr,epochs=args.epochs,episodes_per_batch=args.batch,
        components=['KL+MSE','step','temporal','region'],weights=weights.tolist(),stage=3,weight_decay=.01,
        precision='FP32 TF32 matmul training',trainable=sum(p.numel() for p in params),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),collection=read(DATA/'source.json'),
        trace_sha={split:sha(DATA/split/'manifest.json') for split in ('train_fit','discovery')},
        source={p.name:sha(p) for p in [Path(__file__),env.HERE/'model.py',env.HERE/'train.py',Path(capture.__file__)]},
        criterion='lowest weighted discovery objective after an epoch, tie earliest',
        remote_base=(ROOT/'remote.sha').read_text().strip())
    assert cfg['trainable']==1864129 and cfg['collection']['files']['src/model.py']==cfg['source']['model.py']
    collector.save(out/'manifest.json',cfg)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs*len(data),eta_min=.1*lr)
    best=float('inf');start=1;history=[];ck=out/'stage3.pt'
    if args.resume:
        assert args.resume_sha and sha(args.resume)==args.resume_sha
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        assert saved['config']==cfg and saved['stage']==3
        net.load_state_dict(saved['model'],strict=True)
        opt.load_state_dict(saved['optimizer']);sched.load_state_dict(saved['scheduler'])
        random.setstate(saved['random']);np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start=saved['epoch']+1;best=saved['best'];history=saved['history']
        torch.save(saved,ck)
    t=time.time()
    print(mode,'initial',validate(net,dev,weights))
    for epoch in range(start,args.epochs+1):
        net.train()
        total=torch.zeros(4,device='cuda')
        for k in random.sample(range(len(data)),len(data)):
            x=train.cast(data[k])
            opt.zero_grad(set_to_none=True)
            parts=objectives(net(x,3)['f'],x)
            loss=parts@weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();sched.step()
            total+=parts.detach()*len(x['end'])
        val=validate(net,dev,weights)
        record=dict(epoch=epoch,seconds=time.time()-t,dev=val,
                    train=(total/sum(len(b['end']) for b in data)).tolist())
        history.append(record)
        print(mode,json.dumps(record,allow_nan=False))
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if val['loss']<best:
            best=val['loss']
            save=dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),stage=3,
                      config=cfg,epoch=epoch,history=history,best=best,torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),random=random.getstate())
            tmp=out/'next.pt'
            torch.save(save,tmp)
            check=torch.load(tmp,map_location='cpu',weights_only=False)
            assert check['config']==cfg and check['epoch']==epoch and check['optimizer']['state']
            assert all(torch.equal(check['model'][k],v.cpu()) for k,v in net.state_dict().items())
            tmp.replace(ck)
    selected=torch.load(ck,map_location='cpu',weights_only=False)
    summary=dict(mode=mode,epoch=selected['epoch'],checkpoint=sha(ck),peak_MiB=torch.cuda.max_memory_reserved()/2**20)
    print('selected',summary)
    collector.save(out/'done.json',summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--modes',choices=list(RECIPES),nargs='+',default=list(RECIPES))
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--resume-sha')
    args=ap.parse_args()
    assert __debug__ and bool(args.resume)==bool(args.resume_sha) and (not args.resume or len(args.modes)==1)
    torch.backends.cuda.matmul.allow_tf32=True
    fit_houses,dev_houses=[set(env.ROSTER['panels'][k]) for k in ('train_fit','discovery')]
    assert fit_houses.isdisjoint(dev_houses)
    dev=batches('discovery',args.batch)
    print('loaded discovery',len(dev))
    data=batches('train_fit',args.batch)
    print('loaded train_fit',len(data),torch.cuda.memory_allocated()//2**20)
    for mode in args.modes:fit(mode,args,data,dev)
    print('DONE')
