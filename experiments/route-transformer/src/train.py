"""Progressive SAP distillation. Only train_fit contributes gradients."""
import argparse, json, time, hashlib, math, random, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from model import Router

HERE=Path(__file__).resolve().parent
SEED=417

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_bytes())

def pack(rows,texts,device):
    seq={k:[r[k] for r in rows] for k in ('g','l','tg','tl','tf','p','d')}
    seq['text']=[texts[r['i']] for r in rows]
    x={k:pad_sequence(t,batch_first=True) for k,t in seq.items()}
    x['w']=torch.stack([r['w'] for r in rows])[:,None]
    b,g,l=len(rows),x['g'].size(1),x['l'].size(1)
    for k,m in [('g','gm'),('l','lm'),('text','tm')]:
        x[m]=torch.arange(x[k].size(1))[None,:]<torch.tensor(list(map(len,seq[k])))[:,None]
    x['a']=torch.zeros((b,g,l),dtype=torch.bool)
    x['dist']=torch.zeros((b,g,g),dtype=torch.float16)
    for j,r in enumerate(rows):
        n,m=r['a'].shape
        x['a'][j,:n,:m]=r['a']
        x['dist'][j,:n,:n]=r['dist']
    return {k:v.to(device) for k,v in x.items()}

def batches(folder,panel,batch,device):
    assert panel in ('train_fit','discovery')
    data=folder/(panel+'.pt')
    stats=read(folder/(panel+'.json'))
    assert sha(data)==stats['sha256']
    obj=torch.load(data,map_location='cpu',mmap=True,weights_only=False)
    assert obj['split']==panel and len(obj['states'])==stats['queries']
    ids=set(obj['ids'])
    assert len(ids)==stats['n']
    rows=sorted(obj['states'],key=lambda r:(len(r['g'])//4,len(obj['texts'][r['i']])//8,len(r['l'])))
    out=[pack(rows[i:i+batch],obj['texts'],device) for i in range(0,len(rows),batch)]
    return out,ids

def logits(net,x,stage):
    o=net(x,stage)
    if stage==3: return o['f'].float(),None
    g,l=o['g'].float(),x['tl'] if stage==1 else o['l'].float()
    out=x['w']*g+(1-x['w'])*torch.bmm(x['a'].float(),l.unsqueeze(-1)).squeeze(-1)
    return out, g if stage==1 else l

def objective(pred,y,mask):
    mse=((pred-y).square()*mask).sum(1)/mask.sum(1)
    p=pred.masked_fill(~mask,-1e4)
    t=y.masked_fill(~mask,-1e4)
    kl=F.kl_div(F.log_softmax(p/2.,1),F.softmax(t/2.,1),reduction='none').sum(1)*4
    ce=F.cross_entropy(p,t.argmax(1),reduction='none')
    return (.025*mse+kl+.15*ce).mean()

def cast(batch):
    return {k:v.float() if v.dtype==torch.float16 else v for k,v in batch.items()}

@torch.inference_mode()
def validate(net,data,stage):
    net.eval()
    totals=torch.zeros(6,device=data[0]['g'].device)
    for b in data:
        x=cast(b)
        pred,_=logits(net,x,stage)
        mask=x['gm']
        p=pred.masked_fill(~mask,-1e4)
        t=x['tf'].masked_fill(~mask,-1e4)
        a=p.argmax(1);y=t.argmax(1)
        totals+=torch.stack([objective(p,t,mask)*len(a),(a==y).sum(),(y==0).sum(),(a==0).sum(),((a==0)&(y==0)).sum(),mask[:,0].sum()])
    loss,ag,stop,pstop,hit,n=totals.tolist()
    return dict(dev_loss=loss/n,top1=100*ag/n,stop_recall=100*hit/max(1,stop),
                stop_precision=100*hit/max(1,pstop),dev_states=int(n))

def run(args):
    assert __debug__ and torch.cuda.is_available()
    random.seed(SEED);torch.manual_seed(SEED);np.random.seed(SEED)
    device='cuda'
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    cfg=dict(seed=SEED,epochs=args.epochs,batch=args.batch,lr=[.0005,.0005,.0002],weight_decay=.01,
        criterion='minimum discovery teacher logit and action distillation loss, then earliest epoch',
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),source={p.name:sha(p) for p in [HERE/'train.py',HERE/'model.py']},
        inputs={k:read(args.data/(k+'.json'))['sha256'] for k in ['train_fit','discovery']},
        teacher=read(args.data/'identity.json'),revision=read(HERE/'revision.json'))
    resume=None
    if args.resume:
        if not args.resume_sha or sha(args.resume)!=args.resume_sha: raise ValueError('Exact resume SHA required')
        resume=torch.load(args.resume,map_location='cpu',weights_only=False)
        assert resume['config']==cfg
    with (out/'manifest.json').open('x') as f:json.dump(cfg,f,indent=2)
    print('Loading frozen traces',cfg['gpu'])
    fit,ids=batches(args.data,'train_fit',args.batch,device)
    dev,other=batches(args.data,'discovery',args.batch,device)
    assert ids.isdisjoint(other)
    net=Router().to(device)
    print('Packed',len(fit),len(dev),'batches. MiB',torch.cuda.memory_allocated()//2**20)
    history=[] if resume is None else resume['history']
    for stage in range(1 if resume is None else resume['stage'],4):
        now=time.time()
        net.configure(stage,initialize=resume is None)
        params=[p for p in net.parameters() if p.requires_grad]
        epochs=args.epochs[stage-1]
        optimizer=torch.optim.AdamW(params,lr=cfg['lr'][stage-1],weight_decay=cfg['weight_decay'],fused=True)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs*len(fit),eta_min=2e-5)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
        best=float('inf');begin=1
        ck=out/f'stage{stage}.pt'
        if resume is not None:
            net.load_state_dict(resume['model'],strict=True)
            optimizer.load_state_dict(resume['optimizer']);scheduler.load_state_dict(resume['scheduler'])
            scaler.load_state_dict(resume['scaler'])
            random.setstate(resume['random']);torch.set_rng_state(resume['torch_rng'])
            torch.cuda.set_rng_state_all(resume['cuda_rng']);np.random.set_state(resume['numpy_rng'])
            begin=resume['epoch']+1;best=resume['best']
            torch.save(resume,ck)
            resume=None
        for epoch in range(begin,epochs+1):
            net.train()
            loss_sum=torch.zeros((),device=device)
            for idx in random.sample(range(len(fit)),len(fit)):
                x=cast(fit[idx])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    student=net(x,stage)
                if stage<3:
                    g=student['g'].float()
                    l=x['tl'] if stage==1 else student['l'].float()
                    fused=x['w']*g+(1-x['w'])*torch.bmm(x['a'].float(),l.unsqueeze(-1)).squeeze(-1)
                    aux=objective(g,x['tg'],x['gm']) if stage==1 else objective(l,x['tl'],x['lm'])
                    loss=objective(fused,x['tf'],x['gm'])+.4*aux
                else:
                    loss=objective(student['f'].float(),x['tf'],x['gm'])
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params,1.)
                scaler.step(optimizer);scaler.update()
                scheduler.step()
                loss_sum+=loss.detach()*len(x['g'])
            res=validate(net,dev,stage)
            row=dict(stage=stage,epoch=epoch,loss=loss_sum.item()/sum(len(b['g']) for b in fit),
                     **res,trainable=sum(p.numel() for p in params),
                     active=sum(t.numel() for t in net.deployment_state(stage).values()),seconds=time.time()-now)
            assert math.isfinite(row['loss']) and math.isfinite(res['dev_loss'])
            history.append(row)
            print(json.dumps(row))
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if res['dev_loss'] < best:
                best=res['dev_loss']
                state=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                           scaler=scaler.state_dict(),epoch=epoch,stage=stage,best=best,config=cfg,history=history,
                           random=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state_all())
                tmp=out/'next.pt'
                torch.save(state,tmp)
                test=torch.load(tmp,map_location='cpu',weights_only=False)
                assert test['best']==best and test['config']==cfg
                os.replace(tmp,ck)
        selected=torch.load(ck,map_location='cpu',weights_only=False)
        net.load_state_dict(selected['model'],strict=True)
        summary=dict(stage=stage,checkpoint=sha(ck),selected=selected['history'][-1],
                     peak_mib=torch.cuda.max_memory_reserved()/2**20,elapsed=time.time()-now)
        with (out/f'stage{stage}.json').open('x') as f:json.dump(summary,f,indent=2)
        print('Selected',summary)
    (out/'DONE').write_text('complete\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--epochs',type=int,nargs=3,default=[10,10,8])
    p.add_argument('--resume',type=Path)
    p.add_argument('--resume-sha')
    run(p.parse_args())
