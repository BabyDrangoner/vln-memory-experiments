"""Trace a frozen H14 navigation policy. No validation panels or oracle decisions."""
from pathlib import Path
import hashlib, time, json, argparse
import torch
from expert import Expert
import env

ROOT = env.ROOT
def sha(path):
    with open(path, 'rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def save(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def metrics(rows):
    n=len(rows)
    return dict(n=n,successes=sum(r['success'] for r in rows),
                sr=100*sum(r['success'] for r in rows)/n,
                spl=100*sum(r['spl'] for r in rows)/n,
                ne=sum(r['ne'] for r in rows)/n,
                queries=sum(r['queries'] for r in rows),
                recalls=sum(r['recalls'] for r in rows))

def alignment(keys,visited,local,device):
    # Index 0 denotes STOP. A remote frontier has no direct bearing, so use
    # observed backtrack bearings as its local evidence.
    assert local[0] is None and keys[0] is None
    lut={v:j for j,v in enumerate(local)}
    seen={v for v,m in zip(keys,visited) if m}
    choices=[j for j,v in enumerate(keys) if v not in seen]
    direct=[lut.get(keys[j],-1) for j in choices]
    back=[v in seen for v in local]
    d=torch.tensor(direct,device=device)
    match=torch.arange(len(local),device=device)[None,:]==d[:,None]
    a=torch.where(d[:,None]<0,torch.tensor(back,device=device)[None,:],match)
    return choices, a, d

def trace(ex,split,limit,out):
    start=time.time()
    teacher=ex.model
    original=teacher.forward_navigation_per_step
    cache={}; hooks=[]
    states=[];texts=[];ids=[]
    def get(k):
        def capture(m,x,y):cache[k]=y
        return capture
    for k,module in [('g',teacher.global_sap_head),('l',teacher.local_sap_head),('w',teacher.sap_fuse_linear)]:
        hooks.append(module.register_forward_hook(get(k)))

    def begin(iid,scan):
        ids.append(iid)
        if len(ids)%100==0 or len(ids)==5:
            print(split,'episodes',len(ids),'states',len(states),'seconds',round(time.time()-start,1))

    def record(*args):
        pred=original(*args)
        text,mask,_,_,pos,gmask,dist,visited,keys,_,_,_,vmask,_,local=args
        assert text.size(0)==1 and len(keys[0])==int(gmask.sum()) and len(local[0])==int(vmask.sum())
        choices,mapping,direct=alignment(keys[0],visited[0].tolist(),local[0],text.device)
        m=len(local[0])
        g=cache['g'][0,choices,0]
        l=cache['l'][0,:m,0]
        w=cache['w'].sigmoid().reshape(())
        f=pred['fused_logits'][0,choices]
        err=(w*g+mapping.float()@((1-w)*l)-f).abs().max().item()
        if err>1e-4:raise ValueError(('action alignment',err))
        if len(texts)<len(ids):
            texts.append(text[0].half().cpu())
        states.append(dict(i=len(ids)-1,
            g=pred['gmap_embeds'][0,choices].half().cpu(),
            l=pred['vp_embeds'][0,:m].half().cpu(),
            p=pos[0,choices].half().cpu(),a=mapping.cpu(),d=direct.cpu(),
            dist=dist[0,choices][:,choices].half().cpu(),
            tg=g.cpu(),tl=l.cpu(),w=w.cpu(),tf=f.cpu()))
        return pred
    teacher.forward_navigation_per_step=record
    try: rows=env.run_panel(ex,split,limit,begin)
    finally:
        teacher.forward_navigation_per_step=original
        for h in hooks:h.remove()
    assert len(texts)==len(ids)==len(rows) and len(states)==sum(r['queries'] for r in rows)
    path=out/(split+'.pt')
    with path.open('xb') as fp:torch.save(dict(split=split,states=states,texts=texts,ids=ids),fp)
    stats=dict(**metrics(rows),seconds=time.time()-start,sha256=sha(path),bytes=path.stat().st_size,split=split)
    save(out/(split+'-episodes.json'),rows)
    save(out/(split+'.json'),stats)
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fit',type=int,default=0)
    p.add_argument('--dev',type=int,default=0)
    p.add_argument('--panels',nargs='+',choices=['train_fit','discovery','confirm'],default=['train_fit','discovery','confirm'])
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    ex=Expert('cuda',ROOT/'scale/config-h14-alone.json')
    ex.model.requires_grad_(False)
    print('loaded',ex.identity['device_name'])
    save(args.output/'identity.json',dict(h14=ex.identity,pytorch=torch.__version__,
        sources={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__).resolve(),ROOT/'src/env.py',ROOT/'src/roster.json',ROOT/'scale/planner.py',ROOT/'scale/config-h14-alone.json']},
        fit_limit=args.fit,dev_limit=args.dev))
    try:
        for name in args.panels:trace(ex,name,args.fit if name=='train_fit' else args.dev,args.output)
    finally:ex.close()
