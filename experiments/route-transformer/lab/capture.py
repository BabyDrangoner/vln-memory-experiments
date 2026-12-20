"""Extract the Stage 3 policy's last hidden state on its own training rollouts."""
import json,hashlib,time,contextlib
from pathlib import Path
import torch
import env, evaluate, collector
from model import Router
from expert import Expert

HERE=Path(__file__).resolve().parent
LAB=env.ROOT
CK=LAB/'train1/stage3.pt'
sha=collector.sha
digest='d08641b9d1fa61f33a669c221a1c59fe8ad67e81d0d81c7b7f43c31d61054f61'

def load():
    assert __debug__ and sha(CK)==digest
    saved=torch.load(CK,map_location='cpu',weights_only=False)
    assert (saved['stage'],saved['epoch'])==(3,8)
    net=Router()
    net.load_state_dict(saved['model'],strict=True)
    del net.g_read, net.l_read
    net.requires_grad_(False).eval().cuda()
    ex=Expert('cuda',evaluate.CONFIG)
    ex.model.requires_grad_(False).eval()
    return ex,net

@contextlib.contextmanager
def attach(ex,net,apply):
    """Apply a readout to final action tokens; it has no access to references."""
    old=ex.scores
    ctx={}
    def scores(ob,g):
        keys=[None]+[v for v in g.node_positions if g.graph.distance(ob['viewpoint'],v)<1e4 and not g.graph.visited(v)]
        ctx['keys']=keys; ctx['q']=ob['viewpoint']
        answers=old(ob,g)
        assert list(answers)==keys
        return answers
    def dec(m,inputs,output):
        x=inputs[0]
        vals=output.squeeze(-1)
        assert vals.shape==(1,len(ctx['keys']))
        new=apply(ctx['q'],ctx['keys'],ctx['x'],x[0],vals[0])
        assert new.shape==vals[0].shape and bool(new.isfinite().all())
        return new[None,:,None]
    def incoming(m,inputs):ctx.update(x=inputs[0])
    ex.scores=scores
    handle=net.policy.register_forward_hook(dec)
    h=net.register_forward_pre_hook(incoming)
    try:
        with evaluate.intercept(ex.model,net,3) as ctr:yield ctr
    finally:
        h.remove();handle.remove();ex.scores=old

def collect(ex,net):
    root=HERE/'record'
    root.mkdir(exist_ok=False)
    t=time.time()
    provenance=dict(stage3=digest,h14=ex.identity,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        sources={str(p.relative_to(LAB)):sha(p) for p in [Path(__file__).resolve(),LAB/'scale/planner.py',LAB/'scale/expert.py',
        *[LAB/'src'/name for name in ['env.py','evaluate.py','model.py','roster.json','collector.py']]]})
    collector.save(root/'identity.json',provenance)
    # References are joined after each episode has completed (only in training code).
    for split in ('train_fit','discovery'):
        traces=[]; cur=[];rows=[]
        def begin(iid,scan):
            traces.append(dict(iid=iid,scan=scan,steps=[]))
            if len(traces)%125==0 or len(traces)==3: print(split,len(traces),round(time.time()-t,1),flush=True)
        def store(q,keys,x,rep,scores):
            traces[-1]['steps'].append(dict(q=q,keys=keys,rep=rep.half().cpu(),score=scores.float().cpu(),
                p=x['p'][0].half().cpu(),direct=x['d'][0].ge(0).cpu(),count=x['a'][0].sum(-1).cpu()))
            return scores
        with attach(ex,net,store) as ctr:rows=env.run_panel(ex,split,None,begin)
        assert len(traces)==len(rows)
        assert all(tuple((a['iid'],a['scan'],len(a['steps'])))==(b['iid'],b['scan'],b['queries']) for a,b in zip(traces,rows))
        assert not any(ctr['head_calls'].values()) and ctr['route_calls']==sum(len(u['steps']) for u in traces)
        data=root/(split+'.pt')
        torch.save(traces,data)
        summary=dict(split=split,sha=sha(data),metrics=collector.metrics(rows),calls=ctr,elapsed=time.time()-t)
        collector.save(root/(split+'-episodes.json'),rows)
        collector.save(root/(split+'.json'),summary)
        print(summary,flush=True)
if __name__=='__main__':
    ex,net=load()
    try:collect(ex,net)
    finally:ex.close()
