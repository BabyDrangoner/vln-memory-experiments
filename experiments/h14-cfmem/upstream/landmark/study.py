"""Compare identical graph adapters, differing only by the future-route training objective."""
import random,json,sys,math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from targets import ROOT,BASE,BANK,FIT,DEV,sha,read,dump
from cross import CrossMemory,forward_pair,suffix
SCALE=ROOT/'memoir-4060-target806-20261205/scalevln'
sys.path.insert(0,str(SCALE))
from expert import Expert
LABELS=Path('../labels1/labels')
OUT=Path('fit')
SEEDS=[417,418,419]
ARMS=['action','next','dual']
CFG=dict(seeds=SEEDS,arms=ARMS,epochs=8,batch=64,lr=.00045,weight_decay=.04,
         read_gate='>=3 heads contradict H14; additional ungated and blind controls',rank_weight=5.,stay=.40,route_weight=1.,train=FIT,grid=[0,.1,.25,.5,.75,1,1.5,2],
         criterion='mean SR, then SPL, then fewer switches on discovery. Max SPL loss 2.5 pp.',
         live='best explicit arm on discovery over seeds (SR, SPL, retrieval), seed 417, direct zero threshold and V-only shuffle',
         retrieval='max mean head log odds vs null; top1 any reference suffix, non-anchor top1, masked slots excluded',
         labels='unique current vp on GT path, positive iff strictly downstream and available in previous memory')
def labels(panel):
    p=LABELS/(panel+'.json')
    m=read(LABELS/'summary.json')['panels'][panel]
    assert sha(p)==m['sha'] and m['bank']==read(BANK/p.name)
    mask,dist=zip(*read(p))
    return torch.tensor(mask,device='cuda'),torch.tensor(dist,device='cuda')
def data(panel,layer,sap):
    meta=read(BANK/(panel+'.json'))
    p=BASE/(panel+'.json');assert sha(p)==meta['labels']
    m=read(p);assert m['split']==meta['split']==('train_fit' if panel in FIT else 'train_dev')
    def load(folder,field):
        path=folder/(panel+'.pt');assert sha(path)==meta[field]
        return torch.load(path,map_location='cuda',weights_only=True)
    d=load(BANK,'cache');h=load(BASE,'h14')
    x=layer.visn_self_att.output(h['base'],h['residual'])
    d.update(x=x,native=suffix(layer,sap,x),**{k:h[k] for k in ['w','original','rest']})
    assert d['valid'][:,:,0].all() and (d['original'][:,0]>=d['original'][:,1]).all()
    assert set(d)=={'memory','valid','prior','x','native','w','original','rest'}
    return d,m

def relevance(att):
    logs=att.clamp_min(1.e-12).log()
    return (logs[...,:-1]-logs[...,-1:]).mean(2)
def path_loss(logits,valid,onroute,hops):
    pos=(hops>0)&valid
    neg=(hops==0)&valid
    # Give every eligible fork equal weight, even if its branch has many photographs.
    def masked(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    pos_loss=masked(F.softplus(-logits),pos)
    neg_loss=masked(F.softplus(logits),neg)
    cost=(pos_loss+neg_loss)*.5
    return (cost*onroute).sum()/onroute.sum().clamp_min(1)
def route_metrics(rank,d,on,hops):
    ok=d['valid'];pos=hops.gt(0)
    assert not (pos&~ok).any()
    out={}
    # Top-1 is evaluated on forks where at least one relevant eligible slot exists.
    for mode in ['all','beyond']:
        mask=ok.clone()
        if mode=='beyond':mask[:,:,0]=False
        usable=on&(pos&mask).any((1,2))
        rank2=rank.masked_fill(~mask,-torch.inf).flatten(1)
        hit=pos.flatten(1).gather(1,rank2.argmax(1,keepdim=True)).squeeze(1)
        out[mode]=dict(n=int(usable.sum()),hits=int((usable&hit).sum()))
    side=pos.any(-1)
    single=on&(side.sum(-1)==1)
    selected=rank.masked_fill(~ok,-torch.inf).amax(-1).argmax(-1)
    for j,name in [(0,'a'),(1,'b')]:
        which=single&side[:,j]
        out[name]=dict(n=int(which.sum()),hits=int(((selected==j)&which).sum()))
    nxt=hops.eq(1)
    usable=on&nxt.any((1,2))
    ranked=rank.masked_fill(~ok,-torch.inf).flatten(1).argmax(1,keepdim=True)
    hit=nxt.flatten(1).gather(1,ranked).squeeze(1)
    out['next']=dict(n=int(usable.sum()),hits=int((usable&hit).sum()))
    for j,name in [(0,'next_a'),(1,'next_b')]:
        only=usable&nxt[:,j].any(-1)&~nxt[:,1-j].any(-1)
        out[name]=dict(n=int(only.sum()),hits=int((only&hit).sum()))
    return out

def fit(mode,seed,layer,sap,d,y,on,hops):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    net=CrossMemory().cuda().train()
    opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    outcome=y[:,1]-y[:,0];ds=outcome[:,0];de=outcome[:,1]
    history=[];steps=0
    for epoch in range(1,CFG['epochs']+1):
        rows=[]
        for ix in torch.randperm(len(ds),device='cuda').split(CFG['batch']):
            z={k:v[ix] for k,v in d.items()}
            pred,att=forward_pair(net,layer,sap,z,'memory')
            diff=pred[:,1]-pred[:,0];old=z['original'][:,1]-z['original'][:,0]
            rank=F.softplus(-ds[ix].sign()*diff)*ds[ix].abs()*CFG['rank_weight']
            length=F.softplus(-de[ix].sign()*diff)*de[ix].abs()*.65
            stay=F.smooth_l1_loss(diff,old,reduction='none')*(.08+CFG['stay']*ds[ix].eq(0))
            nav=(rank+length+stay).mean()
            ret=path_loss(relevance(att),z['valid'],on[ix],hops[ix].eq(1).long() if mode=='next' else hops[ix])
            if mode=='dual':
                # The first two heads predict the next waypoint; the other two see farther.
                near=path_loss(relevance(att[:,:,:2]),z['valid'],on[ix],hops[ix].eq(1).long())
                far=path_loss(relevance(att[:,:,2:]),z['valid'],on[ix],hops[ix].gt(1).long())
                ret=.5*near+.3*far+.2*ret
            loss=nav+CFG['route_weight']*ret if mode!='action' else nav
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();steps+=1
            rows.append(torch.stack([nav.detach(),ret.detach(),att.detach()[...,-1].mean()]))
        a,b,c=torch.stack(rows).mean(0).tolist()
        history.append(dict(epoch=epoch,action=a,retrieval=b,null=c))
    name=mode+'-'+str(seed);p=OUT/(name+'.pt')
    ck=dict(net=net.state_dict(),optimizer=opt.state_dict(),python=random.getstate(),numpy=np.random.get_state(),
            torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),epoch=epoch,step=steps,seed=seed,
            mode=mode,history=history,config=CFG,inputs=sha(OUT/'inputs.json'))
    with p.open('xb') as f:torch.save(ck,f)
    verified=torch.load(p,weights_only=False,map_location='cpu')
    copy=CrossMemory();copy.load_state_dict(verified['net'],strict=True)
    optim=torch.optim.AdamW(copy.parameters());optim.load_state_dict(verified['optimizer'])
    assert len(optim.state)==len(opt.state) and all(torch.equal(v.cpu(),copy.state_dict()[k]) for k,v in net.state_dict().items())
    with torch.no_grad():
        pred,att=forward_pair(net.eval(),layer,sap,d,'memory')
        wins=(pred[:,1]>pred[:,0])&(pred[:,1]>d['rest'])
        stats=dict(retrieval=route_metrics(relevance(att),d,on,hops),rescued=int((wins&(ds>0)).sum()),lost=int((wins&(ds<0)).sum()))
    print(name,stats,flush=True)
    return dict(sha=sha(p),history=history,stats=stats,parameters=sum(p.numel() for p in net.parameters()))
def assess(m,pred,rest,t,keep=False):
    cases=[];out=[];veto=0
    for r in m['rows']:
        score=r['reference']
        for i in r['forks']:
            a,b=pred[i]
            if rest[i]>=max(a,b):veto+=1
            if b>max(a+t,rest[i]):
                item=m['labels'][i]
                assert item['iid']==r['iid'] and score==item['y'][0]
                score=item['y'][1]
                cases.append(dict(iid=r['iid'],step=item['t'],index=i,gap=b-a,
                                  delta=score['success']-r['reference']['success']))
                break
        out.append(score)
    wins=sum(s['success'] for s in out);n=len(out)
    result=dict(n=n,success=wins,sr=100*wins/n,spl=100*sum(s['spl'] for s in out)/n,
        ne=sum(s['ne'] for s in out)/n,changes=len(cases),rescued=sum(c['delta']>0 for c in cases),
        lost=sum(c['delta']<0 for c in cases),veto=veto)
    if keep:result['cases']=cases
    return result

@torch.no_grad()
def evaluate(panel,layer,sap,training,locked=None):
    d,m=data(panel,layer,sap);preds={};ranks={'prior':d['prior']}
    # Lexicographic A[0], A[1]... is the fixed-candidate baseline.
    ranks['a_first']=-torch.arange(12,device='cuda').float().reshape(1,2,6).expand_as(d['prior'])
    for arm in ARMS:
        for seed in SEEDS:
            key=arm+'-'+str(seed)
            p=OUT/(key+'.pt')
            assert sha(p)==training[key]['sha']
            ck=torch.load(p,map_location='cuda',weights_only=False)
            assert ck['inputs']==sha(OUT/'inputs.json')
            net=CrossMemory().cuda().eval()
            net.load_state_dict(ck['net'],strict=True)
            for mode in ['memory','shuffle','swap','no_bias','off','blind','ungated']:
                k=key+'-'+mode
                pred,att=forward_pair(net,layer,sap,d,mode)
                if mode=='off':assert torch.equal(pred,d['original'])
                if mode=='memory':
                    weights=att
                    swapped={j:v.flip(1) if j not in ('w','rest') else v for j,v in d.items()}
                    alt,_=forward_pair(net,layer,sap,swapped,mode)
                    torch.testing.assert_close(pred.flip(1),alt,atol=.00002,rtol=.00001)
                if mode=='shuffle':assert torch.equal(weights,att)
                if mode in ['memory','no_bias','blind']:
                    ranks[k]=relevance(att)
                assert torch.isfinite(pred).all()
                preds[k]=pred.cpu()
    # The path labels are not even loaded until all predictions are finished.
    on,hops=labels(panel)
    metrics={k:route_metrics(s,d,on,hops) for k,s in ranks.items()}
    rest=d['rest'].tolist();base=assess(m,d['original'].tolist(),rest,0.)
    if locked is None:
        thresholds={};grid={}
        for arm in ARMS:
            grid[arm]=[]
            for t in CFG['grid']:
                vals=[assess(m,preds[f'{arm}-{s}-memory'].tolist(),rest,t) for s in SEEDS]
                grid[arm].append(dict(t=t,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
            options=[r for r in grid[arm] if r['spl']>=base['spl']-2.5]
            thresholds[arm]=max(options,key=lambda r:(r['success'],r['spl'],-r['changes']))['t']
        def criterion(arm):
            v=grid[arm][0]
            return (v['success'],v['spl'],sum(metrics[f'{arm}-{s}-memory']['beyond']['hits'] for s in SEEDS))
        choice=max(['dual','next'],key=criterion)
        dump(OUT/'grid.json',grid)
    else:
        choice=locked['selected'];thresholds=locked['thresholds']
    cases={};nav={}
    for k,p in preds.items():
        nav[k]={};cases[k]={}
        for scenario,t in [('direct',0.),('locked',thresholds[k.split('-')[0]])]:
            v=assess(m,p.tolist(),rest,t,True)
            cases[k][scenario]=v.pop('cases')
            nav[k][scenario]=v
        if k.endswith('-memory'):
            a=metrics[k];print(panel,k,'hit',a['all']['hits'],a['beyond']['hits'],a['next']['hits'],
                 'B-only next',a['next_b']['hits'],'success',nav[k]['direct']['success'],nav[k]['locked']['success'],flush=True)
    dump(OUT/(panel+'-cases.json'),cases)
    torch.save(dict(pred=preds,rank={k:v.cpu() for k,v in ranks.items()}),OUT/(panel+'-scores.pt'))
    dump(OUT/(panel+'.json'),dict(thresholds=thresholds,selected=choice,nav=nav,metrics=metrics,
         cases=sha(OUT/(panel+'-cases.json')),scores=sha(OUT/(panel+'-scores.pt')),base=base))
    return choice,thresholds
def main():
    phase=sys.argv[1];assert phase in ('train','confirm')
    torch.set_num_threads(1);torch.manual_seed(417)
    proof=read(LABELS/'summary.json');source=read(BANK/'manifest.json')
    code={p.name:sha(p) for p in Path('.').glob('*.py')}
    assert code['targets.py']==proof['source'] and sha(BANK/'manifest.json')==proof['base']
    assert code['memory.py']==source['code']['memory.py']
    expert=Expert('cuda',SCALE/'config-h14-alone.json')
    expert.model.requires_grad_(False)
    assert source['frozen']['h14']==expert.identity
    layer=expert.model.global_encoder.encoder.x_layers[-1];sap=expert.model.global_sap_head
    if phase=='train':
        OUT.mkdir()
        dset,meta=zip(*(data(p,layer,sap) for p in FIT))
        d={k:torch.cat([r[k] for r in dset]) for k in dset[0]}
        y=torch.tensor([[[s['success'],s['spl']] for s in r['y']] for m in meta for r in m['labels']],device='cuda')
        on,hops=[torch.cat(part) for part in zip(*(labels(p) for p in FIT))]
        assert len(y)==len(hops)==3551 and int(on.sum())==3025 and not (hops.gt(0)&~d['valid']).any()
        dump(OUT/'inputs.json',dict(code=code,config=CFG,git=read(Path('revision.json')),
            targets_sha=sha(LABELS/'summary.json'),bank=source,training_pairs=len(y)))
        training={}
        for arm in ARMS:
            for seed in SEEDS:training[f'{arm}-{seed}']=fit(arm,seed,layer,sap,d,y,on,hops)
        selected,thresholds=evaluate('discovery',layer,sap,training)
        key=f'{selected}-417'
        ck=torch.load(OUT/(key+'.pt'),weights_only=False,map_location='cpu')
        torch.save(ck['net'],OUT/'deploy.pt')
        for mode in ['memory','shuffle']:
            dump(OUT/(mode+'.json'),dict(method='H14 with supervised Memoir landmark retrieval',arm=selected,
              threshold=0.,mode=mode,seed=417,train_sha=training[key]['sha'],weights_sha=sha(OUT/'deploy.pt'),
              world_sha=source['frozen']['world_sha'],assets=source['frozen']['memoir'],
              code={k:code[k] for k in ['cross.py','memory.py']}))
        dump(OUT/'lock.json',dict(selected=selected,thresholds=thresholds,training=training,
             inputs=sha(OUT/'inputs.json'),grid=sha(OUT/'grid.json'),discovery=sha(OUT/'discovery.json'),
             live={k:sha(OUT/k) for k in ['deploy.pt','memory.json','shuffle.json']}))
        print('selected',selected,'thresholds',thresholds,'lock',sha(OUT/'lock.json'))
    else:
        assert sha(OUT/'lock.json')==sys.argv[2]
        lock=read(OUT/'lock.json')
        assert sha(OUT/'inputs.json')==lock['inputs'] and read(OUT/'inputs.json')['code']==code
        assert read(OUT/'inputs.json')['targets_sha']==sha(LABELS/'summary.json')
        assert sha(OUT/'discovery.json')==lock['discovery']
        evaluate('confirm',layer,sap,lock['training'],lock)
        dump(OUT/'complete.json',dict(lock=sys.argv[2],confirm=sha(OUT/'confirm.json')))
    expert.close()
if __name__=='__main__':main()
