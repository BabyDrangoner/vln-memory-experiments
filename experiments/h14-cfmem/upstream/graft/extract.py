"""Stream teacher-free archived observations. Labels are appended only after constructing features."""
from pathlib import Path
import gzip,json,sys,time,math,hashlib
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
from graft import attention_parts,final_score,suffix,evidence

TOP=Path.home()/'runs'
COUNTER=TOP/'h14-counter-20261213/collect1'
QUERY=TOP/'h14-future-20261213/query1/trace'
SCALE=TOP/'memoir-4060-target806-20261205/scalevln'
PLAN=SCALE/'remembered-planning'
sys.path[:0]=[str(QUERY.parent),str(PLAN)]
from world import World,identity,sha
from physical_cpu import Expert,DATA,new_simulator,IR2RNavBatch,Pool,ReadBank,annotations,read
from vlnbert import vilmodel
TRAIN=['clean','natural','mid','more','hard']
DEV=['discovery','confirm']
def save(path,data):
    with open(path,'x') as f:json.dump(data,f,indent=2,allow_nan=False)
def stream(path):
    with gzip.open(path,'rt') as f:yield from map(json.loads,f)

class Skip(Exception):pass

class Capture:
    def __init__(self,model,donor):
        self.model=model
        self.donor=donor
        self.layer=model.global_encoder.encoder.x_layers[-1]
        self.att=self.layer.visn_self_att
        self.saved=model.forward_navigation_per_step
        self.model.forward_navigation_per_step=self.forward
        self.att.self.register_forward_hook(self.hook)
        self.sap=model.global_sap_head
    def hook(self,mod,args,out):
        self.x,self.mask=args[:2]
        self.ctx=out[0]
    def forward(self,*args):
        if self.info is None:raise Skip()
        keys=args[8][0]
        result=self.saved(*args)
        f,bank,sim=self.info
        cand=[f['a'],f['b']]
        ids=[keys.index(v) for v in cand]
        x,mask,src=self.x,self.mask,self.ctx
        assert x.size(1)==len(keys) and not args[7][0,ids].any()
        assert not any(j==0 for j in ids)
        b=[evidence(s,keys,bank.photos,bank.graph,f['origin'],cand) for s in (sim,sim[::-1])]
        bias=torch.as_tensor(np.stack(b),device=x.device)
        qk,(guided,reverse)=attention_parts(self.att,self.donor,x,mask,ids,bias)
        raw=self.donor(x,mask)[0][:,ids]
        glob=self.sap(result['gmap_embeds']).squeeze(-1)
        w=self.model.sap_fuse_linear(torch.cat([result['gmap_embeds'][:,0],result['vp_embeds'][:,0]],1)).sigmoid()
        part=src[:,ids]
        residual=x[:,ids]
        base=final_score(self.layer,self.sap,part,residual)
        torch.testing.assert_close(glob[:,ids],base,rtol=1.e-4,atol=1.e-4)
        log=result['fused_logits'][0]
        rest=max(log[j].item() for j in range(len(keys)) if j not in ids)
        # Local branch, original gate, STOP and all non-candidate rows are exactly unchanged.
        old=log[ids]
        raw_move=old+w[0]*(suffix(self.layer,self.sap,raw)-base)[0]
        self.data=dict(residual=residual.squeeze(0),base=part.squeeze(0),qk=qk.squeeze(0),
                    guided=guided.squeeze(0),reverse=reverse.squeeze(0),original=old,
                    raw=raw_move,w=w.flatten(),rest=torch.tensor(rest,device=x.device))
        return result

def push(pool,e,source,drop,sensor,iid):
    vp=e['at'];scan=pool.scan
    assert vp not in pool.photos and e['stamp']==len(pool.photos)+1
    maker=SimpleNamespace(buffered_state_dict={},angle_feat_size=4,sim=sensor)
    view=e['real_view'];unit=math.pi/6
    cand=IR2RNavBatch.make_candidate(maker,np.zeros((36,1),np.float32),scan,vp,view)
    assert e['visible']==[[c['viewpointId'],c['pointId'],list(c['position'])] for c in cand]
    adj=[]
    for c in cand:
        k=c['viewpointId'];point=int(c['pointId']);pos=tuple(c['position'])
        adj.append((k,point,pos,float(c.get('normalized_heading',c['heading']+(view%12)*unit)),
                        float(c.get('normalized_elevation',c['elevation']+(view//12-1)*unit))))
        pool.graph.add_edge(vp,k,weight=math.dist(e['position'],pos),point=point)
    raw=np.asarray(source[scan+'_'+vp][:],np.float32)
    if drop:
        seed=int(hashlib.sha256((scan+vp+'-hard-13').encode()).hexdigest()[:16],16)
        raw=raw*((np.random.default_rng(seed).random(raw.shape[1])>=drop).astype(np.float32)/(1.-drop))
    raw.setflags(write=False)
    pool.clock+=1
    pool.photos[vp]=dict(raw=raw,adjacent=adj,at=pool.clock,origin_iid=iid,position=tuple(e['position']))

def run(panel,folder,expert,hook,sensor,smoke):
    root=COUNTER/panel
    ident=read(root/'identity.json');query=read(QUERY/(panel+'.json'))
    drop=ident['config']['train_feature_drop']
    src=root/'timeline.jsonl.gz';qpath=QUERY/(panel+'.jsonl.gz')
    assert sha(src)==query['source']==read(root/'summary.json')['timeline_sha256']
    assert sha(qpath)==query['sha'] and ident['split']==('train_fit' if panel in TRAIN else 'train_dev')
    forecasts=stream(qpath)
    rows=[];records=[];tensors=[];seen=0;largest=0.;owner=None;start=time.monotonic()
    for raw in stream(src):
        n=raw['native'];iid=n['iid'];scan=n['scan'];ev=n['events']
        if ev[0]['robot_tour']!=owner:
            owner=ev[0]['robot_tour'];pool=Pool(scan,owner)
        assert pool.clock==ev[0]['clock']
        trials={t['fork']['t']:t for t in raw['trials']}
        p,num=iid.split('_')
        tokens=annotations()[p]['instr_encodings'][int(num)][:200]
        orig=[]
        for e in ev:
            if e['event']=='physical_panorama':push(pool,e,source,drop,sensor,iid)
            if e['event']!='memory_forward':continue
            t=e['decision']
            if not trials or t>max(trials):continue
            v=e['virtual_vp'];assert e['current_clock']==pool.clock
            ob=pool.virtual_ob(v,e['virtual_heading_view'],iid,tokens)
            g=expert.observe(0,t,ob)
            hook.info=None
            if t in trials:
                f=trials[t]['fork'];q=next(forecasts)
                assert q['iid']==iid and q['n']==f['clock']==pool.clock and q['t']==t and f['origin']==v
                assert all(pool.photos[f[k]]['origin_iid']!=iid for k in ['a','b'])
                hook.info=f,pool,np.asarray(q['sim'],np.float32)
            try:
                expert.features.permitted=(scan+'_'+v,pool.photos[v]['raw'])
                scores=expert.scores(ob,g)
            except Skip:
                assert t not in trials
                continue
            finally:expert.features.permitted=None
            assert t in trials
            prior=dict(n['evidence'][t]['fused'])
            assert set(scores)==set(prior)
            err=max(abs(x-prior[k]) for k,x in scores.items())
            largest=max(largest,err)
            assert err<1.e-4,(iid,t,err)
            assert sorted(scores,key=scores.get,reverse=True)[0]==f['a']
            tensors.append(hook.data)
            info=dict(iid=iid,t=t,a=f['a'],b=f['b'],origin=v,clock=pool.clock)
            orig.append(len(tensors)-1)
            info['y']=[n['score_dev'],trials[t]['second']['score_dev']]
            records.append(info)
            if len(tensors)%250==0:print(panel,len(tensors),round(time.monotonic()-start,2),flush=True)
        rows.append(dict(iid=iid,scan=scan,forks=orig,reference=n['score_dev']))
        if smoke and len(tensors)>=10:break
    if not smoke:
        assert next(forecasts,None) is None and len(tensors)==query['counts']['forks']
    values={k:torch.stack([i[k] for i in tensors]).cpu() for k in tensors[0]}
    assert all(torch.isfinite(v).all() for v in values.values())
    print('delta',panel,largest,len(tensors),values['base'].shape,flush=True)
    cache=folder/(panel+'.pt')
    torch.save(values,cache)
    save(folder/(panel+'.json'),dict(split=ident['split'],source=sha(src),query=sha(qpath),cache=sha(cache),
         n=len(rows),pairs=len(records),max_error=largest,labels=records,rows=rows,scans=list(ident['tours']),
         seconds=time.monotonic()-start,identity=sha(root/'identity.json')))

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(417)
    folder=Path('cache');folder.mkdir()
    smoke=sys.argv[1]=='smoke'
    assert sys.argv[1] in ('smoke','all')
    expert=Expert('cuda',SCALE/'config-h14-alone.json')
    source=expert.features;expert.features=ReadBank(source)
    expert.model.requires_grad_(False)
    world=World()
    donor=world.m.exp_encoder.encoder.x_layers[-1].visn_self_att.to('cuda').eval()
    src=expert.model.global_encoder.encoder.x_layers[-1].visn_self_att
    assert {k:v.shape for k,v in donor.state_dict().items()}=={k:v.shape for k,v in src.state_dict().items()}
    hook=Capture(expert.model,donor)
    sensor=new_simulator(str(DATA/'connectivity'))
    domains=[set(read(COUNTER/p/'identity.json')['tours']) for p in TRAIN+DEV]
    assert sum(map(len,domains))==len(set.union(*domains))
    save(folder/'manifest.json',dict(split='train_fit + train_dev',fit=TRAIN,panels=DEV,smoke=smoke,
         code={p.name:sha(p) for p in Path('.').glob('*.py')},git=read(Path('revision.json')),
         memoir=identity(),donor_file=sha(vilmodel.__file__),upstream=read(QUERY/'manifest.json'),world_sha=sha(QUERY.parent/'world.py'),
         h14=expert.identity,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),plan=sha(PLAN/'planner.py')))
    with torch.inference_mode():
        for name in (['clean','hard'] if smoke else TRAIN+DEV):run(name,folder,expert,hook,sensor,smoke)
    expert.close();world.close()
