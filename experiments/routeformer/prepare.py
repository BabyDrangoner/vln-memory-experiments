"""Rebuild the causal state in chronological order from the recorded H14 V2 prefixes."""
import sys,os,hashlib,json,gzip,time,math,argparse
from pathlib import Path
import torch
import numpy as np
from features import build
HOME=Path.home()/'runs'
SCALE=HOME/'memoir-4060-target806-20261205/scalevln'
sys.path[:0]=[str(SCALE),str(SCALE/'remembered-planning')]
from expert import Expert
from planner import Pool

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def acquire(expert,pool,event,iid,drop):
    v=event['at']
    assert v not in pool.photos and event['stamp']==pool.clock+1
    img=expert.features[pool.scan+'_'+v][:].astype(np.float32)
    if drop:
        seed=int(hashlib.sha256((pool.scan+v+'-hard-13').encode()).hexdigest()[:16],16)
        img=img*((np.random.default_rng(seed).random(img.shape[1])>=drop).astype(np.float32)/(1.-drop))
    img.setflags(write=False)
    pool.clock+=1
    pool.photos[v]=dict(at=pool.clock,position=event['position'],raw=img,
                        adjacent=event['visible'],origin_iid=iid)
    for k,index,xyz in event['visible']:
        pool.graph.add_edge(v,k,point=index,weight=math.dist(event['position'],xyz))

@torch.inference_mode()
def prepare(expert,group,annotations,meta,args):
    started=time.monotonic()
    directory=args.archive/group
    summary=read(directory/'summary.json')
    identity=read(directory/'identity.json')
    assert summary['split']==identity['split']==('train_dev' if group in ('discovery','confirm') else 'train_fit')
    for key,path in [('timeline','timeline.jsonl.gz'),('identity','identity.json')]:
        assert sha(directory/path)==summary[key+'_sha256']
    drop=float(identity['config']['train_feature_drop'])
    assert not drop or summary['split']=='train_fit'
    rows=[]; baseline={}; pool=None
    with gzip.open(directory/'timeline.jsonl.gz') as stream:
        for line in stream:
            data=json.loads(line)
            item=data['native']
            scan,iid=item['scan'],item['iid']
            assert iid not in baseline
            if data['index']==0:
                pool=Pool(scan,scan)
            assert pool.scan==scan and item['events'][0]['clock']==pool.clock
            pid,version=iid.split('_')
            text=annotations[pid]['instr_encodings'][int(version)][:200]
            trials={z['fork']['t']:z for z in data['trials']}
            for event in item['events']:
                if event['event']=='physical_panorama':
                    acquire(expert,pool,event,iid,drop)
                if event['event']!='memory_forward' or event['decision'] not in trials:
                    continue
                t=event['decision']
                trial=trials.pop(t)
                rec=trial['fork'];root=event['virtual_vp']
                assert rec['clock']==event['current_clock']==pool.clock and root==rec['origin']
                fork=[rec[k] for k in ('a','b','first_path','second_path')]
                x,_=build(expert,pool,iid,text,root,event['virtual_heading_view'],fork,item['evidence'][t],t)
                target=torch.tensor([[r['score_dev'][j] for j in ('success','spl')]
                                      for r in (item,trial['second'])],dtype=torch.float32)
                rows.append(dict(iid=iid,scan=scan,t=t,x={k:v.cpu() for k,v in x.items()},label=target))
            assert not trials
            baseline[iid]=[item['score_dev'][k] for k in ('success','spl')]
    assert len(baseline)==summary['n'] and len(rows)==summary['counts']['pairs']
    path=args.out/(group+'.pt')
    with path.open('xb') as f:
        torch.save(dict(rows=rows,baseline=baseline,split=summary['split'],meta=meta,
                   source=summary['timeline_sha256'],identity=summary['identity_sha256']),f)
    stat=dict(episodes=len(baseline),pairs=len(rows),size=path.stat().st_size,
              sha256=sha(path),elapsed=time.monotonic()-started)
    print(group,stat,flush=True)
    return stat

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=HOME/'h14-counter-20261213/collect1')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--groups',nargs='+',default=['clean','hard','mid','natural','more','discovery','confirm'])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1);torch.manual_seed(417)
    expert=Expert('cuda',SCALE/'config-h14-alone.json')
    ann=Path(os.environ['MEMOIR_DATASETS'])/'R2R/annotations/R2R_train_enc.json'
    assert sha(ann)=='7745f32c24e40b75107c11593ec768eb2b26a5ab784675346abef3c9edf46d5c'
    annotations={str(z['path_id']):z for z in read(ann)}
    meta=dict(assets=expert.identity,train_annotations=sha(ann),revision=read(Path('revision.json')),
              source={k:sha(Path(k)) for k in ['features.py','prepare.py','go.sh']})
    stats={k:prepare(expert,k,annotations,meta,args) for k in args.groups}
    Path('prepared.json').write_text(json.dumps(dict(groups=stats,**meta),indent=2))
    expert.close()
