"""Stream only committed main-line sensor events and forecast before reading either outcome."""
from pathlib import Path
from collections import Counter
import gzip,json,sys,time
import numpy as np
import torch
from world import DATA,Memory,World,sha,identity,STEPS

ROOT=Path.home()/'runs/h14-counter-20261213/collect1'
def read(path):return json.loads(path.read_bytes())

def run(world,split,tokens,out,limit):
    origin=ROOT/split
    src=origin/'timeline.jsonl.gz'
    assert read(origin/'summary.json')['timeline_sha256']==sha(src)
    assert read(origin/'identity.json')['split']==('train_dev' if split in ('discovery','confirm') else 'train_fit')
    counts=Counter();seen=set();owner=None;start=time.monotonic()
    path=out/(split+'.jsonl.gz')
    with gzip.open(src,'rt') as stream,gzip.open(path,'xt',compresslevel=2) as dest:
        for line in stream:
            r=json.loads(line)
            n=r['native'];iid=n['iid']
            reset=n['events'][0]
            if owner!=reset['robot_tour']:
                owner=reset['robot_tour'];mem=Memory(world,n['scan'])
            assert reset['clock']==len(mem.photos) and iid not in seen
            seen.add(iid)
            forks={tr['fork']['t']:tr['fork'] for tr in r['trials']}
            prefix=[]
            for e in n['events']:
                if e['event']=='physical_panorama':
                    mem.acquire(e,iid)
                    counts['acquisition']+=1
                if e['event']!='memory_forward':continue
                t=e['decision'];prefix.append((e['virtual_vp'],e['virtual_heading_view']))
                if t not in forks:continue
                f=forks[t]
                assert len(prefix)==t+1 and f['clock']==len(mem.photos) and f['origin']==prefix[-1][0]
                assert all(mem.photos[v][3]!=iid for v in [f['a'],f['b']])
                sim,reward=mem.query(prefix,tokens[iid])
                assert sim.shape==(STEPS,len(mem.photos)) and np.isfinite(sim).all()
                dest.write(json.dumps(dict(iid=iid,t=t,n=len(mem.photos),sim=sim.tolist(),reward=reward.tolist()),
                                       separators=(',',':'),allow_nan=False)+'\n')
                counts['forks']+=1
                if counts['forks']==1:print('probe',split,sim.shape,sim.max(1),reward,flush=True)
                if counts['forks']%200==0:print(split,counts['forks'],round(time.monotonic()-start,1),flush=True)
                if counts['forks']==limit:return
    assert counts['forks']==read(origin/'summary.json')['counts']['pairs']
    report=dict(n=len(seen),counts=counts,source=sha(src),sha=sha(path),seconds=time.monotonic()-start)
    with (out/(split+'.json')).open('x') as f:json.dump(report,f,indent=2)
    print(split,report,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(417)
    folder=Path(sys.argv[1]);folder.mkdir()
    anno=DATA/'annotations/R2R_train_enc.json'
    ids=identity()
    with (folder/'manifest.json').open('x') as f:
        json.dump(dict(assets=ids,code={p.name:sha(p) for p in Path('.').glob('*.py')},
           tokens=sha(anno),git=read(Path('revision.json')),horizon=STEPS,
           latent='Gaussian means',gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)),f,indent=2)
    tokens={str(r['path_id'])+'_'+str(i):a for r in read(anno) for i,a in enumerate(r['instr_encodings'])}
    world=World()
    for split in sys.argv[2:]:run(world,split,tokens,folder,2 if sys.argv[1]=='smoke' else None)
    world.close()
