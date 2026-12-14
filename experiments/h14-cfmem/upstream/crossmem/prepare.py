"""Align Memoir history with frozen H14 hidden states. No outcome read by the encoder."""
import json,gzip,time,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path.home()/'runs'
QUERY=ROOT/'h14-future-20261213/query1'
BASE=ROOT/'h14-graft-20261213/cache1/cache'
COUNTER=ROOT/'h14-counter-20261213/collect1'
sys.path.append(str(QUERY))
from world import World,identity,sha,DATA
from memory import Experience,WIDTH
FIT=['clean','natural','mid','more','hard']
DEV=['discovery','confirm']
def read(p):return json.loads(p.read_bytes())
def dump(p,j):
    with p.open('x') as f:json.dump(j,f,indent=2,allow_nan=False)
def stream(p):
    with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def build(world,tokens,panel,out):
    path=COUNTER/panel/'timeline.jsonl.gz'
    qpath=QUERY/'trace'/(panel+'.jsonl.gz')
    meta=read(BASE/(panel+'.json'))
    assert sha(path)==meta['source']==read(COUNTER/panel/'summary.json')['timeline_sha256']
    assert meta['split']==('train_fit' if panel in FIT else 'train_dev')
    assert sha(qpath)==meta['query'] and sha(BASE/(panel+'.pt'))==meta['cache']
    query=stream(qpath);owner=None;start=time.monotonic();buf=[];acq=0;names=[]
    for row in stream(path):
        n=row['native'];iid=n['iid']
        initial=n['events'][0]
        if owner!=initial['robot_tour']:
            owner=initial['robot_tour'];bank=Experience(world,n['scan'])
        assert initial['clock']==len(bank.photo)
        trials={t['fork']['t']:t['fork'] for t in row['trials']}
        prefix=[]
        for e in n['events']:
            if e['event']=='physical_panorama':
                bank.acquire(e,iid);acq+=1
            if e['event']!='memory_forward':continue
            prefix.append((e['virtual_vp'],e['virtual_heading_view']))
            j=e['decision']
            if j not in trials:continue
            fork=trials[j];q=next(query);stored=meta['labels'][len(buf)]
            assert q['iid']==iid==stored['iid'] and q['n']==len(bank.photo)==e['current_clock']
            assert j==q['t']==len(prefix)-1 and prefix[-1][0]==fork['origin']
            assert all(stored[k]==fork[k] for k in ['a','b','origin','t','clock'])
            a,b=fork['a'],fork['b']
            sim=np.asarray(q['sim'],np.float32)
            data,groups=bank.encode(iid,tokens[iid],prefix,[a,b],sim)
            if not buf:
                pred,_=bank.mem.query(prefix,tokens[iid])
                np.testing.assert_allclose(pred,sim,atol=1.e-5)
                alt,_=bank.encode(iid,tokens[iid],prefix,[b,a],sim)
                assert all(torch.equal(v,alt[k].flip(0)) for k,v in data.items())
            buf.append(data);names.append([iid,j,groups])
            if len(buf)%250==0:print(panel,len(buf),round(time.monotonic()-start,2),flush=True)
    assert next(query,None) is None and len(buf)==meta['pairs']
    values={k:torch.stack([r[k] for r in buf]).cpu() for k in buf[0]}
    assert values['valid'][:,:,0].all() and torch.isfinite(values['memory']).all()
    file=out/(panel+'.pt')
    with file.open('xb') as f:torch.save(values,f)
    index=out/(panel+'.jsonl.gz')
    with gzip.open(index,'xt') as f:
        for item in names:f.write(json.dumps(item)+'\n')
    summary=dict(split=meta['split'],source=sha(path),query=sha(qpath),h14=meta['cache'],
              labels=sha(BASE/(panel+'.json')),pairs=len(buf),photos=acq,n=meta['n'],
              count=values['valid'].sum(-1).float().mean().item(),
              seconds=time.monotonic()-start,cache=sha(file),index=sha(index))
    dump(out/(panel+'.json'),summary)
    print('complete',panel,len(buf),summary['count'],round(summary['seconds'],1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(417)
    out=Path('bank');out.mkdir()
    assets=identity();anno=DATA/'annotations/R2R_train_enc.json'
    base=read(BASE/'manifest.json');prior=read(QUERY/'trace/manifest.json')
    assert assets==prior['assets']==base['memoir'] and sha(anno)==prior['tokens']
    assert sha(QUERY/'world.py')==base['world_sha']
    dump(out/'manifest.json',dict(git=read(Path('revision.json')),code={p.name:sha(p) for p in Path('.').glob('*.py')},
        frozen=base,git_h14=sha(BASE/'manifest.json'),width=WIDTH,torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),host_ledger='train_fit and train_dev only'))
    tokens={str(r['path_id'])+'_'+str(i):a for r in read(anno) for i,a in enumerate(r['instr_encodings'])}
    world=World()
    world.m.exp_encoder.cuda().eval()
    with torch.inference_mode():
        for panel in FIT+DEV:build(world,tokens,panel,out)
    world.close()
