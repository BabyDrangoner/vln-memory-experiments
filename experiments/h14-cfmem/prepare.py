"""Prepare immutable, observation-only inputs, sequester actual rollout labels."""
from pathlib import Path
import gzip,json,sys,time
import torch
from cross import CrossMemory
from evidence import geometry,encode
from data import read,sha,save,panel
from paired import tensors

ROOT=Path.home()/'runs'
BASE=ROOT/'h14-graft-20261213/cache1/cache'
BANK=ROOT/'h14-crossmem-20261213/prep1/bank'
LAND=ROOT/'h14-landmark-20261213/fit2/fit'
COUNTER=ROOT/'h14-counter-20261213'
SCALE=ROOT/'memoir-4060-target806-20261205/scalevln'
FIT=['clean','hard','mid','natural','more']
DEV=['discovery','confirm']
OUT=Path('features')
def build(p,att,net):
    tic=time.monotonic()
    split='train_fit' if p in FIT else 'train_dev'
    src=COUNTER/'collect1'/p
    meta=read(BANK/(p+'.json'))
    assert meta['source']==sha(src/'timeline.jsonl.gz') and meta['split']==split
    assert meta['labels']==sha(BASE/(p+'.json')) and meta['index']==sha(BANK/(p+'.jsonl.gz'))
    assert meta['h14']==sha(BASE/(p+'.pt')) and meta['cache']==sha(BANK/(p+'.pt'))
    rows=panel(COUNTER/'collect1',p)
    stored=read(BASE/(p+'.json'))['labels']
    with gzip.open(BANK/(p+'.jsonl.gz'),'rt') as f:slots=list(map(json.loads,f))
    joined=[];features=[];out=[]
    for r in rows:
        trials=[]
        for leg in r['items']:
            j=len(features);f=leg['fork'];l=stored[j]
            iid,t,groups=slots[j]
            assert r['iid']==iid==l['iid'] and leg['t']==t==l['t']
            assert all(l[k]==f[k] for k in ['t','a','b','clock','origin'])
            assert [r['score'],leg['score']]==l['y']
            assert [x[0] for x in groups]==[f['a'],f['b']]
            joined.append((groups,leg['nodes']));features.append(leg['inputs'])
            trials.append(dict(t=t,j=j,a=f['a'],b=f['b'],second=leg['score']))
        out.append(dict(iid=r['iid'],scan=r['scan'],score=r['score'],trials=trials))
    assert len(features)==len(stored)==len(slots)==meta['pairs']
    frozen=torch.load(BASE/(p+'.pt'),map_location='cuda',weights_only=True)
    bank=torch.load(BANK/(p+'.pt'),map_location='cuda',weights_only=True)
    x=att.output(frozen['base'],frozen['residual'])
    bank['original']=frozen['original']
    d={k:v.cpu() for k,v in encode(net,x,bank).items()}
    d.update(geometry(joined,'cpu'))
    d.update(zip(['preview','mask','match','side','context'],tensors(features,'cpu')))
    assert torch.isfinite(d['values']).all() and torch.isfinite(d['odds']).all()
    assert not (d['exclusive']&~d['valid']).any()
    assert d['aligned'][:,:,0,0].all()
    assert torch.allclose(d['side'][:,0,0],((frozen['original'][:,0]-frozen['original'][:,1])/2).tanh().cpu(),atol=2.e-6)
    path=OUT/(p+'.pt');labels=OUT/(p+'-labels.json')
    torch.save(d,path);save(labels,out)
    descr=dict(split=split,inputs=sha(path),labels=sha(labels),sources=meta,
               houses=sorted(set(r['scan'] for r in rows)),elapsed=time.monotonic()-tic,
               exclusive_slots=int(d['exclusive'].sum()),slots=int(d['valid'].sum()),
               unavailable=int((~d['exclusive'].any(-1).any(-1)).sum()),
               aligned=int((d['aligned'].any(2)&d['exclusive']).sum()))
    save(OUT/(p+'.json'),descr)
    print(p,len(rows),len(features),descr['exclusive_slots'],descr['unavailable'],round(descr['elapsed'],2),flush=True)
    return set(descr['houses'])
if __name__=='__main__':
    sys.path.insert(0,str(SCALE))
    from expert import Expert
    torch.set_num_threads(1);torch.manual_seed(417)
    OUT.mkdir()
    choice=read(LAND/'lock.json')
    assert sha(LAND/'lock.json')==read(LAND/'complete.json')['lock']
    assert sha(LAND/'deploy.pt')==choice['live']['deploy.pt']
    assert choice['selected']=='next' and sha('cross.py')==read(LAND/'inputs.json')['code']['cross.py']
    assert sha('paired.py')==read(COUNTER/'train2/out/manifest.json')['code']['paired.py']
    expert=Expert('cuda',SCALE/'config-h14-alone.json')
    expert.model.requires_grad_(False)
    m=read(BANK/'manifest.json')
    assert expert.identity==m['frozen']['h14']
    net=CrossMemory().cuda().eval()
    net.load_state_dict(torch.load(LAND/'deploy.pt',map_location='cuda',weights_only=True),strict=True)
    save(OUT/'manifest.json',dict(frozen=m,git=read('revision.json'),train=FIT,dev=DEV,
        teacher=sha(LAND/'deploy.pt'),teacher_lock=sha(LAND/'lock.json'),gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),code={x.name:sha(x) for x in Path('.').glob('*.py')}))
    seen=set()
    with torch.inference_mode():
        for p in FIT+DEV:
            scans=build(p,expert.model.global_encoder.encoder.x_layers[-1].visn_self_att,net)
            assert not seen&scans;seen.update(scans)
    expert.close()
