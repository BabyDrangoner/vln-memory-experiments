"""Produce compact reproducible evidence from Mac artifacts. Never overwrite different results."""
import json,sys,subprocess
from pathlib import Path
from statistics import mean
from replay import ROOT,WORK,HERE,FIT,train,FROZEN,sha,read

OUT=ROOT/'results/memoir/20261213-h14-cfmem'
PANELS=['discovery','confirm']
SETS=['fit1/fit','fit3/refit','fit4/without_prior']
EXPECTED=[FROZEN,'fc6728d5b2eb1afa8c71afa1ef2578f9ed04c99bdb86ef32e3e6c8de5f89049b',
          'f25fd50ff6b2c0b53d4e8c10297560c37cb6472273120f2030b9fd923d668cb3']
RUNS=['live1','shuffle1','nokey2']

def put(name,data):
    dest=OUT/name
    s=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if dest.exists():assert dest.read_text()==s, name
    else:
        with dest.open('x') as f:f.write(s)

def training():
    records={}
    for name,digest in zip(SETS,EXPECTED):
        source=WORK/name
        assert sha(source/'frozen.json')==digest
        lock=read(source/'frozen.json');recipe=read(source/'recipe.json')
        assert lock['recipe']==sha(source/'recipe.json')
        assert all(sha(HERE/k)==v for k,v in recipe['code'].items())
        if name!=SETS[0]:assert recipe['base']==EXPECTED[0]
        for k,item in lock['training'].items():
            file=('nokey-'+k if name==SETS[2] else k)+'.pt'
            assert sha(source/file)==item['sha']
        records[name]=dict(frozen=digest,configuration=recipe,checkpoint=lock)
    used=set()
    panels={}
    for name in train.FIT+PANELS:
        meta=read(train.CACHE/(name+'.json'))
        assert not set(meta['houses'])&used
        used.update(meta['houses'])
        assert meta['inputs']==sha(train.CACHE/(name+'.pt'))
        assert meta['labels']==sha(train.CACHE/(name+'-labels.json'))
        panels[name]=dict(index=sha(train.CACHE/(name+'.json')),**meta)
    put('training.json',dict(panels=panels,runs=records,
        source={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.sh','.json')}))

def aggregate(pair):
    result={}
    for arm,pack in pair[0]['arms'].items():
        detail=[]
        for a,b in zip(pack['seeds'],pair[1]['arms'][arm]['seeds'],strict=True):
            assert a['seed']==b['seed']
            u,v=a['fixed'],b['fixed']
            assert u['n']==411 and v['n']==552
            row={k:u[k]+v[k] for k in ('successes','switches','lost','rescued')}
            row.update({k:(u[k]*411+v[k]*552)/963 for k in ('sr','spl','ne','meters')})
            assert row['successes']==931+row['rescued']-row['lost']
            detail.append(dict(seed=a['seed'],**row))
        stats={k:mean(r[k] for r in detail) for k in detail[0] if k!='seed'}
        result[arm]=dict(seeds=detail,average=stats)
        print(arm,[r['successes'] for r in detail],*(round(stats[k],4) for k in ['sr','spl','rescued','lost','switches']))
    return result

def paired():
    first=read(WORK/'choice.json');second=read(WORK/'confirm.json')
    assert first['code']==sha(HERE/'replay.py') and first['frozen']==FROZEN
    assert second['choice']==sha(WORK/'choice.json') and first['dev']['thresholds']==second['dev']['thresholds']
    filtered=read(WORK/'refined.json');controls=read(WORK/'controls.json')
    assert filtered['frozen']==EXPECTED[1] and controls['frozen']==EXPECTED[2]
    assert filtered['source']==sha(HERE/'recheck.py') and controls['source']==sha(HERE/'controls.py')
    primary=dict(discovery=first['dev'],confirm=second['dev'])
    for panel in PANELS:
        assert primary[panel]['detail']==sha(WORK/(panel+'-detail.json'))
        assert filtered[panel]['detail']==sha(WORK/(panel+'-refined.json'))
    packs=dict(joint=primary,direction=filtered,prior_ablation=controls)
    summary={name:aggregate([data[p] for p in PANELS]) for name,data in packs.items()}
    put('replay.json',dict(summary=summary,diagnosis=read(WORK/'diagnosis.json'),choice=second['choice'],
                           threshold=.01,weight=.15,details=packs))

def closed():
    data=json.loads(subprocess.check_output([sys.executable,str(HERE/'audit.py'),*[str(WORK/r) for r in RUNS]]))
    for run in RUNS:
        s=data[run]
        assert s['discovery']['weights_sha']==s['confirm']['weights_sha']==sha(FIT/'deploy.pt')
        assert s['discovery']['train_sha']==s['confirm']['train_sha']==sha(FIT/'recipe.json')
        for n in ('live.py','cmdeploy.py','go.sh','revision.json'):
            assert sha(HERE/n)==sha(WORK/run/n)
        print(run,s['pooled'],s['vs_check2']['pooled'])
    put('closed.json',data)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for name in sys.argv[1:]:
        {'paired':paired,'training':training,'closed':closed}[name]()
