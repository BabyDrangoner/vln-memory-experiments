"""Build prefix-only inputs and paired, post-episode labels. Never read formal splits."""
from pathlib import Path
import gzip, json, hashlib
from paired import inputs,HORIZON

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def save(p,obj):
    with Path(p).open('x') as h:
        json.dump(obj,h,indent=2,allow_nan=False)

def censored(record,f,where,bank,stamps):
    # The destination must have been seen *before* reading this step's evidence.
    seq=[]
    events=iter(e for e in record['events'] if e['event']=='memory_forward')
    for _ in range(f['t']+1):
        next(events)
    for step in range(f['t']+1,min(f['t']+1+HORIZON,15)):
        if where not in bank:
            break
        e=next(events)
        assert e['decision']==step and where==e['virtual_vp']
        assert e['source_stamp']==stamps[where][0]<=e['current_clock']==f['clock']
        row=record['evidence'][step]
        seq.append((where,row))
        scores=dict(row['fused'])
        where=max(scores,key=scores.get)
        if where is None:
            break
    return seq

def panel(root,name):
    path=Path(root)/name
    info=read(path/'summary.json'); identity=read(path/'identity.json')
    split='train_dev' if name in ('discovery','confirm') else 'train_fit'
    assert identity['split']==info['split']==split
    assert identity['panel']==info['arm']==(name if split=='train_dev' else 'fit')
    assert sha(path/'timeline.jsonl.gz')==info['timeline_sha256']
    assert sha(path/'identity.json')==info['identity_sha256']
    rows=[];tour=None
    with gzip.open(path/'timeline.jsonl.gz') as stream:
        for line in stream:
            r=json.loads(line);n=r['native']
            reset=n['events'][0];iid=n['iid']
            if tour!=reset['robot_tour']:
                tour=reset['robot_tour'];bank={};stamps={}
            assert len(bank)==reset['clock']
            trials={i['fork']['t']:i for i in r['trials']}
            assert len(trials)==len(r['trials'])<=2
            seen=[];items=[]
            for e in n['events']:
                if e['event']=='physical_panorama':
                    assert e['at'] not in bank and e['stamp']==len(bank)+1
                    bank[e['at']]=(e['position'],{x[0] for x in e['visible']})
                    stamps[e['at']]=(e['stamp'],iid)
                if e['event']!='memory_forward':continue
                t=e['decision'];seen.append(e['virtual_vp'])
                if t not in trials:continue
                alt=trials[t]['second'];f=trials[t]['fork']
                assert n['evidence'][:t+1]==alt['evidence'][:t+1] and len(bank)==f['clock']
                assert all(stamps[k][1]!=iid for k in (f['a'],f['b']))
                branches=[censored(record,f,k,bank,stamps) for record,k in ((n,f['a']),(alt,f['b']))]
                feats=inputs(f,bank,n['evidence'][:t+1],seen,branches,r['words'])
                items.append(dict(t=t,nodes=[[u for u,_ in seq] for seq in branches],inputs=feats,score=alt['score_dev'],fork=f))
            assert len(items)==len(trials)
            rows.append(dict(iid=iid,scan=n['scan'],score=n['score_dev'],items=items))
    assert info['n']==len(rows) and info['counts']['pairs']==sum(len(r['items']) for r in rows)
    assert info['successes']==sum(r['score']['success'] for r in rows)
    return rows

if __name__=='__main__':
    import sys
    for name in sys.argv[2:]:
        rows=panel(sys.argv[1],name)
        print(name,len(rows),sum(len(r['items']) for r in rows))
