"""Summarize only verified trajectories. Development and the registered split stay separate."""
from collections import Counter,defaultdict
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from proof import D,HERE,ROOT,V2,read,sha,write,streams,compare

UID='H14COUNTER-20261213-FACTORED-B8-S0'
CONTROL=D/'formal'/UID.replace('FACTORED','UNLINKED')
FORMAL=D/'formal'/UID
EVIDENCE=D/'recomputed'
PHASES=('discovery','confirm')

def display_path(name):
    path = Path(name)
    if path.is_absolute() and len(path.parts)>2 and path.parts[1] in ('home','Users'):
        return str(Path('~', *path.parts[3:]))
    return name


def checkpoints():
    ret={}
    for line in (D/'model-digests.txt').read_text().splitlines():
        digest,name=line.split()
        file=D/name
        assert sha(file)==digest
        ret[name]=dict(sha256=digest,bytes=file.stat().st_size)
    assert len(ret)==14
    return ret

def cluster(houses):
    # Paired cluster bootstrap over scans, retaining all tours/instructions of each drawn scan.
    rows=np.array([[h['n'],h['net'],h['spl_sum']] for h in houses.values()],float)
    indices=np.random.default_rng(417).integers(0,len(rows),size=(20000,len(rows)))
    z=rows[indices].sum(1)
    bounds=np.quantile(100*z[:,1:]/z[:,0,None],[.025,.975],axis=0)
    return dict(seed=417,unit='scan',draws=len(indices),sr_delta_pp=bounds[:,0].tolist(),
                spl_delta_pp=bounds[:,1].tolist())

def aggregate(arm):
    src={ph:read(D/arm/(ph+'-audit.json')) for ph in PHASES}
    n=sum(x['reference']['n'] for x in src.values())
    def pool(key):
        return dict(successes=sum(x[key]['successes'] for x in src.values()),
            **{v:sum(x[key]['n']*x[key][v] for x in src.values())/n for v in ('sr','spl','meters')})
    houses={k:h for x in src.values() for k,h in x['matched']['houses'].items()}
    assert len(houses)==12 and n==963
    return dict(n=n,reference=pool('reference'),result=pool('result'),uncertainty=cluster(houses),
                decisions=sum((Counter(x['matched']['pair']) for x in src.values()),Counter()),
                evidence=sum((Counter(x['proof']['forks']) for x in src.values()),Counter()),
                phases=src)

def development():
    training={}
    for tag in ('train1','train2'):
        out=D/tag/'out'
        chosen=read(out/'choice.json')
        assert chosen['manifest_sha']==sha(out/'manifest.json')
        logs={k:read(out/k/'log.json') for k in chosen['discovery']}
        assert all(v['training']==chosen['manifest_sha'] and v['weights_sha']==sha(out/k/'branch.pt')
                   for k,v in logs.items())
        training[tag]=dict(manifest=read(out/'manifest.json'),weights=logs,
            decision=chosen['fork'],choice_sha=sha(out/'choice.json'),
            initial_replay=read(D/tag/'discovery-replay.json')['scores'])
    source=D/'collect1'
    ids={p.parent.name:read(p) for p in sorted(source.glob('*/identity.json'))}
    assert len(ids)==7 and len({i['model']['upstream_revision'] for i in ids.values()})==1
    assets={}
    for key,i in ids.items():
        assert i['git']==read(D/'revision.json') and i['model']==ids['clean']['model']
        for p,h in i['sha'].items():
            assert assets.setdefault(p,h)==h
        folder=source/key
        assert sha(folder/'timeline.jsonl.gz')==read(folder/'summary.json')['timeline_sha256']
        assert sha(folder/'identity.json')==read(folder/'summary.json')['identity_sha256']
    assert sum(len(i['tours']) for i in ids.values())==len(set.union(*(set(i['tours']) for i in ids.values())))==48
    for tag,kind in (('check2','factored'),('ablation2','unlinked')):
        assert sha(D/tag/'model/branch.pt')==training['train2']['weights'][kind]['weights_sha']
    write(EVIDENCE/'training.json',dict(revision=read(D/'revision.json'),assets=ids['clean']['model'],
        sha={display_path(k):v for k,v in assets.items()},training=training,checkpoint_files=checkpoints(),
        panels={k:dict(n_scans=len(v['tours']),drop=v['config']['train_feature_drop'],
            split=v['split'],identity_sha=sha(source/k/'identity.json')) for k,v in ids.items()}))
    records={k:aggregate(k) for k in ('check2','ablation2')}
    for k,v in records.items():
        print(k,v['reference'],v['result'],v['decisions'],v['uncertainty'])
    write(EVIDENCE/'dev.json',dict(closed_loop=records,replay=read(D/'train2/routes.json'),
        selection=sha(D/'check2/selection.json'),geometry=read(D/'geometry.json')))

def outcome(directory):
    root=directory/'result'
    audit=read(root/'fork-audit.json');report=read(root/'verified.json')
    assert report['memory_audit']==sha(root/'fork-audit.json')
    def outcomes(where):
        return {j['instr_id']:j for j in map(json.loads,(where/'episodes.jsonl').read_text().splitlines())}
    old,new=outcomes(V2),outcomes(root)
    assert len(old)==len(new)==2349
    groups=defaultdict(Counter); switches=[];pairs=Counter()
    for row in streams(root/'physical-timeline.jsonl.gz'):
        iid=row['iid']
        a,b=old[iid],new[iid]
        diff=int(b['success']-a['success'])
        log=row['fork_log']
        eligible=[f for f in log if f['eligible']]
        chosen=next((f for f in log if f['switch']),None)
        key=('switched' if chosen else 'declined' if eligible else 'masked' if log else 'no_trigger')
        g=groups[key];g.update(n=1,original_failed=int(not a['success']),rescued=int(diff>0),lost=int(diff<0),
            net=diff,spl_delta_sum=b['spl']-a['spl'])
        if not chosen:continue
        v=chosen['branches']
        nodes=[[x['v'] for x in side] for side in v]
        same=nodes[0][-1]==nodes[1][-1]
        meet=bool(set(nodes[0])&set(nodes[1]))
        relation='same_last' if same else 'cross' if meet else 'apart'
        pairs[relation]+=1
        switches.append(dict(iid=iid,scan=row['scan'],t=chosen['t'],a=chosen['a'],b=chosen['b'],
                    original_success=a['success'],changed_success=b['success'],net=diff,relation=relation,
                    ne_before=a['nav_error'],ne_after=b['nav_error'],score=chosen['score'],
                    spl_delta=b['spl']-a['spl'],distance_delta=b['trajectory_lengths']-a['trajectory_lengths']))
    assert len(switches)==report['preview']['fork_switches']
    assert sum(g['net'] for g in groups.values())==report['successes']-1941
    pair=audit['paired'];houses=pair['houses']
    meta=read(root/'complete.json')
    result=dict(current=report,original_v2=read(V2/'verified.json')['metrics'],
                v2_sha=sha(V2/'verified.json'),new_sha=sha(root/'verified.json'),
                eligibility_flow=groups,relations=pairs,switches=switches,by_scan=houses,
                bootstrap=cluster(houses),resources={k:meta[k] for k in ('elapsed_seconds','peak_reserved_mib','counts')},
                registration=read(directory/'access/registration.json'),budget=read(directory/'access/budget.json'))
    print(directory.name,report['successes'],report['metrics'],result['bootstrap'],groups)
    return result

def formal():
    full,unlinked=outcome(FORMAL),outcome(CONTROL)
    pair=compare(FORMAL/'result/physical-timeline.jsonl.gz',CONTROL/'result/physical-timeline.jsonl.gz',True)
    assert abs(pair['delta_sr_pp']-(unlinked['current']['metrics']['sr']-full['current']['metrics']['sr']))<1e-6
    assert abs(pair['delta_spl_pp']-(unlinked['current']['metrics']['spl']-full['current']['metrics']['spl']))<1e-6
    print('unlinked minus factored',pair['pair'],pair['delta_sr_pp'],pair['delta_spl_pp'])
    pair['bootstrap']=cluster(pair['houses'])
    for d in (full,unlinked):
        # Retain evidence digests without copying local absolute paths from ledger receipts.
        d['registration']={k:d['registration'][k] for k in ('access_id','request')}
    write(EVIDENCE/'formal.json',dict(primary=full,ablation=unlinked,ablation_vs_primary=pair))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Requires assertions')
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='development':development()
    elif sys.argv[1]=='formal':formal()
    else:raise ValueError('choose development or formal')
