"""Geometry and reconvergence of V2 forks, training-side observations only.

The current robot's photo bank supplies all geometric features. Success, later
queries, and branches executed in older interventions are diagnostic outputs.
"""
from collections import Counter, defaultdict
import gzip, hashlib, json, math, sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
UP=ROOT/'outputs/memoir-4060-target806-20261205/scalevln/upstream/VLN-DUET/map_nav_src/models'
sys.path.insert(0,str(UP))
from graph_utils import FloydGraph
OUT=ROOT/'outputs/h14-counter-20261213/geometry.json'
FIRST=ROOT/'outputs/h14-goal-20261213'
SECOND=ROOT/'outputs/h14-route-20261213'
PAIRS={'discovery':FIRST/'deploy2/check2','confirm':FIRST/'deploy2/check',
       'fit-c':SECOND/'sample1/fit-clean','fit-hard':SECOND/'sample1/fit-noisy'}
SOURCES={}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(folder,split):
    info=json.loads((folder/'identity.json').read_bytes())
    s=json.loads((folder/'summary.json').read_bytes())
    assert info['split']==s['split']==split and split in ('train_dev','train_fit')
    assert s['identity_sha256']==sha(folder/'identity.json')
    path=folder/'timeline.jsonl.gz'
    assert sha(path)==s['timeline_sha256']
    assert sha(UP/'graph_utils.py')==info['model']['external_assets']['map_nav_src/models/graph_utils.py']
    SOURCES[str(folder.relative_to(ROOT))]=dict(summary=sha(folder/'summary.json'),identity=s['identity_sha256'],timeline=s['timeline_sha256'])
    with gzip.open(path,'rt') as f:rows=list(map(json.loads,f))
    assert len(rows)==s['n'] and sum(r['score_dev']['success'] for r in rows)==s['successes']
    return rows

def queries(row):return [e for e in row['events'] if e['event']=='memory_forward']
def visited(row):return [e['virtual_vp'] for e in queries(row)]
def origin(row):return row['events'][0]['robot_tour']
def add_photo(e,bank):
    assert e['at'] not in bank and e['stamp']==len(bank)+1
    bank[e['at']]=(e['position'],{u:(j,p) for u,j,p in e['visible']})

def classify(r,bank):
    assert len(bank)==r['events'][0]['clock']
    previous=set(bank)
    tasks=visited(r);g=FloydGraph()
    for e in r['events']:
        if e['event']=='physical_panorama':add_photo(e,bank)
        if e['event']!='memory_forward':continue
        t=e['decision'];u=e['virtual_vp'];pos,adj=bank[u]
        for v,(j,loc) in adj.items():g.add_edge(u,v,math.dist(pos,loc))
        g.update(u)
        scores=dict(r['evidence'][t]['fused'])
        moves=sorted((k for k in scores if k is not None),key=scores.get,reverse=True)
        if max(scores,key=scores.get) is None or t>=14 or len(moves)<2:continue
        a,b=moves[:2]
        assert a==tasks[t+1]
        if scores[a]-scores[b]>=3:continue
        old=int(a in previous)+int(b in previous)
        tags=['gap_lt3','photos_'+str(old)]
        if old==2:
            ha,hb=[g.path(u,v)[0] for v in (a,b)]
            assert ha in adj and hb in adj
            x,y=[[j-i for i,j in zip(pos,adj[h][1])] for h in (ha,hb)]
            cos=sum(i*j for i,j in zip(x,y))/math.hypot(*x)/math.hypot(*y)
            A=set(bank[a][1])-{u,a,b};B=set(bank[b][1])-{u,a,b}
            edge=a in bank[b][1] or b in bank[a][1]
            common=bool(A&B)
            kind='adjacent' if edge else 'shared' if common else 'disjoint'
            direction='same_exit' if ha==hb else 'same_pixel' if adj[ha][0]==adj[hb][0] else 'different_pixel'
            angle='lt30' if cos>math.cos(math.pi/6) else '30to60' if cos>.5 else '60to90' if cos>0 else 'ge90'
            tags.extend([kind,direction,angle,kind+'/'+angle])
            if not edge:tags.append('not_adjacent')
            if not edge and cos<=.5:tags.append('not_adjacent_ge60')
            if cos<=.5:tags.append('ge60')
            if common:tags.append('common_neighbor')
            if ha!=hb:tags.append('different_exits')
            if not edge and not common and ha!=hb:tags.append('strict_fork')
            if ha==hb or (edge and cos>math.cos(math.pi/6)):tags.append('parallel')
            else:tags.append('not_parallel')
        yield t,a,b,tags

def describe(name,summary,groups):
    split='train_dev' if name in ('discovery','confirm') else 'train_fit'
    logs=load(FIRST/'collect2'/name,split)
    v2=load(PAIRS[name],split)
    arms={k:load(SECOND/k/'discovery',split) for k in ('pair','selective')} if name=='discovery' else {}
    analysis=defaultdict(Counter); tests={k:defaultdict(Counter) for k in arms}
    owner=None
    for i,(r,v) in enumerate(zip(logs,v2,strict=True)):
        if owner!=origin(r):
            owner=origin(r);bank={};others={k:{} for k in arms}
        assert r['iid']==v['iid'] and queries(r)==queries(v)
        visits=visited(r)
        success=v['score_dev']['success']
        stats={'base'};forks={}
        for t,a,b,tags in classify(r,bank):
            forks[t]=(a,b,tags)
            stats.update(tags)
            for tag in tags:
                s=analysis[tag];s['steps']+=1;s['failure_steps']+=1-success
                s['second_queried_later']+=int(b in visits[t+2:]);s['second_within_two']+=int(b in visits[t+2:t+4])
        for tag in stats:
            analysis[tag]['episodes']+=1
            analysis[tag]['failures']+=1-success
        for arm,interventions in arms.items():
            z=interventions[i];assert z['iid']==r['iid']
            for e in z['events']:
                if e['event']=='physical_panorama':add_photo(e,others[arm])
            edits=[e for e in z['forks'] if e['changed']]
            if not edits:continue
            first=edits[0];t=first['t']
            a,b,tags=forks[t]
            assert (a,b)==(first['first'],first['second'])
            other=visited(z)
            assert other[:t+1]==visits[:t+1] and other[t+1]==b
            for tag in tags:
                s=tests[arm][tag];s['episodes']+=1
                s['single_edit']+=len(edits)==1
                s['same_endpoint']+=v['paths'][-1][-1]==z['paths'][-1][-1]
                s['same_physical_path']+=v['paths']==z['paths']
                s['meet_later']+=bool(set(other[t+1:])&set(visits[t+1:]))
                s['meet_within_three']+=bool(set(other[t+1:t+4])&set(visits[t+1:t+4]))
                s['rescues']+=int(z['score_dev']['success']>success)
                s['regressions']+=int(z['score_dev']['success']<success)
    summary[name]=analysis
    for tag,counter in analysis.items():groups[split][tag].update(counter)
    return tests

def main():
    summary={};groups={split:defaultdict(Counter) for split in ('train_fit','train_dev')}
    trials={}
    for name in PAIRS:trials.update(describe(name,summary,groups))
    doc=dict(criterion="Nonterminal V2 MOVE before step 14, top-two MOVE gap strictly under 3. photos_2 means both destinations photographed on previous instructions in this tour.",
             geometry="For photos_2 use first outward hops from H14 FloydGraph. Pixel denotes one of the 36 sweep bins. Adjacent if either point sees the other, shared if nonadjacent but common observed neighbor excluding current origin and both actions, disjoint otherwise. Parallel means same first hop or adjacent plus under 30 degrees. Angles use the full 3D displacement.",
             limits="Counts appear in multiple slices. Later means a subsequent virtual query on the baseline. Prior controls include subsequent policy changes and evolving memory across instructions, and are not isolated counterfactuals. Training set is restricted to the 603 clean and 714 noisy instructions with exact V2 query matches. No validation use.",
             panels=summary,groups=groups,prior_discovery_interventions=trials,sources=SOURCES,source_sha=sha(Path(__file__)),floyd_sha=sha(UP/'graph_utils.py'))
    payload=json.dumps(doc,indent=2,sort_keys=True)+'\n'
    if OUT.exists():assert OUT.read_text()==payload
    else:
        with OUT.open('x') as f:f.write(payload)
    for split in groups:
        for tag in ['base','gap_lt3','photos_2','same_exit','same_pixel','parallel','not_parallel','ge60','adjacent','shared','disjoint','strict_fork','not_adjacent_ge60']:
            print(split,tag,dict(groups[split][tag]))
    for key,ts in trials.items():
        for tag in ['photos_2','adjacent','disjoint','parallel','not_parallel']:
            print(key,tag,dict(ts[tag]))
if __name__=='__main__':main()
