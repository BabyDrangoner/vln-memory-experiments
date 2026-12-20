"""Rescore a complete B4 rollout and check causality of the panorama bank and physical motions."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import networkx as nx
from verify_scores import verify

RAW=('identity.json','complete.json','metrics.json','episodes.jsonl','predictions.json','physical-timeline.jsonl.gz')
KEYS=('config_sha256','code_sha256','checkpoint_sha256')

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def physical(folder,ident,done):
    tracks={r['instr_id']:r for r in read(folder/'predictions.json')}
    groups=defaultdict(list)
    pools={}
    totals=Counter()
    order=[]
    cross=changed=0
    with gzip.open(folder/'physical-timeline.jsonl.gz','rt') as stream:
        for trial in map(json.loads,stream):
            iid=trial['iid']
            ref=tracks[iid]
            assert trial['scan']==ref['scan'] and trial['paths']==ref['trajectory']
            order.append(iid)
            events=trial['events']
            start=events[0]
            assert start['event']=='reset'
            owner=start['robot_tour']
            groups[owner].append(iid)
            graph,photos,scene=pools.setdefault(owner,(nx.DiGraph(),{},trial['scan']))
            assert scene==trial['scan'] and start['clock']==start['previous_real_panoramas']==len(photos)
            pos=start['at']
            segments=[[pos]]
            virtual=[[pos]]
            t=0
            seen={}
            stop=None
            counts=Counter()
            for event in events[1:]:
                kind=event['event']
                if kind=='physical_panorama':
                    assert pos==event['at'] and pos not in photos and event['stamp']==len(photos)+1
                    photos[pos]=(iid,t,event['stamp'])
                    counts['real_panorama_acquisitions']+=1
                    for neighbor,_,xyz in event['visible']:
                        graph.add_edge(pos,neighbor,weight=math.dist(event['position'],xyz))
                elif kind=='actual_graph_action':
                    assert event['from_vp']==pos and event['decision'] in (t,t-1)
                    charged=nx.shortest_path_length(graph,pos,event['to'],weight='weight')
                    path=[]
                    length=0.
                    for a,b,index,rotations,meters in event['simulated_edges']:
                        assert a==pos and a in photos and index>0 and rotations>=0
                        assert math.isclose(graph[a][b]['weight'],meters,abs_tol=1.e-6)
                        path.append(b)
                        length+=meters
                        pos=b
                        counts['camera_aim_rotations']+=rotations
                    assert path and pos==event['to'] and math.isclose(length,charged,abs_tol=1.e-6)
                    assert math.isclose(length,event['charged_m'],abs_tol=1.e-6)
                    counts['physical_graph_actions']+=1
                    counts['physical_edges']+=len(path)
                    segments.append(path)
                elif kind=='memory_forward':
                    q=event['virtual_vp']
                    assert pos==event['physical_vp'] and event['decision']==t and q==virtual[-1][-1]
                    assert photos[q]==(event['source_iid'],event['source_step'],event['source_stamp'])
                    assert event['source_stamp']<=event['current_clock']==len(photos)
                    cross+=int(photos[q][0]!=iid)
                    seen[q]=t
                    counts['off_location_queries']+=int(q!=pos)
                    counts['queries']+=1
                    t+=1
                elif kind=='thought_action':
                    assert event['decision']==t-1
                    if event['virtual_segment']:
                        virtual.append(event['virtual_segment'])
                    assert virtual[-1][-1]==event['virtual_target']
                    if event['terminal']:
                        stop=event['virtual_target']
                        anchor=event['native_stop']
                        assert anchor in seen and stop in photos
                        assert nx.shortest_path_length(graph.to_undirected(as_view=True),anchor,stop,weight='weight')<3.
                        assert (stop!=anchor)==(event['coverage_gain']>0)
                        changed+=int(stop!=anchor)
                else:
                    assert kind=='physical_stop' and pos==event['at']==stop and event is events[-1]
            assert events[-1]['event']=='physical_stop'
            assert 1<=t<=15 and counts['physical_graph_actions']<=15
            assert segments==trial['paths'] and virtual==trial['virtual'] and pos==virtual[-1][-1]
            assert counts==Counter(trial['counts'])
            totals.update(counts)
    assert len(order)==len(tracks) and set(order)==set(tracks) and cross>0
    assert sorted(map(tuple,groups.values()))==sorted(tuple(ids) for tours in ident['tours'].values() for ids in tours)
    assert totals==Counter(done['counts'])
    return dict(execution_order_sha256=digest(order),cross_instruction_queries=cross,physical_counts=dict(totals),
                endpoint_changes=changed)

def audit(folder,split,seed,data,plan):
    assert __debug__
    ident=read(folder/'identity.json')
    done=read(folder/'complete.json')
    expected={name:sha(folder/name) for name in RAW}
    lines=[s.split() for s in (folder/'checksums.txt').read_text().splitlines()]
    assert len(lines)==len(RAW) and {name:h for h,name in lines}==expected
    assert all(ident[k]==v for k,v in plan['identity'].items())
    assert ident['split']==done['split']==split and ident['seed']==done['seed']==seed
    assert folder.name==plan['runs'][split]['access_id']
    assert plan['runs'][split]['count']==done['completed_instructions']
    cfg=ident['config']
    assert cfg['batch']==4 and cfg['seed']==seed and cfg['stage']==3 and cfg['epoch']==4
    assert cfg['recipe']=='step-cover' and cfg['decoder']['mode']=='cover' and not cfg['old_heads']
    assert cfg['robots']==done['replicas']==1 and cfg['arm']==done['arm']
    assert ident['code_sha256']==digest(ident['code_files']) and ident['config_sha256']==digest(cfg)
    assert ident['checkpoint_sha256']==digest(cfg['weights'])==done['composite_checkpoint_sha256']
    assert done['old_head_calls']==dict(global_sap_head=0,local_sap_head=0,sap_fuse_linear=0)
    assert done['route_calls']==done['counts']['queries']>0
    stats=verify(folder,split,data,seed)
    traces=physical(folder,ident,done)
    tours=stats.pop('tours')
    result=dict(**stats,access_id=folder.name,instructions=stats['n'],tours=stats['tour_count'],seed=seed,batch=4,
                **traces,raw=expected,assets=ident['assets'],old_head_calls=done['old_head_calls'],
                weights=cfg['weights'],recipe=cfg['recipe'],decoder=cfg['decoder'],gpu=ident['gpu'],route_calls=done['route_calls'],
                resources=dict(elapsed_seconds=done['elapsed_seconds'],peak_reserved_mib=done['peak_reserved_mib'],batch_size=4,replicas=1),
                verification={k:sha(Path(__file__).parent/k) for k in ('audit_run.py','verify_scores.py')},
                **{k:ident[k] for k in KEYS})
    return result,tours

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('plan',type=Path)
    p.add_argument('--seed',type=int,choices=(0,1,2),required=True)
    p.add_argument('--split',choices=('val_seen','val_unseen'),required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.folder,a.split,a.seed,a.data,read(a.plan))[0],indent=2))
