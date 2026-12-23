"""GSA rollout in batches of four separate scene memories. Only the sensor reads the HDF5."""
import math, json, torch, numpy as np, os, time, fcntl, gzip, networkx as nx
from functools import lru_cache
from types import SimpleNamespace
from collections import Counter
from batch import State,features,text_emb,asgpu
import gr, evaluate, env, model, gsa_env, terminal
from planner import Pool,Physical,ReadBank
from utils.data import new_simulator,load_nav_graphs
from gsa_eval import (_identity,_panel,_dump,_sha,_atomic,_chunks,_score,_restore,ROOT,CONN,BATCH,CHUNK)

def query(ex,robot,pool,reader,sense,iid):
    events=[];cnt=Counter();motion=Physical(robot,pool,events,cnt)
    init=robot.getState()[0];v=motion.position
    s=State(ex.graph_type,pool.scan,v,0)
    s.view=init.viewIndex
    events.append(dict(event='reset',at=v,view=s.view,robot_tour=pool.owner,previous_real_panoramas=len(pool.photos),clock=pool.clock))
    segments=[[v]];stop={}
    for t in range(15):
        v=s.v
        if v not in pool.photos:
            motion.drive(v,t)
            assert motion.position==v
            pool.acquire(robot,reader,sense,iid,t,events);cnt['real_panorama_acquisitions']+=1
        p=pool.photos[v]
        events.append(dict(event='memory_forward',decision=t,virtual_vp=v,physical_vp=motion.position,source_iid=p['origin_iid'],source_step=p['origin_step'],source_stamp=p['at'],current_clock=pool.clock,virtual_heading_view=s.view))
        cnt['queries']+=1;cnt['off_location_queries']+=int(v!=motion.position)
        s.enter((p['position'],p['adjacent']),t)
        scores=yield s,p['raw']
        raw=dict(zip(s.acts,scores[:len(s.acts)],strict=True))
        assert all(map(math.isfinite,raw.values()))
        hi=max(raw.values())
        s.g.node_stop_scores[v]=math.exp(raw[None]-hi)/sum(math.exp(x-hi) for x in raw.values())
        winner=max(raw,key=raw.get)
        end=winner is None or len(raw)==1 or t==14
        stop[v]=raw[None]
        target=winner
        if end:
            anchor=max(s.g.node_stop_scores,key=s.g.node_stop_scores.get)
            target,gain=terminal.choose(pool,motion.position,anchor,stop,raw,terminal.COVER)
        seg=nx.shortest_path(pool.graph,v,target,weight='weight')[1:] if end and anchor!=target else s.g.graph.path(v,target)
        if seg:segments.append(seg)
        events.append(dict(event='thought_action',decision=t,terminal=end,virtual_target=target,virtual_segment=seg))
        if end:
            events[-1].update(native_stop=anchor,coverage_gain=gain)
            motion.drive(target,t)
            assert motion.position==target
            events.append(dict(event='physical_stop',at=target,decision=t))
            break
        s.move(target)
    assert cnt['queries']<=15 and cnt['physical_graph_actions']<=15 and cnt['real_panorama_acquisitions']<=15
    return dict(iid=iid,scan=pool.scan,paths=motion.path,virtual=segments,counts=dict(cnt),events=events)

@torch.inference_mode()
def rollout(ex,net,plan,out,key):
    @lru_cache(maxsize=4)
    def scorer(scan):
        g=load_nav_graphs(str(CONN),[scan])[scan]
        env=gsa_env.GSAR2RNavBatch.__new__(gsa_env.GSAR2RNavBatch)
        env.shortest_distances={scan:dict(nx.all_pairs_dijkstra_path_length(g,weight="weight"))}
        return env
    assert not net.training and not ex.model.training and getattr(ex.model,'encoders_only',False)
    assert not any(hasattr(ex.model,name) for name in evaluate.HEADS)
    scores=[];history={};cnt=Counter()
    for r in _chunks(out,key,plan):
        scores.append(r['score']);cnt.update(r['counts'])
        if r['index']==0:history[r['slot']]=[]
        history[r['slot']].append(r)
    done=len(scores);pools={};pending=[];start=time.monotonic()
    reader=ReadBank(ex.features)
    robots=[new_simulator(str(CONN)) for _ in range(BATCH)]
    sensor=new_simulator(str(CONN))
    blank=np.zeros((36,1),np.float32)
    def create(sensor_robot,s):
        def sense(v,view):
            actual=sensor_robot.getState()[0]
            assert actual.scanId==s and actual.location.viewpointId==v and actual.viewIndex==view
            maker=SimpleNamespace(buffered_state_dict={},angle_feat_size=4,sim=sensor)
            return gsa_env.GSAR2RNavBatch.make_candidate(maker,blank,s,v,view)
        return sense
    while len(scores)<len(plan):
        group=[];taken=set()
        for row in plan[len(scores):len(scores)+BATCH]:
            if row[0] in taken or len(group)+len(pending)>=CHUNK:break
            group.append(row);taken.add(row[0])
        gens=[];results=[None]*len(group)
        for slot,scan,index,iid,ref,h,tokens in group:
            robot=robots[slot];sense=create(robot,scan)
            if index==0 or slot not in pools:
                pool=pools[slot]=Pool(scan,f'{key}/{slot}/{scan}')
                if index:
                    assert len(history[slot])==index
                    for rec in history[slot]:
                        assert rec['scan']==scan
                        robot.newEpisode([scan],[rec['paths'][0][0]],[rec['heading']],[0.])
                        _restore(robot,pool,reader,sense,rec,Physical)
            pool=pools[slot]
            assert pool.scan==scan
            robot.newEpisode([scan],[ref[0]],[h],[0.])
            gens.append(query(ex,robot,pool,reader,sense,iid))
        text,mask=text_emb(ex.model,[r[-1] for r in group])
        hist=torch.zeros((len(group),15,16,768),device='cuda')
        batch={j:next(g) for j,g in enumerate(gens)}
        for t in range(15):
            if not batch:break
            rows=list(batch)
            states,raw=zip(*batch.values())
            x=features(ex.model,states,asgpu(np.stack(raw)),text,mask,hist,rows,t,0.)
            z=net(x)['f'].tolist()
            batch={}
            for j,v in zip(rows,z,strict=True):
                try: batch[j]=gens[j].send(v)
                except StopIteration as e:results[j]=e.value
        assert not batch
        for r,res in zip(group,results,strict=True):
            slot,scan,index,iid,ref,h,_=r
            assert res['iid']==iid and res['paths'][-1][-1]==robots[slot].getState()[0].location.viewpointId
            metrics=_score(res,ref,scorer(scan))
            scores.append(metrics);cnt.update(res['counts'])
            pending.append(dict(**res,slot=slot,index=index,heading=h,score=metrics))
        if len(pending)==CHUNK or len(scores)==len(plan):
            data=gzip.compress(_dump(dict(identity=key,rows=pending)),compresslevel=2,mtime=0)
            offset=len(scores)-len(pending)
            _atomic(out/f'part-{offset:08d}-{_sha(data)}.json.gz',data)
            pending.clear()
            _atomic(out/'progress.json',_dump(dict(completed=len(scores),total=len(plan),resumed=done,seconds=time.monotonic()-start,identity=key)))
            if len(scores)%320==0 or len(scores)==len(plan):print(out,len(scores),len(plan),round(time.monotonic()-start,2),flush=True)
    return dict(n=len(scores),counts=dict(cnt),**{k:float(np.mean([r[k] for r in scores]))*(100 if k in ['sr','spl','ndtw'] else 1) for k in ['sr','spl','ndtw','ne','tl']})

def run(ex,net,split,seed,out):
    assert __debug__
    ann,sha,n,plan=_panel(split,seed,0)
    ident=_identity(ex,net,split,seed,0,ann,sha,n,plan,terminal.COVER)
    for k in ['batch','gr','fast_val']:
        ident['sources'][k]=_sha((ROOT/'src'/(k+'.py')).read_bytes())
    body=_dump(ident);key=_sha(body)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tag=out/'identity.json'
        if tag.exists():assert tag.read_bytes()==body
        else:
            assert not any(out.glob('part-*.json.gz'))
            _atomic(tag,body)
        result=out/'metrics.json'
        if result.exists():
            item=json.loads(result.read_bytes())
            assert item['identity']==key and item['n']==n and sum(1 for _ in _chunks(out,key,plan))==n
            return item
        val=dict(split=split,seed=seed,batch=BATCH,identity=key,**rollout(ex,net,plan,out,key))
        assert val['n']==n
        _atomic(result,_dump(val));return val
