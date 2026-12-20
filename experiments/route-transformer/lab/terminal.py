"""A zero-parameter endpoint decoder. Never accesses a goal or a simulator graph."""
from collections import Counter
import math
import networkx as nx
from planner import Physical

NATIVE = dict(mode='native')
COVER = dict(mode='cover', temperature=2.5, cost=.03, threshold=.07)

def choose(pool, position, native, stops, frontier, decoder):
    """Expected 3m success from the policy's STOP and frontier logits on the observed graph."""
    if decoder == NATIVE:
        return native, 0.
    assert decoder == COVER and native in stops and native in pool.photos
    assert not stops.keys() & (frontier.keys()-{None})
    energy = {**stops, **{k:v for k,v in frontier.items() if k is not None}}
    maximum = max(energy.values())
    weights = {k:math.exp((z-maximum)/decoder['temperature']) for k,z in energy.items()}
    total = sum(weights.values())
    known = pool.graph.to_undirected(as_view=True)
    def near(v):
        return {k:d for k,d in nx.single_source_dijkstra_path_length(known,v,cutoff=3.,weight='weight').items()
                if d<3.}
    def mass(neighborhood):
        return sum(weights.get(k,0.) for k in neighborhood)/total
    reachable = nx.single_source_dijkstra_path_length(pool.graph,position,weight='weight')
    region = near(native)
    anchor = mass(region)
    assert native in reachable
    selected, best = native, decoder['threshold']
    for v in sorted(region):
        if v==native or v not in pool.photos or v not in reachable:
            continue
        extra = max(0.,reachable[v]-reachable[native])
        gain = mass(near(v))-anchor-decoder['cost']*extra
        if gain>best+1.e-7:
            selected,best = v,gain
    return selected, (0. if selected==native else best)

def run(expert,slot,sim,pool,reader,candidates,iid,tokens,desired=None, *, decoder=NATIVE):
    events=[];counts=Counter();motion=Physical(sim,pool,events,counts)
    init=sim.getState()[0];v=motion.position;view=init.viewIndex
    events.append(dict(event='reset',at=v,view=view,robot_tour=pool.owner,previous_real_panoramas=len(pool.photos),clock=pool.clock))
    virtual_segments=[[v]]
    stops={}
    for t in range(15):
        if v not in pool.photos:
            motion.drive(v,t)
            assert motion.position==v
            pool.acquire(sim,reader,candidates,iid,t,events);counts['real_panorama_acquisitions']+=1
        p=pool.photos[v]
        events.append(dict(event='memory_forward',decision=t,virtual_vp=v,physical_vp=motion.position,source_iid=p['origin_iid'],
            source_step=p['origin_step'],source_stamp=p['at'],current_clock=pool.clock,virtual_heading_view=view))
        counts['queries']+=1;counts['off_location_queries']+=int(v!=motion.position)
        ob=pool.virtual_ob(v,view,iid,tokens)
        g=expert.observe(slot,t,ob);reader.permitted=(pool.scan+'_'+v,p['raw'])
        try:raw=expert.scores(ob,g)
        finally:reader.permitted=None
        if desired is not None:raw=desired(raw,g,v)
        hi=max(raw.values());pr=math.exp(raw[None]-hi)/sum(math.exp(x-hi) for x in raw.values())
        g.node_stop_scores[v]=pr
        winner=max(raw,key=raw.get);terminal=winner is None or len(raw)==1 or t==14
        next_v=max(g.node_stop_scores,key=g.node_stop_scores.get) if terminal else winner
        stops[v]=raw[None]
        if terminal:
            native=next_v
            next_v,gain=choose(pool,motion.position,native,stops,raw,decoder)
        if terminal and native!=next_v:
            segment=nx.shortest_path(pool.graph,v,next_v,weight='weight')[1:]
        else:
            segment=g.graph.path(v,next_v)
        if segment:virtual_segments.append(segment)
        events.append(dict(event='thought_action',decision=t,terminal=terminal,virtual_target=next_v,virtual_segment=segment))
        if terminal:
            events[-1].update(native_stop=native,coverage_gain=gain)
            motion.drive(next_v,t);assert motion.position==next_v
            events.append(dict(event='physical_stop',at=motion.position,decision=t));break
        before=segment[-2] if len(segment)>1 else v
        view=pool.graph[before][next_v]['point'];v=next_v
    assert counts['queries']<=15 and counts['physical_graph_actions']<=15 and counts['real_panorama_acquisitions']<=15
    return dict(iid=iid,scan=pool.scan,paths=motion.path,virtual=virtual_segments,counts=dict(counts),events=events)
