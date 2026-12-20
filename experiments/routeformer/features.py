"""Shared H14 features for a pair of route anchors. No simulator or oracle access."""
import math
import networkx as nx
import numpy as np
import torch

def neighborhood(pool, root, anchor, other, iid):
    """Hop distances through observed, earlier-instruction nodes only."""
    depth = {anchor: 0}
    assert pool.photos[anchor]['origin_iid'] != iid
    for radius in range(3):
        for v in list(depth):
            if depth[v] != radius:
                continue
            for u in pool.graph[v]:
                if (u not in depth and u not in (root, other)
                        and u in pool.photos and pool.photos[u]['origin_iid'] != iid):
                    depth[u] = radius + 1
    return depth

def relative(p, q, yaw, tilt):
    x, y, z = (b-a for a,b in zip(p,q))
    a = math.atan2(x,y)-yaw
    b = math.atan2(z,math.hypot(x,y))-tilt
    return [math.sin(a), math.cos(a), math.sin(b), math.cos(b), math.dist(p,q)/30]

def encode_images(expert, pool, nodes):
    # Fixed allocentric frame, original 36 directions. Cache no language features.
    missing = [v for v in nodes if 'rf_image' not in pool.photos[v]]
    if not missing:
        return
    images = torch.as_tensor(np.stack([pool.photos[v]['raw'] for v in missing]),
                             device=expert.device, dtype=torch.float32)
    loc = [relative((0,0,0),(math.sin(i*math.pi/6),math.cos(i*math.pi/6),
                     math.tan((i//12-1)*math.pi/6)),0,0)[:4]+[1,1,1] for i in range(36)]
    types = torch.zeros(len(missing),36,device=expert.device,dtype=torch.long)
    for i,v in enumerate(missing):
        types[i,[int(row[1]) for row in pool.photos[v]['adjacent']]] = 1
    # The execution LRU uses pose-specific inputs. Never mix the two caches.
    f = type(expert.model).forward_panorama_per_step
    out,_ = f(expert.model,images,None,images.new_tensor(loc).expand(len(missing),-1,-1),
              types,types.new_full((len(missing),),36),None)
    for v,feat in zip(missing,out.mean(1)):
        pool.photos[v]['rf_image'] = feat.clone()

@torch.inference_mode()
def build(expert, pool, iid, tokens, root, view, fork, signal, t):
    a,b,pa,pb = fork
    groups = [neighborhood(pool,root,u,v,iid) for u,v in [(a,b),(b,a)]]
    nodes = sorted(set.union(*map(set,groups)),key=lambda v:pool.photos[v]['at'])
    assert all(pool.photos[u]['at'] <= pool.clock for u in nodes)
    encode_images(expert,pool,nodes)
    dev=expert.device
    pos=lambda u:pool.photos[u]['position']
    yaw,tilt=(view%12)*math.pi/6,(view//12-1)*math.pi/6
    directed=pool.graph
    # Topology bias uses only witnessed links. No unobserved transit nodes.
    graph=nx.Graph()
    for v in pool.photos:
        graph.add_node(v)
        for u,data in directed[v].items():
            if u in pool.photos:
                graph.add_edge(v,u,weight=data['weight'])
    offsets=nx.single_source_shortest_path_length(graph,root)
    distances=nx.single_source_dijkstra_path_length(graph,root)
    loc=[relative(pos(root),pos(v),yaw,tilt)+[distances.get(v,60)/30,
                                    offsets.get(v,20)/10] for v in nodes]
    pd=[]
    for v in nodes:
        d=nx.single_source_dijkstra_path_length(graph,v)
        pd.append([d.get(u,60.) for u in nodes])
    txt,txt_mask=expert.text(tuple(int(v) for v in tokens[:200]))
    enc=expert.model.global_encoder
    vis=torch.stack([pool.photos[v]['rf_image'] for v in nodes])[None]
    step=torch.zeros((1,len(nodes)),dtype=torch.long,device=dev)
    h=vis+enc.gmap_pos_embeddings(vis.new_tensor([loc]))+enc.gmap_step_embeddings(step)
    bias=enc.sprel_linear(vis.new_tensor([pd]).unsqueeze(-1)).squeeze(-1).unsqueeze(1)
    h=enc.encoder(txt,txt_mask,h,step==0,graph_sprels=bias)[0]
    hop=[[g.get(v,9) for v in nodes] for g in groups]
    fused,glob,local=(dict(signal[k]) for k in ('fused','glob','local'))
    prior=[fused[a],fused[b]]
    assert 0<=prior[0]-prior[1]<4.0001
    route=[]
    for j,(v,path) in enumerate([(a,pa),(b,pb)]):
        xyz=directed.nodes[path[0]].get('position')
        if xyz is None:
            xyz=next(k[2] for k in pool.photos[root]['adjacent'] if k[0]==path[0])
        route.append(loc[nodes.index(v)]+relative(pos(root),xyz,yaw,tilt)[:2]+
                      [len(path)/6, t/15, len(tokens)/100, signal['w'],
                       (glob[v]-glob[None])/20, (local.get(v,local[None])-local[None])/20,
                       float(v in local), (fused[v]-fused[None])/20,
                       len(groups[j])/40])
    cosine=sum(u*v for u,v in zip(route[0][7:9],route[1][7:9]))
    relation=[cosine, pd[nodes.index(a)][nodes.index(b)]/20]
    for radius in (1,2,3):
        p,q=[{k for k,v in g.items() if v<=radius} for g in groups]
        relation.append(len(p&q)/len(p|q))
    # Quantize identically in training and deployment.
    features=dict(text=txt[0].half(),memory=h.half(),anchor=torch.tensor([nodes.index(a),nodes.index(b)]),
                  prior=torch.tensor(prior)-sum(prior)/2,hop=torch.tensor(hop,dtype=torch.long),
                  geometry=torch.tensor(route,dtype=torch.float32),
                  relation=torch.tensor(relation,dtype=torch.float32))
    return features,nodes
