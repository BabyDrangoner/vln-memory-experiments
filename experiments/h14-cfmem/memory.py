"""Causal experience graph. Only panoramas recorded on an earlier instruction are returned as K/V."""
import math
import networkx as nx
import numpy as np
import torch
from world import Memory

WIDTH=6

class Experience:
    def __init__(self,world,scan):
        self.mem=Memory(world,scan)
        self.world=world
        self.photo={}
        self.edges=nx.Graph()
        self.last=None

    @torch.inference_mode()
    def acquire(self,event,iid):
        self.mem.acquire(event,iid)
        vp=event['at']
        self.photo[vp]=self.mem.observe(vp,event['real_view'])[0]
        assert self.photo[vp].shape==(768,)
        self.edges.add_node(vp)
        for other,_,xyz in event['visible']:
            self.edges.add_edge(vp,other,weight=math.dist(event['position'],xyz))

    def fields(self,root,pair,visited,iid,sim):
        assert len(set(pair))==2 and root in visited
        idx={v:i for i,v in enumerate(self.photo)}
        assert sim.shape==(5,len(idx)) and np.isfinite(sim).all()
        z=(sim-sim.mean(1,keepdims=True))/np.maximum(.03,sim.std(1,keepdims=True))
        z=z.clip(-3.,3.)
        groups=[];prior=np.zeros((2,WIDTH),np.float32)
        for j,source in enumerate(pair):
            assert source in idx and self.mem.photos[source][3]!=iid and source not in visited
            used=set(visited)|set(pair)
            wave={source};choices=[]
            for h in range(5):
                if not wave:break
                used.update(wave)
                for v in sorted(wave):
                    if self.mem.photos[v][3]!=iid:
                        s=float(z[h,idx[v]])
                        choices.append((v,h,s))
                wave={v for u in wave for v in self.edges[u] if v in idx and v not in used}
            # Keep the anchor and the five strongest hits in its forward neighborhood.
            rest=sorted(choices[1:],key=lambda c:(.3*c[1]-c[2],c[0]))
            chosen=[choices[0]]+rest[:WIDTH-1]
            groups.append([v for v,h,s in chosen])
            for i,(v,h,s) in enumerate(chosen):prior[j,i]=s-.25*h
        return groups,prior

    @torch.inference_mode()
    def encode(self,iid,tokens,prefix,pair,sim=None):
        if sim is None:sim,_=self.mem.query(prefix,tokens)
        root,view=prefix[-1]
        groups,prior=self.fields(root,pair,{k for k,_ in prefix},iid,sim)
        # Stable ordering means that exchanging A and B simply permutes the two outputs.
        nodes=[root]+sorted(set(groups[0]+groups[1]))
        assert all(v in self.photo and self.mem.photos[v][3]!=iid for v in nodes[1:])
        ids={v:j+1 for j,v in enumerate(nodes)}
        where=np.zeros((2,WIDTH),np.int64)
        for i,group in enumerate(groups):
            for j,v in enumerate(group):where[i,j]=ids[v]
        n=len(nodes)+1
        # All pair distances use exclusively recorded edges between acquired panoramas.
        old=self.edges.subgraph(self.photo)
        d=np.zeros((n,n),np.float32)
        for i,u in enumerate(nodes,1):
            dist,paths=nx.single_source_dijkstra(old,u,weight='weight')
            for j,v in enumerate(nodes,1):d[i,j]=dist[v]
            if i==1:steps={k:len(paths[k])-1 for k in nodes}
        pos=np.zeros((n,7),np.float32);pos[0,1]=pos[0,3]=1.
        for j,v in enumerate(nodes,1):
            dx,dy,dz=np.subtract(self.mem.photos[v][2],self.mem.photos[root][2])
            length=max(1.e-8,math.sqrt(dx*dx+dy*dy+dz*dz))
            a=math.atan2(dx,dy)-(view%12)*math.pi/6
            b=math.asin(dz/length)-(view//12-1)*math.pi/6
            pos[j]=[math.sin(a),math.cos(a),math.sin(b),math.cos(b),length/30.,d[1,j]/30.,steps[v]/10.]
        vln=self.world.m
        exp=vln.exp_encoder
        t=self.mem.tensor
        if self.last is None or self.last[0]!=iid:
            inp=t(list(tokens)[:200],torch.long)
            attn=torch.ones_like(inp,dtype=torch.bool)
            self.last=(iid,vln.forward_text(inp,attn),attn)
        _,text,mask=self.last
        images=torch.stack([torch.zeros_like(self.photo[root])]+[
            self.mem.observe(root,view)[0]]+[self.photo[v] for v in nodes[1:]])[None]
        step=t([0,len(prefix)]+[0]*(n-2),torch.long)
        types=t([0,1]+[2]*(n-2),torch.long)
        inputs=images+exp.gmap_step_embeddings(step)+exp.node_type_embeddings(types)+exp.gmap_pos_embeddings(t(pos))
        rel=exp.sprel_linear(t(d).unsqueeze(3)).squeeze(3).unsqueeze(1)
        emb=exp.encoder(text,mask,inputs,torch.ones_like(step,dtype=torch.bool),graph_sprels=rel)[0]
        places=t(where,torch.long)[0]
        valid=places.ne(0)
        values=emb[places].masked_fill(~valid[:,:,None],0.)
        return dict(memory=values.half(),valid=valid,prior=t(prior)[0]),groups
