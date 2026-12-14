"""Closed-loop cross-memory. No outcome records, cached test features or extra sensor actions."""
from pathlib import Path
import torch
from cross import CrossMemory
from paired import HORIZON, confidence, inputs, tensors
from evidence import encode, geometry
from value import Value
import copy
from memory import Experience
from world import World,identity,sha

class Engine:
    def __init__(self,expert,cfg):
        self.expert=expert;self.cfg=cfg
        assert all(sha(Path(__file__).with_name(k))==v for k,v in cfg['code'].items())
        path=Path(__file__).with_name('deploy.pt')
        assert sha(path)==cfg['weights_sha'] and sha(path.with_name('world.py'))==cfg['world_sha']
        assert identity()==cfg['assets']
        self.value=Value().eval()
        self.value.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        path=path.with_name('teacher.pt')
        assert sha(path)==cfg['teacher']
        self.net=CrossMemory().cuda().eval()
        self.net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True),strict=True)
        self.world=World()
        self.world.m.exp_encoder.cuda().eval()
        self.last_layer=expert.model.global_encoder.encoder.x_layers[-1]
        def capture(_,args,out):
            self.states=out[0]
        self.last_layer.visn_self_att.register_forward_hook(capture)
    def acquire(self,pool,event,iid):
        if not hasattr(pool,'experience'):
            assert pool.clock==1
            pool.experience=Experience(self.world,pool.scan)
        pool.experience.acquire(event,iid)
        assert list(pool.photos)==list(pool.experience.photo)
    @torch.inference_mode()
    def decide(self,pool,iid,tokens,events,fork,logits,graph,reader,active,signals,origins,physical):
        a,b=fork[:2]
        prefix=[(e['virtual_vp'],e['virtual_heading_view']) for e in events if e['event']=='memory_forward']
        assert all(pool.photos[v]['origin_iid']!=iid for v in (a,b))
        data,groups=pool.experience.encode(iid,tokens,prefix,[a,b])
        features={k:v[None] for k,v in data.items()}
        expert=self.expert
        args=self.expert.current_nav_args
        old=self.expert.current_nav_output
        keys=args[8][0];ids=[keys.index(a),keys.index(b)]
        assert all(ids) and not args[7][0,ids].any()
        features['original']=old['fused_logits'][:,ids]

        d={k:v.cpu() for k,v in encode(self.net,self.states[:,ids],features).items()}
        config=self.cfg
        a, b, one, two = fork
        t = len(origins) - 1
        clock = pool.clock
        lru = tuple(pool.pose_lru)
        assert len(signals) == len(origins) and not active and reader.permitted is None
        root = origins[-1]
        raw = dict(signals[-1]["fused"])
        record = dict(t=t, a=a, b=b, origin=root, first_path=one, second_path=two,
                      clock=clock, physical=physical, words=len(tokens), gap=raw[a]-raw[b])
        bank = {node: (p["position"], {adj[0] for adj in p["adjacent"]})
                for node, p in pool.photos.items()}

        def preview(node):
            shadow = copy.deepcopy(graph)
            prev = root
            trace = []
            for step in range(t + 1, min(t + HORIZON + 1, 15)):
                if node not in bank:
                    break
                segment = shadow.graph.path(prev, node)
                before = segment[-2] if len(segment) > 1 else prev
                view = pool.graph[before][node]["point"]
                photo = pool.photos[node]
                assert photo["at"] <= clock and not photo["raw"].flags.writeable
                key = (photo["at"], view)
                ob = pool.virtual_ob(node, view, iid, tokens)
                # Same update as Expert.observe, without assigning the live expert's slot.
                shadow.update_graph(ob)
                shadow.node_step_ids[node] = step + 1
                active.update(key=key, preview=True)
                reader.permitted = (pool.scan + "_" + node, photo["raw"])
                try:
                    logits = expert.scores(ob, shadow)
                finally:
                    reader.permitted = None
                assert len(signals) == t + 2 and not active
                evidence = signals.pop()
                assert dict(evidence["fused"]) == logits
                trace.append(dict(t=step, v=node, stamp=photo["at"], source=photo["origin_iid"],
                                  view=view, physical=physical, hit=key in pool.pose_lru,
                                  segment=segment, evidence=evidence))
                winner, prob = confidence(logits)
                shadow.node_stop_scores[node] = prob[None]
                if winner is None:
                    break
                prev, node = node, winner
            return trace

        branches = [preview(a), preview(b)]
        assert pool.clock == clock and tuple(pool.pose_lru) == lru and len(signals) == t + 1
        futures = [[(row["v"], row["evidence"]) for row in branch] for branch in branches]
        features = inputs(record, bank, signals, origins, futures, len(tokens))

        d.update(geometry([(groups,[[v for v,_ in seq] for seq in futures])],'cpu'))
        d.update(zip(['preview','mask','match','side','context'],tensors([features],'cpu')))
        pred,delta,attention=self.value(d,config['mode'],trace=True)
        p=pred.softmax(-1)[0].tolist()
        score=p[2]-p[1]+config['weight']*delta.item()
        eligible=bool(features[4][0]>=0 and features[3][1,15])
        return dict(record,branches=branches,p=p,spl_delta=delta.item(),score=score,
                    eligible=eligible,switch=eligible and score>=config['threshold'],
                    neighbors=groups,exclusive=d['exclusive'][0].tolist(),attention=attention[0].tolist())
