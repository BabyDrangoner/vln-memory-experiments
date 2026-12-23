from batch import *
from gr import GRExpert
from model import Router
import evaluate
from planner import Pool
from pathlib import Path
import json
torch.manual_seed(627)
expert=GRExpert('cuda')
print(expert.identity,flush=True)
net=Router().eval().cuda()
del net.g_read,net.l_read
tokens=[];views=json.loads((ROOT/'fit/views.json').read_bytes())
records=json.loads((ROOT/'datasets/R2R/annotations/ESA_Dataset/Train/R2R_train_enc.json').read_bytes())[:4]
hist=torch.zeros((4,15,16,768),device='cuda')
states=[]
for i,r in enumerate(records):
    states.append(State(expert.graph_type,r['scan'],r['path'][0],r['heading']))
    tokens.append(r['instr_encodings'][0])
geoms={r['scan']:pickle.loads((ROOT/'geom'/(r['scan']+'.pkl')).read_bytes()) for r in records}
imgs=np.load(ROOT/'fit/images.npy',mmap_mode='r')
ctx,mask=text_emb(expert.model,tokens)
with torch.inference_mode(), evaluate.intercept(expert.model,net,3) as info:
    for t in range(3):
        raw=[];oracle=[]
        for i,s in enumerate(states):
            photo=geoms[s.scan][s.v];s.enter(photo,t)
            raw.append(imgs[views[s.scan+'_'+s.v]])
            p=Pool(s.scan,'test');p.photos[s.v]={'position':photo[0],'adjacent':photo[1]}
            ob=p.virtual_ob(s.v,s.view,'check',tokens[i])
            result=expert.scores(ob,expert.observe(i,t,ob))
            assert list(result)==s.acts
            oracle.append(np.asarray(list(result.values())))
        x=features(expert.model,states,asgpu(np.asarray(raw)),ctx,mask,hist,range(4),t,0)
        z=net(x)['f'].cpu().numpy()
        print('teacher',t,'max_diff',[np.abs(v-z[i,:len(v)]).max() for i,v in enumerate(oracle)],flush=True)
        for i,s in enumerate(states):
            assert np.abs(oracle[i]-z[i,:len(oracle[i])]).max()<.01
            if t<2:s.move(records[i]['path'][t+1])
print(info)
