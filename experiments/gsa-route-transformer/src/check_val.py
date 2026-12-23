"""No validation/test inputs. Compare independent rollout implementations on train episodes."""
from fast_val import *
import gsa_eval as orig,random,tempfile
from train_gsa_rt import read,sha
ex=gr.GRExpert('cuda')
net=model.Router();del net.l_read,net.g_read
p=ROOT/'runs/b16-627'
ck=read(p/'latest.json');assert sha(p/ck['file'])==ck['sha256']
net.load_state_dict(torch.load(p/ck['file'],map_location='cpu',weights_only=False)['router'],strict=True)
net.cuda().eval()
scans={}
for r in read(ROOT/'datasets/R2R/annotations/ESA_Dataset/Train/R2R_train_enc.json'):
    scans.setdefault(r['scan'],[]).append(r)
plan=[]
for t in range(8):
    for j,(s,records) in enumerate(list(scans.items())[:4]):
        r=records[t]
        plan.append((j,s,t,str(r['path_id'])+'_0',r['path'],r['heading'],r['instr_encodings'][0]))
with tempfile.TemporaryDirectory() as temp:
    a=ROOT/temp/'a';b=ROOT/temp/'b'
    a.mkdir();b.mkdir()
    start=time.time();print('Batched',rollout(ex,net,plan,a,'test'),time.time()-start)
    start=time.time();print('Single',orig._run(ex,net,b,plan,'test'),time.time()-start)
    aa=list(orig._chunks(a,'test',plan));bb=list(orig._chunks(b,'test',plan))
    assert len(aa)==len(bb)==32
    print('parity physical trajectories',sum(i['paths']==j['paths'] for i,j in zip(aa,bb)),len(aa))
    assert all(i['paths']==j['paths'] and i['score']==j['score'] for i,j in zip(aa,bb))
