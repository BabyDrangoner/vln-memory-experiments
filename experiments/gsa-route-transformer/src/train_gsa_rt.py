"""GSA-R2R DAgger, B4 teacher and B4 sampled trajectories from alternating sources."""
from batch import *
from gr import GRExpert
from model import Router
import hashlib,json,time,argparse,os,sys,fcntl
B=4
FIT=ROOT/'fit'
SOURCES=('train_fit','aug_fit')
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def emit(p,obj):
 tmp=p.with_suffix('.writing')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False))
 os.replace(tmp,p)

class Stream:
 def __init__(self,name,identity):
    file=FIT/(name+'.pkl')
    assert sha(file)==identity[name]['sha256']
    self.r,self.ids,self.offset,self.idx=pickle.loads(file.read_bytes())
    self.N=len(self.idx)
    self.pos=self.N
    self.perm=None
 def draw(self,n):
    res=[]
    while len(res)<n:
        if self.pos>=self.N:
            self.pos=0;self.perm=np.random.permutation(self.N).astype(np.int32)
        j=self.perm[self.pos];self.pos+=1
        s,path,h=self.r[self.idx[j]]
        res.append((s,path,h,self.ids[self.offset[j]:self.offset[j+1]]))
    return res
 def state(self):return self.pos,self.perm
 def load(self,d):self.pos,self.perm=d

class Learner:
 def __init__(self,seed):
    self.ex=GRExpert('cuda')
    self.model=self.ex.model.eval().requires_grad_(False)
    self.net=Router()
    del self.net.l_read,self.net.g_read
    self.net.cuda().train()
    assert sum(p.numel() for p in self.net.parameters())==1864129
    self.opt=torch.optim.AdamW(self.net.parameters(),lr=1e-5,weight_decay=.01,fused=True)
    identity=read(FIT/'identity.json')
    self.streams=[Stream(s,identity) for s in SOURCES]
    for name in ('distances.pkl','images.npy','views.json'):assert sha(FIT/name)==identity[name]
    self.dist=pickle.loads((FIT/'distances.pkl').read_bytes())
    self.images=asgpu(np.load(FIT/'images.npy'))
    self.views=read(FIT/'views.json')
    self.geom={}
    hashes=read(ROOT/'geom/train-ready.json')['hashes']
    for s in self.dist:
        file=ROOT/'geom'/(s+'.pkl')
        assert sha(file)==hashes[s]
        self.geom[s]=pickle.loads(file.read_bytes())
    self.config=dict(seed=seed,pretrained=self.ex.identity,train_assets=identity,train_geometry=hashes,
        revision='690e4d0ec77264d1d20f8380e3198ba24a6f995b',router='stage3 fresh, independent of IR2R',batch=B,
        encoders='GR-DUET frozen',optimizer='AdamW',lr=1e-5,wd=.01,dropout=.4,ml_weight=.2,algorithm='DAgger',
        source={p.name:sha(p) for p in (ROOT/'src').glob('*.py') if p.name in ('gr.py','batch.py','model.py','train_gsa_rt.py','evaluate.py','prepare_train.py','geometry.py','collector.py')},
        data_manifest=sha(ROOT/'gsa-data.json'),max_steps=40000,trajectory_steps=15,train_precision='FP16 autocast frozen encoder, FP32 router')
 def update(self,step):
    stream=self.streams[(step-1)%2];examples=stream.draw(B*2)
    states=[State(self.ex.graph_type,s,p[0],h) for s,p,h,_ in examples]
    ctx_f=self.model
    hist=torch.zeros((2*B,15,16,768),device='cuda')
    self.opt.zero_grad(set_to_none=True)
    seq=[];labels=[];weights=[];live=list(range(2*B))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        ctx,tm=text_emb(ctx_f,[r[3] for r in examples])
    for t in range(15):
        active=[];image_idx=[];target=[]
        for j in live:
            s=states[j]; s.enter(self.geom[s.scan][s.v],t)
            image_idx.append(self.views[s.scan+'_'+s.v])
            active.append(s)
            target.append(s.target(self.dist,examples[j][1],j<B,t))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            x=features(ctx_f,active,self.images[asgpu(np.array(image_idx))],ctx,tm,hist,live,t,.4)
        with torch.no_grad():
            logits=self.net(x)['f'].masked_fill(~x['gm'],-torch.inf)
            acts=(logits-torch.empty_like(logits).exponential_().log()).argmax(1).tolist()
        seq.append(x);labels.extend(target)
        weights.extend([.2 if j<B else 1. for j in live])
        keep=[]
        for j,a,y in zip(live,acts,target):
            if j<B:a=y
            if y and a and t<14:
                s=states[j];s.move(s.acts[a]);keep.append(j)
        live=keep
        if not live:break
    x=stack_batches(seq)
    logits=self.net(x)['f'].masked_fill(~x['gm'],-torch.inf)
    y=asgpu(np.array(labels))
    ce=F.cross_entropy(logits,y,reduction='none')
    loss=ce.dot(asgpu(np.array(weights,np.float32)))/B
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(self.net.parameters(),40.,error_if_nonfinite=True)
    self.opt.step()
    return [float(loss.detach()),float(ce.detach().mean()),float((logits.argmax(1)==y).float().mean()),len(labels),float(norm)]
 def save(self,out,i,elapsed):
    obj=dict(config=self.config,step=i,elapsed=elapsed,router=self.net.state_dict(),optimizer=self.opt.state_dict(),
       random=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
       stream=[v.state() for v in self.streams])
    dest=out/f'iter-{i:05d}.pt';tmp=dest.with_suffix('.partial')
    if dest.exists():raise FileExistsError(dest)
    with tmp.open('wb') as h:
        torch.save(obj,h);h.flush();os.fsync(h.fileno())
    digest=sha(tmp)
    tmp.replace(dest)
    rec=dict(step=i,file=dest.name,sha256=digest,bytes=dest.stat().st_size)
    emit(dest.with_suffix('.json'),rec);emit(out/'latest.json',rec)
 def resume(self,path,digest):
    assert digest and sha(path)==digest
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert self.config==ck['config'],'Training identity differs'
    self.net.load_state_dict(ck['router'],strict=True)
    self.opt.load_state_dict(ck['optimizer'])
    for obj,v in zip(self.streams,ck['stream'],strict=True):obj.load(v)
    random.setstate(ck['random']);np.random.set_state(ck['numpy'])
    torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['gpu'])
    return ck['step'],ck['elapsed']

def main():
 assert __debug__
 pa=argparse.ArgumentParser()
 pa.add_argument('--seed',type=int,default=627)
 pa.add_argument('--out',type=Path,required=True)
 pa.add_argument('--resume',type=Path);pa.add_argument('--sha')
 pa.add_argument('--end',type=int,default=40000)
 args=pa.parse_args()
 assert args.end<=40000 and bool(args.resume)==bool(args.sha)
 out=args.out;out.mkdir(exist_ok=bool(args.resume),parents=True)
 lock=(out/'train.lock').open('a')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 print('loading',args,flush=True)
 learner=Learner(args.seed); start,elapsed=0,0.
 if args.resume:
    start,elapsed=learner.resume(args.resume,args.sha)
    if (out/'latest.json').exists():assert read(out/'latest.json')['step']==start
 else:
    emit(out/'config.json',learner.config)
 if not (out/'config.json').exists():emit(out/'config.json',learner.config)
 print('training',start,'to',args.end,flush=True)
 begin=time.monotonic();window=[]
 for i in range(start+1,args.end+1):
    window.append(learner.update(i))
    spent=time.monotonic()-begin
    if i in (1,2,5,10) or i%50==0 or i==args.end:
        record=dict(step=i,elapsed=elapsed+spent,sec_per_step=spent/(i-start),gpu_mb=torch.cuda.max_memory_allocated()/2**20)
        record.update(zip(['loss','cross_entropy','accuracy','states','grad_norm'],np.mean(window,axis=0).tolist()))
        print(json.dumps(record),flush=True)
        emit(out/'progress.json',record)
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        window=[]
    if i in (10,100,500) or i%1000==0 or i==args.end:learner.save(out,i,elapsed+spent)
 print('finished',i,flush=True)
if __name__=='__main__':main()
