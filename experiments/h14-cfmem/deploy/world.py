"""Memoir source model, read-only history of observations. No Memoir navigation head."""
import hashlib,math,os,sys
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F

HOME=Path.home()
REPO=HOME/'projects/Memoir'
WEIGHTS=HOME/'projects/memoir-smoke-20261022/datasets/R2R/outputs/ir2r_result/ckpts/best_val_unseen'
DATA=REPO/'datasets/R2R'
IMAGES=DATA/'features/clip_vit-b16_mp3d_hm3d_gibson.hdf5'
CFG=HOME/'runs/memoir-4060-target806-20261205/scalevln/bert-config.json'
ASSETS={'weights':WEIGHTS,'features':IMAGES,'cfg':CFG,'model':REPO/'vlnbert/vilmodel.py',
        't5':REPO/'pretrain/config/t5_config.json','ops':REPO/'utils/ops.py'}
STEPS=5

def sha(p):
    with open(p,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def identity():
    ids={k:sha(v) for k,v in ASSETS.items()}
    assert ids['weights']=='8c91d263e806ca0e478fdb13d0a8489576fd3d4bd82d313de277e87c6dcb109d'
    assert ids['features']=='ea3142b464428771539548237826b389162818477c3952358b19be11ab33bf56'
    return ids

def angle(y,e):
    return [math.sin(y),math.cos(y),math.sin(e),math.cos(e),1.,1.,1.]

class World:
    def __init__(self,device='cuda'):
        from transformers import BertConfig
        from vlnbert.vilmodel import GlocalTextPathNavCMT
        self.device=device
        cfg=BertConfig.from_json_file(str(CFG))
        cfg.update(dict(world_model_type='tssm',max_action_steps=100,image_feat_size=512,
             angle_feat_size=4,obj_feat_size=0,obj_loc_size=3,num_l_layers=9,num_pano_layers=2,
             num_x_layers=4,graph_sprels=True,glocal_fuse=True,fix_lang_embedding=False,
             fix_pano_embedding=False,fix_local_branch=False,update_lang_bert=True,
             output_attentions=True,pred_head_dropout_prob=.1,use_lang2visn_attn=False))
        old=Path.cwd()
        try:
            os.chdir(REPO)
            model=GlocalTextPathNavCMT(cfg)
        finally:os.chdir(old)
        assert not model.stoch_discrete
        raw=torch.load(WEIGHTS,map_location='cpu',weights_only=True)['vln_bert']['state_dict']
        weights={k.removeprefix('module.').removeprefix('vln_bert.'):v for k,v in raw.items()}
        model.load_state_dict(weights,strict=True)
        model.requires_grad_(False).eval()
        # Move only the used submodules to the device.
        for name in ('embeddings','lang_encoder','img_embeddings','lang_init','prior','posterior',
                     'to_vis_embed','to_reward','obs_transform'):
            getattr(model,name).to(device)
        self.m=model
        self.source=h5py.File(IMAGES,'r')

    def close(self):self.source.close()

class Memory:
    def __init__(self,world,scan):
        self.world=world;self.scan=scan
        self.photos={};self.keys=[];self.cache={}

    def tensor(self,x,dtype=torch.float32):
        return torch.as_tensor(x,dtype=dtype,device=self.world.device).unsqueeze(0)

    @torch.inference_mode()
    def acquire(self,event,iid):
        assert event['event']=='physical_panorama' and event['stamp']==len(self.photos)+1
        node=event['at']
        assert node not in self.photos
        # This is the *only* B16 feature read. Same scan, viewpoint and time as H14.
        raw=self.world.source[self.scan+'_'+node][:].astype(np.float32)
        assert raw.shape==(36,512)
        raw.setflags(write=False)
        self.photos[node]=(raw,event['visible'],event['position'],iid)
        obs=self.observe(node,event['real_view'])
        self.keys.append(F.normalize(self.world.m.forward_transform(obs),dim=-1))

    @torch.inference_mode()
    def observe(self,node,view):
        raw,visible,pos,_=self.photos[node]
        if (node,view) in self.cache:return self.cache[node,view]
        views=[];loc=[];unit=math.pi/6
        for k,idx,xyz in visible:
            dx,dy,dz=(a-b for a,b in zip(xyz,pos))
            views.append(idx)
            loc.append(angle(math.atan2(dx,dy)-(view%12)*unit,
                             math.atan2(dz,math.hypot(dx,dy))-(view//12-1)*unit))
        for j in range(36):
            if j not in views:
                views.append(j)
                loc.append(angle((j%12-view%12)*unit,(j//12-view//12)*unit))
        m=self.world.m
        nav=[1]*len(visible)+[0]*(len(views)-len(visible))
        ctx,mask=m.forward_panorama_per_step(self.tensor(raw[views]),None,self.tensor(loc),
               self.tensor(nav,torch.long),self.tensor(len(views),torch.long),None)
        assert mask.all()
        value=ctx.mean(1)
        self.cache[node,view]=value
        return value

    @torch.inference_mode()
    def query(self,observations,tokens):
        m=self.world.m
        ids=self.tensor(list(tokens)[:200],torch.long)
        mask=torch.ones_like(ids,dtype=torch.bool)
        text=m.forward_text(ids,mask)
        kv=None
        # Mean of the diagonal Gaussian instead of a sampled latent, no RNG dependence.
        for j,(node,view) in enumerate(observations):
            obs=self.observe(node,view)
            if j==0:deter=m.lang_init(text[:,0])
            else:_,deter,kv=m.prior(state,text,mask,kv)
            z=m.posterior(deter,obs).chunk(2,-1)[0]
            state=torch.cat([z,deter],-1)[:,None]
        futures=[]
        for _ in range(STEPS):
            raw,deter,kv=m.prior(state,text,mask,kv)
            state=torch.cat([raw.chunk(2,-1)[0],deter],-1)[:,None]
            futures.append(state)
        predicted=m.forward_reconstruct(torch.cat(futures,dim=1))
        # [5, N]. Keys are Memoir observation embeddings of physically acquired panoramas.
        sim=F.normalize(predicted['img_embed'][0],dim=-1)@torch.cat(self.keys,dim=0).T
        reward=predicted['reward'].view(STEPS)
        return sim.float().cpu().numpy(),reward.float().cpu().numpy()
