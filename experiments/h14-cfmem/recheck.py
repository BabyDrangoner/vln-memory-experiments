"""Evaluate the follow-up using the original fixed policy, checking frozen invariants."""
import torch
from data import save,read,sha
from replay import WORK,FIT,HERE,outcome,restore,infer,train,FROZEN
from direction import Direction

RUN=WORK/'fit3/refit'
ARCH='fc6728d5b2eb1afa8c71afa1ef2578f9ed04c99bdb86ef32e3e6c8de5f89049b'
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert sha(FIT/'frozen.json')==FROZEN and sha(RUN/'frozen.json')==ARCH
    f=read(RUN/'frozen.json')
    assert all(sha(RUN/k)==v for k,v in f['files'].items())
    cfg=read(RUN/'recipe.json')
    assert all(sha(HERE/k)==v for k,v in cfg['code'].items())
    assert cfg['base']==FROZEN and cfg['live']['threshold']==train.LIVE['threshold']
    report={'source':sha(__file__),'frozen':ARCH}
    for panel in ['discovery','confirm']:
        X,Y,D,rows=train.load(panel,'train_dev')
        prev=read(WORK/(panel+'-detail.json'))
        output={};detail={}
        for mode in cfg['arms']+['shuffle','mute']:
            records=[]
            for seed in cfg['seeds']:
                arm=mode if mode in cfg['arms'] else 'address'
                key=f'{arm}-{seed}';path=RUN/(key+'.pt')
                assert sha(path)==f['training'][key]['sha']
                ckpt=torch.load(path,map_location='cpu',weights_only=False)
                assert ckpt['identity']==f['recipe'] and ckpt['seed']==seed and ckpt['arm']==arm
                net=Direction().eval()
                net.load_state_dict(ckpt['model'],strict=True)
                base=restore('off',seed,read(FIT/'frozen.json'))
                assert all(torch.equal(v,ckpt['model']['base.'+k]) for k,v in base.state_dict().items())
                pred,_=net(X,mode);p,d=base(X,'off')
                assert torch.equal(pred[:,[0,3]],p[:,[0,3]])
                torch.testing.assert_close(pred[:,1:3].exp().sum(1),p[:,1:3].exp().sum(1),rtol=0,atol=3.e-7)
                assert ((pred[:,2]-pred[:,1])-(p[:,2]-p[:,1])).abs().amax()<1.50001
                scores,diag=infer(net,X,Y,D,mode)
                fixed,actions=outcome(rows,scores,cfg['live']['threshold'])
                if mode=='mute':assert [a[:2] for a in actions]==[a[:2] for a in prev[f'off-{seed}']['actions']]
                records.append(dict(seed=seed,fixed=fixed,diagnostics=diag))
                detail[f'{mode}-{seed}']=dict(scores=scores,actions=actions)
            print(panel,mode,[(z['fixed']['successes'],z['fixed']['switches'],round(z['fixed']['spl'],3)) for z in records])
            output[mode]=dict(seeds=records)
        save(WORK/(panel+'-refined.json'),detail)
        report[panel]=dict(arms=output,detail=sha(WORK/(panel+'-refined.json')))
    save(WORK/'refined.json',report)
if __name__=='__main__':main()
