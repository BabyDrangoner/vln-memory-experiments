"""Post-hoc cross of train/inference landmark priors with value and alignment controls."""
import torch
from replay import WORK,HERE,FIT,FROZEN,infer,restore,train,outcome
from data import read,sha,save
from value import Value

RUN=WORK/'fit4/without_prior'

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    old=read(FIT/'frozen.json');new=read(RUN/'frozen.json')
    assert sha(FIT/'frozen.json')==FROZEN
    assert sha(RUN/'recipe.json')==new['recipe']
    cfg=read(RUN/'recipe.json')
    assert cfg['base']==FROZEN and all(sha(HERE/k)==v for k,v in cfg['code'].items())
    summary=dict(frozen=sha(RUN/'frozen.json'),source=sha(__file__))
    for panel in ('discovery','confirm'):
        X,Y,D,rows=train.load(panel,'train_dev')
        removed=dict(X,odds=torch.zeros_like(X['odds']))
        ref=read(WORK/(panel+'-detail.json'))
        results={}
        for seed in cfg['seeds']:
            path=RUN/f'nokey-{seed}.pt'
            assert sha(path)==new['training'][str(seed)]['sha']
            state=torch.load(path,weights_only=False,map_location='cpu')
            assert state['seed']==seed and state['arm']=='nokey' and state['identity']==new['recipe']
            net=Value().eval()
            net.load_state_dict(state['model'],strict=True)
            for name,model in [('trained_with',restore('exclusive',seed,old)),('trained_without',net)]:
                p,s,a=model(removed,'exclusive',trace=True)
                _,_,b=model(removed,'shuffle',trace=True)
                assert torch.equal(a,b)
                q,t=model(X,'nokey')
                assert torch.equal(p,q) and torch.equal(s,t)
                for mode in ('exclusive','shuffle','noalign','off'):
                    scores,diag=infer(model,removed,Y,D,mode)
                    fixed,actions=outcome(rows,scores,.01)
                    if mode=='exclusive' and name=='trained_with':
                        expected=ref[f'nokey-{seed}']
                        assert [a[:2] for a in actions]==[a[:2] for a in expected['actions']]
                        error=max(abs(a[0]-b[0]) for a,b in zip(scores,expected['scores']))
                        assert error<2.e-6,error
                        diag['cpu_rounding_max']=error
                    results.setdefault(name+'_'+mode,dict(seeds=[]))['seeds'].append(dict(seed=seed,fixed=fixed,diagnostics=diag))
        summary[panel]=dict(arms=results)
    save(WORK/'controls.json',summary)
    for k in results:
        print(k,[sum(summary[p]['arms'][k]['seeds'][i]['fixed']['successes'] for p in ['discovery','confirm']) for i in range(3)])
if __name__=='__main__':run()
