"""Mac replay of the frozen WSL arms. First accepted intervention ends the native prefix."""
from pathlib import Path
from statistics import mean
import sys
import torch
import train
from data import read,save,sha
from value import Value

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=ROOT/'outputs/h14-cfmem-20261213'
FIT=WORK/'fit1/fit'
train.CACHE=WORK/'prep1/features'
BASE=ROOT/'outputs/h14-counter-20261213/check2/model/branch.pt'
FROZEN='feeb86e596a4c2fa73e63377c66c019a00d7335cf3080f4e20c23cd6d792e353'
ARMS={'unlinked':('unlinked','unlinked'),'off':('off','off'),'all':('all','all'),
      **{k:('exclusive',k) for k in ['exclusive','shuffle','noalign','nokey']},
      'mute':('exclusive','off')}
def restore(arm,seed,lock):
    name=f'{arm}-{seed}'
    path=FIT/(name+'.pt')
    assert sha(path)==lock['training'][name]['sha']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['arm']==arm and state['seed']==seed and state['identity']==lock['recipe']
    assert state['epoch']==16 and state['step']==896
    net=Value().eval()
    net.load_state_dict(state['model'],strict=True)
    if arm=='off' and seed==417:
        # Compare all 19 trained tensors, not just the final metrics.
        old=torch.load(BASE,map_location='cpu',weights_only=True)
        assert all(torch.equal(v,state['model'][k]) for k,v in old.items())
    return net

@torch.inference_mode()
def infer(net,X,Y,D,mode):
    pred,delta=net(X,mode)
    p=pred.softmax(-1)
    if mode!='shuffle':
        swapped={k:(v.flip(1) if k not in ('context','rotation') else v) for k,v in X.items()}
        other,neg=net(swapped,mode)
        torch.testing.assert_close(other,pred[:,[0,2,1,3]],rtol=0,atol=3.e-6)
        torch.testing.assert_close(neg,-delta,rtol=0,atol=3.e-6)
    score=p[:,2].double()-p[:,1].double()+train.LIVE['weight']*delta.double()
    eligible=(X['context'][:,0]>=0)&X['side'][:,1,15].bool()
    assert torch.isfinite(score).all()
    brier=(p-torch.nn.functional.one_hot(Y,4)).square().sum(1)
    changed=(Y==1)|(Y==2)
    diagnostics=dict(brier=float(brier.mean()),mae=float((D-delta).abs().mean()),
                     direction=int(((p[changed,2]>p[changed,1])==(Y[changed]==2)).sum()),
                     decisive=int(changed.sum()),eligible=int(eligible.sum()))
    return list(zip(score.tolist(),eligible.tolist())),diagnostics

def outcome(rows,scores,threshold):
    n=len(rows);tot=rescued=lost=spl=ne=meters=0
    changes=[]
    for r in rows:
        a=r['score'];b=a
        for t in r['trials']:
            v,ok=scores[t['j']]
            if not ok or v<threshold:continue
            b=t['second']
            diff=b['success']-a['success']
            rescued+=int(diff>0);lost+=int(diff<0)
            changes.append([r['iid'],t['t'],v,diff,b['spl']-a['spl']])
            break
        tot+=b['success'];spl+=b['spl'];ne+=b['ne'];meters+=b['meters']
    return dict(n=n,successes=tot,sr=100*tot/n,spl=100*spl/n,ne=ne/n,meters=meters/n,
                switches=len(changes),rescued=rescued,lost=lost),changes

def study(name,lock,recipe,chosen=None):
    X,Y,D,rows=train.load(name,'train_dev')
    out={};files={};thresholds={}
    native,_=outcome(rows,[(0.,False)]*len(Y),.01)
    for k,(arm,mode) in ARMS.items():
        records=[];trials={}
        for seed in recipe['seeds']:
            model=restore(arm,seed,lock)
            scores,diag=infer(model,X,Y,D,mode)
            records.append((scores,diag))
        if chosen is None:
            for t in recipe['grid']:
                stats=[outcome(rows,s,t)[0] for s,_ in records]
                trials[t]=[mean(z[key] for z in stats) for key in ['successes','spl']]
            thresholds[k]=max(trials,key=lambda t:(*trials[t],t))
        else:thresholds[k]=chosen[k]
        runs=[]
        for seed,(scores,diag) in zip(recipe['seeds'],records):
            fixed,actions=outcome(rows,scores,train.LIVE['threshold'])
            tuned,_=outcome(rows,scores,thresholds[k])
            runs.append(dict(seed=seed,fixed=fixed,discovery_rule=tuned,diagnostics=diag))
            files[f'{k}-{seed}']=dict(actions=actions,scores=scores)
        out[k]=dict(seeds=runs,grid=trials,threshold=thresholds[k])
        print(name,k,[r['fixed']['successes'] for r in runs],thresholds[k])
    save(WORK/(name+'-detail.json'),files)
    return dict(panel=name,baseline=native,pairs=len(Y),arms=out,thresholds=thresholds,
                source=sha(train.CACHE/(name+'.json')),detail=sha(WORK/(name+'-detail.json')))

def main():
    torch.set_num_threads(1)
    assert sha(FIT/'frozen.json')==FROZEN
    lock=read(FIT/'frozen.json');recipe=read(FIT/'recipe.json')
    assert all(sha(FIT/k)==v for k,v in lock['files'].items())
    assert all(sha(HERE/k)==v for k,v in recipe['code'].items())
    assert recipe['live']==train.LIVE
    if sys.argv[1]=='discovery':
        dev=study('discovery',lock,recipe)
        save(WORK/'choice.json',dict(frozen=FROZEN,code=sha(__file__),dev=dev))
        print(sha(WORK/'choice.json'))
    else:
        assert sys.argv[1]=='confirm' and sys.argv[2]==sha(WORK/'choice.json')
        choice=read(WORK/'choice.json')
        assert choice['code']==sha(__file__) and choice['frozen']==FROZEN
        result=study('confirm',lock,recipe,choice['dev']['thresholds'])
        save(WORK/'confirm.json',dict(choice=sys.argv[2],dev=result))
if __name__=='__main__':main()
