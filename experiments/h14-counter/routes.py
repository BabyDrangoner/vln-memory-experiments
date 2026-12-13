"""Ablate frozen encoders, exchange, routing and horizon. This does not evolve the next item's memory."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'outputs/h14-counter-20261213'
run=root/'train2'
sys.path.insert(0,str(run))
from train import ForkNet,panel,sha,read,save,predict,prepare,WEIGHT,replay,torch
from collections import Counter
torch.set_num_threads(1)

def masked(rows,values,gate):
    s=iter(values);out=[]
    for r in rows:
        for item in r['items']:
            _,_,_,side,context=item['inputs']
            score=next(s)
            forward=bool(context[0]>=0)
            ended=bool(side[1,15])
            ok={'none':True,'forward':forward,'complete':ended,'forward_complete':forward and ended}[gate]
            out.append(score if ok else -2.)
    assert next(s,None) is None
    return out

def coverage(rows):
    stats=Counter(n=len(rows))
    for r in rows:
        if r['score']['success']:continue
        stats['failed']+=1
        if r['items']:stats['triggered_failures']+=1
        if any(i['score']['success'] for i in r['items']):stats['rescuable']+=1
        if any(i['score']['success'] and i['inputs'][4][0]>=0 and i['inputs'][3][1,15] for i in r['items']):
            stats['rescuable_after_mask']+=1
    return dict(stats)

def directions(names):
    groups={}
    for name in names:
        for r in panel(root/'collect1',name):
            for item in r['items']:
                _,_,_,side,context=item['inputs']
                key=('forward' if context[0]>=0 else 'opposite')+('_complete' if side[1,15] else '_truncated')
                d=item['score']['success']-r['score']['success']
                groups.setdefault(key,Counter()).update(n=1,rescued=d>0,lost=d<0)
    return groups

def main():
    out=run/'out'
    cfg=read(root/'check2/model/config.json')
    choice=read(out/'choice.json')
    assert cfg['fork_choice_sha256']==sha(out/'choice.json') and cfg['fork']==choice['fork']
    threshold=cfg['fork']['threshold']
    results=dict(training_clean=directions(['clean','natural']),training_augmented=directions(['mid','hard','more']))
    for phase in ('discovery','confirm'):
        rows=panel(root/'collect1',phase)
        results[phase]=dict(coverage=coverage(rows),ablations={})
        print(phase,coverage(rows))
        for kind in choice['discovery']:
            net=ForkNet(kind)
            net.load_state_dict(torch.load(out/kind/'branch.pt',map_location='cpu',weights_only=True),strict=True)
            values=predict(net.eval(),rows)
            for gate in ('none','forward','complete','forward_complete'):
                k=kind+'_'+gate
                actual=kind==cfg['fork']['kind'] and gate==cfg['routing']
                r=replay(rows,masked(rows,values,gate),threshold,detail=actual)
                if actual:print(k,'frozen',r['switch_log'])
                if actual or gate==cfg['routing'] or kind==cfg['fork']['kind']:
                    print(k,r['switches'],r['rescued'],r['lost'],r['successes'],round(r['spl'],4))
                results[phase]['ablations'][k]=r
    dest=run/'routes.json'
    if dest.exists():assert results==read(dest)
    else:save(dest,results)
if __name__=='__main__':main()
