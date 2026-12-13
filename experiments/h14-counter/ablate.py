"""Score frozen thresholds with the very encoder used to train each module."""
import sys
from pathlib import Path
run=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(run))
import torch
from train import panel,sha,read,save,ForkNet,predict,prepare,replay,WEIGHT
from collections import Counter
root=run.parent/'collect1'
torch.set_num_threads(1)

def analyze(rows,kind,t):
    folder=run/'out'/kind
    net=ForkNet(kind)
    assert read(folder/'log.json')['weights_sha']==sha(folder/'branch.pt')
    net.load_state_dict(torch.load(folder/'branch.pt',map_location='cpu',weights_only=True),strict=True)
    net.eval()
    scores=predict(net,rows)
    return replay(rows,scores,t)

def group(rows,score,t):
    buckets={}
    it=iter(score)
    for r in rows:
        for f in r['items']:
            _,m,a,s,c=f['inputs']
            diff=f['score']['success']-r['score']['success']
            key='same_last_query' if s[0,29] else ('stopped_both' if s[:,15].all() else 'incomplete')
            val=next(it)
            buckets.setdefault(key,Counter()).update(n=1,rescuable_pairs=diff>0,at_risk=diff<0,
                above_threshold=val>=t,good=diff>0 and val>=t,bad=diff<0 and val>=t)
    return buckets

def swapcheck(net,rows):
    net.eval()
    x,y,d=prepare(rows,'cpu')
    with torch.inference_mode():
        p,s=net(*x)
        q,r=net(*(a.flip(1) if i<4 else a for i,a in enumerate(x)))
        assert torch.allclose(p[:,[0,2,1,3]],q,rtol=1e-5,atol=1e-5)
        assert (s+r).abs().max()<1e-5
        # Entries beyond the first miss are not queries. Even malicious padding must be ignored.
        pad=x[0].clone();pad[~x[1]]=100.
        z,w=net(pad,*x[1:])
        assert torch.allclose(z,p) and torch.allclose(s,w)

def main():
    phase=sys.argv[2]
    assert phase in ('discovery','confirm')
    out=run/'out'
    choice=read(out/'choice.json')
    assert sha(out/'manifest.json')==choice['manifest_sha']
    for k,h in read(out/'manifest.json')['code'].items():
        assert sha(run/k)==h
    rows=panel(root,phase)
    t=choice['fork']['threshold']
    assert choice['fork']['weight']==WEIGHT
    scores={}
    for k,r in choice['discovery'].items():
        same=analyze(rows,k,t)
        tuned=analyze(rows,k,r['best']['threshold'])
        if phase=='discovery':
            assert tuned['net']==r['best']['net'] and tuned['switches']==r['best']['switches']
        scores[k]=dict(fixed=same,own_discovery_threshold=tuned)
        print(k,*(f"{z['threshold']} {z['rescued']}-{z['lost']} {z['successes']} SPL {z['spl']:.3f}" for z in (same,tuned)))
    kind=choice['fork']['kind'];net=ForkNet(kind)
    net.load_state_dict(torch.load(out/kind/'branch.pt',map_location='cpu',weights_only=True),strict=True)
    swapcheck(net,rows)
    values=predict(net,rows)
    result=dict(scores=scores,group_pair_counts=group(rows,values,t),baseline=replay(rows,values,2.),
                choice_sha=sha(out/'choice.json'),data_sha=sha(root/phase/'summary.json'),
                symmetry_and_padding_test=True,trace=replay(rows,values,t,detail=True))
    print(result['group_pair_counts'])
    dest=run/(phase+'-replay.json')
    if dest.exists():assert read(dest)==result
    else:save(dest,result)

if __name__=='__main__':main()
