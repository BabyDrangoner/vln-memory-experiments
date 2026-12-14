"""Post-episode routing diagnostic. The success labels never enter the model."""
import gzip,json
from collections import Counter
from data import read,sha,save
from replay import ROOT,WORK,train
import torch
COL=ROOT/'outputs/h14-counter-20261213/collect1'

def count(names):
    stats=Counter()
    for name in names:
        split='train_fit' if name in train.FIT else 'train_dev'
        X,Y,D,rows=train.load(name,split)
        meta=read(train.CACHE/(name+'.json'))
        timeline=COL/name/'timeline.jsonl.gz'
        assert sha(timeline)==meta['sources']['source']
        with gzip.open(timeline) as stream:
            for r,full in zip(rows,map(json.loads,stream),strict=True):
                native=full['native']
                assert native['iid']==r['iid']
                failure=not native['score_dev']['success']
                stats.update(n=1,failed=failure)
                opportunity=Counter()
                for t,full_trial in zip(r['trials'],full['trials'],strict=True):
                    j=t['j'];label=int(Y[j]);delta=float(D[j])
                    b=full_trial['second']
                    assert t['second']==b['score_dev']
                    left=sum(native['paths'],[]);right=sum(b['paths'],[])
                    linked=bool(X['match'][j].any())
                    stop_a,stop_b=X['side'][j,:,15].bool()
                    complete=bool(stop_a and stop_b)
                    eligible=bool(X['context'][j,0]>=0 and stop_b)
                    stats.update(pairs=1,rescue=label==2,harm=label==1,equal_outcome=label in (0,3),
                        efficiency_only=label==3 and abs(delta)>1.e-7,
                        same_path=left==right,same_endpoint=left[-1]==right[-1],eligible=eligible,
                        eligible_rescue=eligible and label==2,eligible_harm=eligible and label==1,
                        old_slots=int(X['valid'][j].sum()),exclusive=int(X['exclusive'][j].sum()),
                        exclusive_on_preview=int((X['aligned'][j].any(1)&X['exclusive'][j]).sum()))
                    if complete:
                        flag='meet' if linked else 'separate'
                        stats[flag]+=1;stats[flag+'_same_path']+=left==right
                        stats[flag+'_flip']+=label in (1,2)
                    if label==2:opportunity['may_recover']=1
                    if label==1:opportunity['may_lose']=1
                    if eligible and label==2:opportunity['can_recover']=1
                    if eligible and label==1:opportunity['can_lose']=1
                    if eligible:opportunity['eligible_instruction']=1
                stats.update(opportunity)
                if failure:
                    if not r['trials']:stats['failed_no_fork']+=1
                    elif not opportunity['may_recover']:stats['failed_no_successful_alternative']+=1
                    elif not opportunity['can_recover']:stats['failed_good_but_ineligible']+=1
                    else:stats['failed_can_recover']+=1
    return dict(stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    out=dict(train_fit=count(train.FIT),train_dev=count(['discovery','confirm']))
    print(json.dumps(out,indent=1))
    save(WORK/'diagnosis.json',out)
