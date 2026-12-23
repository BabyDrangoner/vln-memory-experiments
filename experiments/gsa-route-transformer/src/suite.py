"""Fixed GSA validation and test schedule for the B16 Route Transformer."""
import os,fcntl,time,hashlib,json,sys,torch,statistics,traceback
from pathlib import Path
from gr import GRExpert
from model import Router
from fast_val import run
from train_gsa_rt import read,sha,emit,ROOT
from gsa_eval import VAL_SPLITS,TEST_SPLITS
from terminal import COVER
RUN=ROOT/'runs/b16-627';OUT=ROOT/'results'
CHECKS=(16000,28000,40000)
SEEDS=(627,628,629)
DIMS=('tl','ne','sr','spl','ndtw')
COUNTS=(9000,6000,6000,14400,9000,9000,12600,12600,12600,12600,12600)
RULE=dict(candidates=list(CHECKS),training_seed=627,eval_seeds=list(SEEDS),batch=4,decoder=COVER,
          criterion='maximize SR + SPL on Validation_Residential_Basic at seed 627, earliest tie',
          expected=dict(zip(VAL_SPLITS+TEST_SPLITS,COUNTS,strict=True)),
          budget='one fit, three independent inference orders; no updating on Validation or Test')
def restore(step):
 f=RUN/f'iter-{step:05d}.pt';tag=read(f.with_suffix('.json'))
 assert step in CHECKS and tag['step']==step and tag['file']==f.name and sha(f)==tag['sha256']
 ck=torch.load(f,map_location='cpu',weights_only=False)
 assert ck['step']==step and ck['config']==read(RUN/'config.json') and ck['config']['seed']==627
 for k,h in ck['config']['source'].items():assert sha(ROOT/'src'/k)==h
 net=Router();del net.l_read,net.g_read
 net.load_state_dict(ck['router'],strict=True)
 return net.requires_grad_(False).eval().cuda(),tag['sha256']
def main():
 assert __debug__
 OUT.mkdir(exist_ok=True)
 lock=(OUT/'suite.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 target=OUT/'summary.json'
 protocol=OUT/'plan.json'
 if not protocol.exists():emit(protocol,RULE)
 assert read(protocol)==RULE
 summary=read(target) if target.exists() else dict(plan=RULE,validation={},reports={},aggregate={},complete=False)
 assert summary['plan']==RULE
 if summary['complete']:return
 def writing(status,**kw):
    summary['status']=dict(stage=status,**kw)
    emit(target,summary)
 def grade(step,net,split,seed):
    dest=OUT/f'iter-{step:05d}'/str(seed)/split
    writing('evaluating',step=step,split=split,seed=seed,subdir=str(dest.relative_to(ROOT)))
    vals=run(ex,net,split,seed,dest)
    assert vals['n']==RULE['expected'][split]
    print('completed',step,split,seed,vals,flush=True)
    return vals
 ex=None
 for step in CHECKS:
    if str(step) in summary['validation']:continue
    writing('waiting for checkpoint',step=step)
    print('awaiting',step,flush=True)
    while not (RUN/f'iter-{step:05d}.json').exists():
        time.sleep(50)
    if ex is None:ex=GRExpert('cuda')
    net,digest=restore(step)
    result=grade(step,net,VAL_SPLITS[0],SEEDS[0])
    summary['validation'][str(step)]={'sha256':digest,'score':result['sr']+result['spl'],'metrics':result}
    writing('validation recorded',step=step)
 best=max(CHECKS,key=lambda i:summary['validation'][str(i)]['score'])
 if ex is None:ex=GRExpert('cuda')
 net,digest=restore(best)
 assert digest==summary['validation'][str(best)]['sha256']
 assert summary.get('chosen',best)==best
 summary.update(chosen=best,checkpoint_sha256=digest)
 writing('frozen for testing',step=best)
 for seed in SEEDS:
    for split in VAL_SPLITS+TEST_SPLITS:
        reports=summary['reports'].setdefault(split,{})
        if str(seed) in reports:continue
        if seed==SEEDS[0] and split==VAL_SPLITS[0]:
            metrics=summary['validation'][str(best)]['metrics']
        else:
            metrics=grade(best,net,split,seed)
        reports[str(seed)]=metrics
        if len(reports)==len(SEEDS):
            values={k:[r[k] for r in reports.values()] for k in DIMS}
            summary['aggregate'][split]={k:[statistics.mean(a),statistics.stdev(a)] for k,a in values.items()}
        writing('report saved',split=split,seed=seed)
 assert len(summary['aggregate'])==11
 summary['complete']=True
 writing('complete')
 ex.close()
if __name__=='__main__':
 try:main()
 except Exception:
    traceback.print_exc()
    raise
