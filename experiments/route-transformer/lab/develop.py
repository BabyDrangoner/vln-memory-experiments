"""Physical development rollouts. Lock the winning recipe before confirm."""
import argparse, json, os, time
from pathlib import Path
from contextlib import contextmanager
import torch
import capture, collector, env, evaluate, replay, terminal, planner
from model import Router

ROOT=env.ROOT
sha=collector.sha
MODES=('step','temporal','region')
DECODERS=(terminal.NATIVE,terminal.COVER)

def read(p): return json.loads(p.read_bytes())

def load(mode,folder):
    if mode=='base':
        path=capture.CK
        digest=capture.digest
    else:
        path=folder/mode/'stage3.pt'
        digest=read(path.parent/'done.json')['checkpoint']
    assert sha(path)==digest
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['stage']==3 and state['config']==read(path.parent/'manifest.json')
    if mode!='base':
        assert state['config']['mode']==mode and state['config']['base']==capture.digest
        assert state['config']['trainable']==1864129
    net=Router()
    net.load_state_dict(state['model'],strict=True)
    del net.g_read,net.l_read
    net.eval().requires_grad_(False).cuda()
    return net,digest,state['epoch']

@contextmanager
def rule(decoder,stats):
    run=planner.run
    def execute(*args,**kw):
        out=terminal.run(*args,**kw,decoder=decoder)
        last=next(e for e in reversed(out['events']) if e['event']=='thought_action')
        assert last['terminal']
        stats.append(dict(iid=out['iid'],native=last['native_stop'],chosen=last['virtual_target'],
                          gain=last['coverage_gain']))
        return out
    planner.run=execute
    try: yield
    finally: planner.run=run

def roll(ex,mode,decoder,split,args,cache):
    net,digest,epoch=load(mode,args.fit)
    now=time.time()
    label=mode+'-'+decoder['mode']
    decisions=[]
    def start(iid,scan):
        if len(decisions)%125==0:print(label,split,len(decisions),round(time.time()-now,2))
    ex.text.cache_clear()
    with evaluate.intercept(ex.model,net,3) as count,rule(decoder,decisions):
        rows=env.run_panel(ex,split,args.limit,start)
    assert [d['iid'] for d in decisions]==[d['iid'] for d in rows]
    assert not any(count['head_calls'].values()) and count['route_calls']==sum(r['queries'] for r in rows)
    summary=dict(label=label,mode=mode,decoder=decoder,checkpoint=digest,epoch=epoch,
        **collector.metrics(rows),**count,changed_stop=sum(d['native']!=d['chosen'] for d in decisions),
        elapsed_s=time.time()-now)
    assert decoder!=terminal.NATIVE or summary['changed_stop']==0
    collector.save(args.output/(split+'-'+label+'.json'),dict(**summary,rows=rows,decisions=decisions,cache=dict(cache)))
    print(split,label,summary['successes'],summary['n'],round(summary['spl'],4),'stop',summary['changed_stop'],
          'seconds',round(summary['elapsed_s'],2),flush=True)
    return summary

def main(a):
    root=a.output
    root.mkdir(exist_ok=False)
    ex,_=capture.load()
    plan=dict(base=capture.digest,weights={m:read(a.fit/m/'done.json') for m in MODES},
        decoders=DECODERS,limit=a.limit,torch=str(torch.__version__),h14=ex.identity,
        criterion='Among trained weights with SPL >= 97.5% of base-native, highest discovery successes then SPL then first',
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(terminal.__file__),Path(replay.__file__),
                 Path(planner.__file__),Path(evaluate.__file__),Path(env.__file__),Path(capture.__file__)]})
    collector.save(root/'plan.json',plan)
    try:
        discovery={}
        with replay.cached(ex,limit_bytes=1280*2**20) as cache:
            for mode in ('base',*MODES):
                for decoder in DECODERS:
                    row=roll(ex,mode,decoder,'discovery',a,cache)
                    discovery[row['label']]=row
        base=discovery['base-native']
        if not a.limit:
            source=read(ROOT/'cache/onpolicy/discovery/episodes.json')
            assert read(root/'discovery-base-native.json')['rows']==source
        pool=[r for r in discovery.values() if r['mode']!='base' and r['spl']>=base['spl']*.975]
        selected=max(pool,key=lambda x:(x['successes'],x['spl']))
        mode=selected['mode']
        print('frozen on discovery',selected)
        collector.save(root/'frozen.json',dict(selected=selected,discovery=discovery,plan_sha=sha(root/'plan.json')))
        if a.limit:return
        confirm={}
        with replay.cached(ex,limit_bytes=1280*2**20) as cache:
            for m in ('base',mode):
                for decoder in DECODERS:
                    row=roll(ex,m,decoder,'confirm',a,cache)
                    confirm[row['label']]=row
        collector.save(root/'confirm.json',confirm)
        final=confirm[selected['label']]
        assert final['checkpoint']==selected['checkpoint']==sha(a.fit/mode/'stage3.pt')
        assert selected==read(root/'frozen.json')['selected']
        link=ROOT/'selected'
        link.symlink_to((a.fit/mode).relative_to('.') if not a.fit.is_absolute() else a.fit/mode,target_is_directory=True)
        collector.save(ROOT/'selection.json',dict(selected=selected['label'],decoder=selected['decoder'],epoch=selected['epoch'],
            checkpoint=selected['checkpoint'],discovery=selected,confirm=final,base_git=(ROOT/'base.sha').read_text().strip(),
            plan_sha=sha(root/'plan.json'),freeze_sha=sha(root/'frozen.json')))
        print('DONE')
    finally:ex.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fit',type=Path,default=Path('fit1'))
    p.add_argument('--output',type=Path,default=Path('dev1'))
    p.add_argument('--limit',type=int,default=0)
    assert __debug__
    main(p.parse_args())
