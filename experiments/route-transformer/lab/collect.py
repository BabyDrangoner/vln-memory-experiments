"""Stage 3 on-policy traces. SAVE compact inputs before any training label is joined."""
from pathlib import Path
import time, torch, json, sys
import capture, env, collector

def run(ex, net, panel, root):
    assert panel in ('train_fit','discovery')
    root.mkdir(exist_ok=False,parents=True)
    parts={}; current=[];start=time.time()
    def dump():
        if not current: return
        file=root/f'part-{len(parts):03d}.pt'
        with file.open('xb') as stream: torch.save(current,stream)
        parts[file.name]=collector.sha(file)
        current.clear()
    def begin(iid,scan):
        if len(current)==128:
            dump()
            print(panel,128*len(parts),round(time.time()-start,2),flush=True)
        current.append(dict(iid=iid,scan=scan,steps=[]))
    def record(q,keys,x,rep,score):
        item=current[-1]
        if not item['steps']:item['text']=x['text'][0].half().cpu()
        z={k:x[k][0].half().cpu() for k in ('g','l','p','dist')}
        z.update({k:x[k][0].cpu() for k in ('d','a')})
        item['steps'].append(dict(q=q,keys=keys,tf=score.float().cpu(),**z))
        return score
    with capture.attach(ex,net,record) as info:
        rows=env.run_panel(ex,panel,None,begin)
    dump()
    assert not any(info['head_calls'].values()) and info['route_calls']==sum(r['queries'] for r in rows)
    collector.save(root/'episodes.json',rows)
    result=dict(panel=panel,counts=collector.metrics(rows),calls=info,seconds=time.time()-start)
    print(result,flush=True)
    collector.save(root/'manifest.json',dict(**result,parts=parts))
if __name__=='__main__':
    assert __debug__
    root=env.ROOT/'cache/onpolicy'
    root.mkdir(exist_ok=False)
    ex,net=capture.load()
    try:
        sources=[Path(__file__),Path(capture.__file__),*env.HERE.glob('*.py'),env.HERE/'roster.json',env.ROOT/'scale/planner.py',env.ROOT/'scale/config-h14-alone.json']
        collector.save(root/'source.json',dict(stage3=capture.digest,h14=ex.identity,torch=torch.__version__,
            git_base=(env.ROOT/'base.sha').read_text().strip(),files={str(p.relative_to(env.ROOT)):collector.sha(p) for p in sources}))
        for panel in ('discovery','train_fit'):run(ex,net,panel,root/panel)
    finally:ex.close()
