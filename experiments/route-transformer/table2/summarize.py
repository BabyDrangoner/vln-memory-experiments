"""Summarize six separately completed, verified Table II runs with a shared checkpoint."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean,stdev

FIELDS={'TL':'lengths','NE':'nav_error','nDTW':'nDTW','SR':'sr','SPL':'spl','t-nDTW':'t_ndtw'}
SIZES={'val_seen':1011,'val_unseen':2349}
SEEDS=[0,1,2]

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,text):
    if p.exists():
        assert p.read_bytes()==text.encode('utf-8'),p
    else:
        with p.open('x',encoding='utf-8',newline='') as f:f.write(text)

def summary(runs):
    assert [(x['split'],x['seed']) for x in runs]==[(k,i) for k in SIZES for i in SEEDS]
    for k in ('checkpoint_sha256','code_sha256','recipe'):
        assert len({x[k] for x in runs})==1
    assert len({x['access_id'] for x in runs})==6
    assert all(x['batch']==4 and x['n']==x['instructions']==SIZES[x['split']] for x in runs)
    assert all(x['trajectory']=='all physical viewpoints' and x['tour_weight']=='instruction_count' for x in runs)
    assert all(x['route_calls']==x['physical_counts']['queries']>0 and not any(x['old_head_calls'].values()) for x in runs)
    assert all(x['recipe']=='step-cover' and x['decoder']==runs[0]['decoder'] and x['weights']==runs[0]['weights'] for x in runs)
    assert all(abs(100*x['successes']/x['n']-x['metrics']['sr'])<1e-10 for x in runs)
    stats={}
    repeats={}
    for k in SIZES:
        group=[x for x in runs if x['split']==k]
        assert len({x['member_ids_sha256'] for x in group})==1
        assert len({x['config_sha256'] for x in group})==3
        assert len({x['raw']['identity.json'] for x in group})==3
        repeats[k]=dict(unique_orders=len({x['execution_order_sha256'] for x in group}),
                        unique_predictions=len({x['raw']['predictions.json'] for x in group}))
        stats[k]={}
        for label,field in FIELDS.items():
            values=[x['metrics'][field] for x in group]
            stats[k][label]=dict(mean=mean(values),sample_sd=stdev(values))
    return dict(batch=4,train_seed=417,seeds=SEEDS,runs=runs,mean_and_sample_sd=stats,replication=repeats)

def tsv(runs):
    stream=io.StringIO()
    writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
    writer.writerow(['split','seed','batch','instructions','successes',*FIELDS,'seconds','peak_reserved_MiB',
                     'predictions_sha256','order_sha256'])
    for r in runs:
        writer.writerow([r['split'],r['seed'],r['batch'],r['instructions'],r['successes'],
            *[r['metrics'][m] for m in FIELDS.values()],r['resources']['elapsed_seconds'],
            r['resources']['peak_reserved_mib'],r['raw']['predictions.json'],r['execution_order_sha256']])
    return stream.getvalue()

def check(out):
    report=read(out/'metrics.json')
    assert report==summary(report['runs'])
    assert (out/'per-seed.tsv').read_text()==tsv(report['runs'])
    for r in report['runs']:
        assert r['verification']=={k:sha(Path(__file__).parent/k) for k in ('audit_run.py','verify_scores.py')}
    print(json.dumps(dict(means=report['mean_and_sample_sd'],replication=report['replication']),indent=2))

def compile_runs(root,out):
    reports=[read(f) for f in root.glob('*/verified.json')]
    reports.sort(key=lambda r:(r['split'],r['seed']))
    rows=summary(reports)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'metrics.json',json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    save(out/'per-seed.tsv',tsv(reports))
    check(out)

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    parser.add_argument('--runs',type=Path)
    args=parser.parse_args()
    if args.runs:compile_runs(args.runs,args.report)
    else:check(args.report)
