"""Match action changes to their exact prefix. Labels are used only for this audit."""
import json,gzip
from data import read,sha
from report import WORK,ROOT,PANELS,RUNS,OUT,put

def timeline(path):
    assert sha(path/'timeline.jsonl.gz')==read(path/'summary.json')['timeline_sha256']
    with gzip.open(path/'timeline.jsonl.gz') as f:
        return [json.loads(s) for s in f]

def main():
    report=read(OUT/'closed.json')
    result=[]
    for panel in PANELS:
        runs={'check2':ROOT/'outputs/h14-counter-20261213/check2',**{r:WORK/r for r in RUNS}}
        data={r:timeline(p/panel) for r,p in runs.items()}
        lookup={k:v.get('vs_check2',{}).get('cases',[]) for k,v in report.items()}
        for rows in zip(*data.values(),strict=True):
            assert len(set(r['iid'] for r in rows))==1
            iid=rows[0]['iid']
            flags=[r['score_dev']['success'] for r in rows]
            if len(set(flags))==1:continue
            summary=dict(panel=panel,iid=iid,scan=rows[0]['scan'],arms={})
            for name,row in zip(runs,rows):
                entry={'outcome':row['score_dev'],'forks':[]}
                for f in row['fork_log']:
                    entry['forks'].append({k:f[k] for k in ['t','a','b','clock','score','eligible','switch','spl_delta','p']})
                summary['arms'][name]=entry
                if name!='check2' and flags[0]!=row['score_dev']['success']:
                    change,=[c for c in lookup[name] if c['iid']==iid]
                    entry['different_bank']=change['incoming_changed']
            result.append(summary)
    put('cases.json',result)
    for r in result:
        a=r['arms']
        print(r['iid'],*[str(x['outcome']['success'])+' '+','.join(('%+.5f'%f['score'])+('*' if f['switch'] else '') for f in x['forks']) for x in a.values()])
if __name__=='__main__':main()
