"""Make a compact, paired comparison from verified reports only. No evaluation."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from routeformer_20261219.formal.experiment import (ACC, RESULT, REFERENCES, UID,
    read, registered, file_sha256)

OUT = ROOT/'results/memoir/20261219-routeformer'


def main():
    ledger, frozen = registered()
    report = read(RESULT/'verified.json')
    outcome = ledger.lookup(UID)['outcome']
    assert outcome['event']=='completed' and outcome['report_sha256']==file_sha256(RESULT/'verified.json')
    records = {}
    for name, path in dict(**REFERENCES, routeformer=RESULT).items():
        data = read(path/'verified.json')
        done = read(path/'complete.json')
        ident = read(path/'identity.json')
        assert done['completed_instructions']==2349 and done['batch_size']==8 and done['seed']==0
        assert ident['tours']==read(RESULT/'identity.json')['tours']
        assert ledger.lookup(data['access_id'])['outcome']['report_sha256']==file_sha256(path/'verified.json')
        metrics = data['metrics']
        assert abs(metrics['sr']-100*data['successes']/2349)<1e-5
        row = dict(access_id=data['access_id'], successes=data['successes'],
                   metrics={k:metrics[k] for k in ('sr','spl','nav_error','nDTW','t_ndtw') if k in metrics},
                   elapsed_seconds=done['elapsed_seconds'],peak_reserved_mib=done['peak_reserved_mib'],
                   report_sha256=file_sha256(path/'verified.json'))
        if path != RESULT:
            changes=report['vs_'+name]
            assert changes['access_id']==data['access_id']
            assert report['successes']-data['successes']==changes['recovery']-changes['regression']
            row['routeformer_minus_reference']=changes
        records[name]=row
    for path in [RESULT/'verified.json', ACC/'outcome.json']:
        if (OUT/path.name).exists():
            assert file_sha256(OUT/path.name)==file_sha256(path)
        else:
            shutil.copyfile(path,OUT/path.name)
    output = dict(split='val_unseen', n=2349, batch=8, seed=0,
                  identity={k:frozen[k] for k in ('config_sha256','checkpoint_sha256','code_sha256')},
                  units='SR, SPL, nDTW and t-nDTW in percent. NE in metres. Deltas in percentage points.',
                  runtime='Historical WSL elapsed time and GPU reservation, not matched throughput benchmarks.',
                  records=records)
    text=json.dumps(output,indent=2,allow_nan=False)+'\n'
    target=OUT/'comparison.json'
    if target.exists():
        assert text==target.read_text()
    else:
        target.write_text(text)
    print(text)


if __name__=='__main__':
    main()
