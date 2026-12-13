"""Register the matched architectural ablation separately, preserving the primary choice unchanged."""
from proof import D,HERE,read,write,files,sha,check_eligibility,SOURCE
import sys
from pathlib import Path

if __name__=='__main__':
    main=D/'check2';folder=D/'ablation2'
    checked=read(main/'selection.json')
    target=read(folder/'model/config.json')
    cfg=read(main/'model/config.json')
    primary=read(D/'train2/out/choice.json')
    assert cfg['fork']==primary['fork']==checked['fork']
    assert sha(D/'train2/out/choice.json')==target['fork_choice_sha256']==checked['choice_sha']
    assert checked['eligible'] and check_eligibility(checked)
    base=files(main/'model')
    deployed=files(folder/'model')
    assert base==checked['deployed_files']
    assert set(deployed)==set(base) and {k for k in base if deployed[k]!=base[k]}=={'branch.pt','config.json'}
    assert set(cfg)==set(target) and {k for k in cfg if cfg[k]!=target[k]}=={'fork','selection','method'}
    log=read(D/'train2/out/unlinked/log.json')
    manifest=read(D/'train2/out/manifest.json')
    assert manifest['code']['paired.py']==deployed['memoir_forknet.py']
    assert all(s['split']=='train_fit' for s in manifest['summaries'].values())
    assert log['training']==checked['manifest_sha']==sha(D/'train2/out/manifest.json')
    assert cfg['fork']['kind']=='factored' and target['fork']==dict(cfg['fork'],kind='unlinked',sha256=deployed['branch.pt'])
    assert log['config']==checked['training']['config']
    assert log['weights_sha']==deployed['branch.pt'] and sha(D/'train2/out/unlinked/state.pt')==log['state_sha']
    assert primary['discovery']['unlinked']['best']['threshold']==target['fork']['threshold']
    summary=dict(split='train_dev',tag='ablation2',role='secondary architectural ablation after development evidence',
        protocol='Preserve original factored run. Disable explicit branch correspondence only. Same cutoff, data, training recipe, V2, batch and seed. Register before seeing any primary validation results.',
        primary='H14COUNTER-20261213-FACTORED-B8-S0',primary_selection_sha=sha(main/'selection.json'),
        deployed_files=deployed,training={k:v for k,v in log.items() if k!='epochs'},fork=target['fork'],
        head_sha=target['head_sha256'],decoder=target['decoder'],manifest_sha=checked['manifest_sha'],
        choice_sha=target['fork_choice_sha256'],selection_script=sha(Path(__file__)))
    for phase in SOURCE:
        audit=read(folder/(phase+'-audit.json'))
        assert audit['config']==target['fork'] and audit['deployed_files']==deployed
        assert audit['git']==manifest['git']
        assert audit['result']==read(folder/phase/'summary.json')
        assert audit['result']['timeline_sha256']==sha(folder/phase/'timeline.jsonl.gz')
        assert audit['proof']['audit_sha']==sha(HERE/'proof.py')
        assert audit['reference']==checked[phase]['reference']
        assert audit['result']['successes']>checked[phase]['result']['successes']
        assert audit['result']['spl']>checked[phase]['result']['spl']
        summary[phase]=audit
    summary['eligible']=check_eligibility(summary)
    assert summary['eligible']
    write(folder/'selection.json',summary)
    print('Separate paired ablation passed both train_dev checks.')
