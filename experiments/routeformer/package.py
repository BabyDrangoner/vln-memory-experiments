"""Freeze a verified train_fit checkpoint, then attach both closed-loop dev panels."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
CORE = OUT / "h14-counter-20261213/collect1/core"
ROOT = OUT / "routeformer-20261219"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def bundle(fit, root, action):
    recipe = read(fit/'manifest.json')
    selection = read(fit/'selection.json')
    for f,h in read(fit/'checksums.json').items():
        assert sha(fit/f)==h, f
    for f,h in recipe['provenance']['code'].items():
        assert sha(HERE/f)==h, f
    model = root/'model'
    if action == 'pack':
        model.mkdir(parents=True, exist_ok=False)
        for src,files,dest in [(CORE,['head.pt','signals.py','goal.py','forks.py'],model),
                               (HERE,['policy.py','features.py','route.py'],model),
                               (fit,['deploy.pt'],model),
                               (HERE,['go.sh','drive.py','revision.json'],root)]:
            for f in files:
                shutil.copy2(src/f, dest/f)
        cfg = read(CORE/'config.json')
        assert sha(model/'head.pt')==cfg['head_sha256']
        assert sha(model/'deploy.pt')==selection['weights_sha256']
        cfg.update(method='H14 RouteFormer with fixed V2 goal field', routing='routeformer',
                   route_sha256=selection['weights_sha256'], route_fit=selection['manifest_sha256'],
                   selection=selection['criterion'], route_epoch=selection['epoch'],
                   route_parameters=recipe['parameters'], route=dict(width=256, heads=4, radii=[1,2,3],
                   spl_weight=.15, candidates=2, max_calls=2, max_switches=1, logit_gap_lt=4.))
        save(model/'config.json',cfg)
        return
    hashes = {p.name:sha(p) for p in sorted(model.iterdir()) if p.is_file()}
    assert hashes['deploy.pt']==selection['weights_sha256']
    report = dict(split='train_dev',deployed_files=hashes,selection=selection,
                  feature_manifest=sha(ROOT/'prepared.json'),fit=recipe)
    for phase,n in [('discovery',411),('confirm',552)]:
        path=root/phase
        data=read(path/'summary.json')
        assert data['n']==n and data['arm']==phase and data['split']=='train_dev'
        assert sha(path/'identity.json')==data['identity_sha256']
        assert sha(path/'timeline.jsonl.gz')==data['timeline_sha256']
        ident=read(path/'identity.json')
        assert hashes=={Path(p).name:h for p,h in ident['sha'].items() if Path(p).parent.name=='model'}
        assert ident['model']==read(ROOT/'prepared.json')['assets']
        report[phase]=data
    save(root/'selection.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['pack','summarize'])
    parser.add_argument('--fit',type=Path,default=ROOT/'fit1')
    parser.add_argument('--dev',type=Path,default=ROOT/'dev1')
    args=parser.parse_args()
    bundle(args.fit,args.dev,args.action)
