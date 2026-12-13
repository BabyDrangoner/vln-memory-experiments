"""Package the fixed-cutoff control separately and preserve the original primary run."""
import json, shutil
from pathlib import Path
from package import sha
root=Path(__file__).resolve().parents[2]/'outputs/h14-counter-20261213'
control=root/'check2'
out=root/'ablation2'
trained=root/'train2/out/unlinked'
cfg=json.loads((control/'model/config.json').read_text())
log=json.loads((trained/'log.json').read_text())
assert cfg['fork']['kind']=='factored'
assert log['training']==sha(trained.parent/'manifest.json')
assert log['weights_sha']==sha(trained/'branch.pt')
cfg['fork']=dict(cfg['fork'],kind='unlinked',sha256=log['weights_sha'])
cfg['selection']='train_dev ablation only with identical routing and cutoff'
cfg['method']='H14 branch comparison without explicit preview correspondence'
out.mkdir()
for f in ('revision.json','go.sh','drive.py'):
    shutil.copy2(control/f,out/f)
(out/'model').mkdir()
for p in (control/'model').iterdir():
    if p.is_file() and p.name not in ('branch.pt','config.json'):
        shutil.copy2(p,out/'model'/p.name)
shutil.copy2(trained/'branch.pt',out/'model/branch.pt')
with (out/'model/config.json').open('x') as h:
    json.dump(cfg,h,indent=2,allow_nan=False)
