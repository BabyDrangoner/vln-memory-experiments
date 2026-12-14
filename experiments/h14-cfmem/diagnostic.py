"""Exploratory post-replay ablation. Same trained weights. Remove only previous landmark odds."""
import json,hashlib,shutil
from pathlib import Path
from live import assemble
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
fit=Path('../fit1/fit')
assert sha(fit/'frozen.json')=='feeb86e596a4c2fa73e63377c66c019a00d7335cf3080f4e20c23cd6d792e353'
frozen=json.loads((fit/'frozen.json').read_bytes())
for file in ('deploy.pt','exclusive.json'):
    assert sha(fit/file)==frozen['files'][file]
cfg=json.loads((fit/'exclusive.json').read_bytes())
cfg.update(mode='nokey',posthoc=True)
dest=Path('selection')
dest.mkdir()
shutil.copyfile(fit/'deploy.pt',dest/'deploy.pt')
(dest/'nokey.json').write_text(json.dumps(cfg,indent=2))
lock=dict(files={p.name:sha(p) for p in dest.iterdir()},source=sha(__file__),parent=sha(fit/'frozen.json'))
(dest/'frozen.json').write_text(json.dumps(lock,indent=2))
assemble(dest/'nokey.json')
