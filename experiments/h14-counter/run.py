"""Prepare a temporary lab for the frozen counterfactual H14 scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from assemble import source

HERE = Path(__file__).resolve().parent
MEMORY = HERE.parent / 'h14-memory'
REPO = HERE.parents[1]
REPORT = REPO / 'results/20261213-h14-counter'
GROUPS = {
    'clean': ('fit', 16, 22, 0), 'hard': ('fit', 24, 34, .85),
    'mid': ('fit', 8, 13, .73), 'natural': ('fit', 0, 8, 0),
    'more': ('fit', 34, 41, .78), 'discovery': ('discovery', 0, 6, 0),
    'confirm': ('confirm', 0, 6, 0),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_file(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch for {path}')


def link(src, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.symlink_to(src.resolve(strict=True))


def bundle(dest, kind):
    dest.mkdir()
    for filename in ('goal.py', 'signals.py', 'forks.py'):
        shutil.copyfile(HERE/'core'/filename, dest/filename)
    for filename in ('decision.py', 'policy.py'):
        shutil.copyfile(HERE/'deploy'/filename, dest/filename)
    (dest/'memoir_forknet.py').write_text(source())
    shutil.copyfile(HERE/'configs'/f'{kind}.json', dest/'config.json')


def verify(temp):
    """Check the released sources and reported paired counts without loading models."""
    release = read(HERE/'release.json')
    scores = read(REPORT/'formal.json')
    train = read(REPORT/'training.json')
    assert train['revision'] == release['base']
    prep = temp/'train2'
    subprocess.run([sys.executable, str(HERE/'assemble.py'), str(prep)], check=True)
    for name, sha in train['training']['train2']['manifest']['code'].items():
        check_file(prep/name, sha)
    adapters = release['portable_entrypoints']
    assert adapters['collect.py']['source_sha256'] == train['sha']['~/runs/h14-counter-20261213/collect1/collect.py']
    for name, code in adapters.items():
        check_file(HERE/name,code['release_sha256'])
    for kind, rec in release['runs'].items():
        record = scores['primary' if kind == 'factored' else 'ablation']
        result = record['current']
        assert rec['access_id'] == result['access_id'] and rec['report_sha256'] == record['new_sha']
        ident = rec['identity']
        cfg = ident['config']
        for group, key in [('config','config'), ('code','code_files'), ('checkpoint','weights')]:
            value = cfg[key] if key == 'weights' else ident[key]
            assert digest(value) == ident[group+'_sha256'] == result[group+'_sha256']
        dest = temp/kind
        bundle(dest, kind)
        paths = {'execution_evaluate.py':HERE/'evaluate.py', 'table2_evaluate.py':HERE/'runtime/ir2r.py',
                 'iter_env.py':REPO/'nav_src/envs/r2r/iter_env.py',
                 'data_utils.py':REPO/'nav_src/envs/r2r/data_utils.py', 'utils/data.py':REPO/'utils/data.py'}
        for name, sha in ident['code_files'].items():
            path = dest/name[7:] if name.startswith('bundle/') else paths.get(name, MEMORY/name)
            check_file(path, sha)
        check_file(MEMORY/'config-h14-alone.json', cfg['native_config_sha256'])
        check_file(dest/'config.json', cfg['weights']['bundle_assets']['config.json'])
        assert read(dest/'config.json') == cfg['policy']
        assert cfg['policy']['fork']['kind'] == kind
        n = result['instructions']
        assert n == 2349 == sum(v['n'] for v in record['by_scan'].values())
        paired = result['vs_v2']
        gain = paired['rescued'] - paired['lost']
        assert gain == sum(v['net'] for v in record['by_scan'].values())
        assert 1941 + gain == result['successes']
        assert abs(100 * result['successes']/n - result['metrics']['sr']) < 1e-8
        delta = 100 * sum(v['spl_sum'] for v in record['by_scan'].values()) / n
        assert abs(record['original_v2']['spl'] + delta - result['metrics']['spl']) < 1e-8
        print(f"{kind}  {result['successes']}/{n}  SR {result['metrics']['sr']:.4f}  SPL {result['metrics']['spl']:.4f}")


def launch(args, temp):
    # Keep original source files byte-identical, including the historical evaluator name.
    lab = temp/'runs/memoir-4060-target806-20261205'
    model = lab/'scalevln'
    plan = model/'remembered-planning'
    plan.mkdir(parents=True)
    shutil.copyfile(MEMORY/'config-h14-alone.json', model/'config-h14-alone.json')
    for name in ('bert-config.json', 'expert.py', 'online.py'):
        link(MEMORY/name, model/name)
    link(MEMORY/'planner.py', plan/'planner.py')
    link(HERE/'runtime/physical_cpu.py', plan/'physical_cpu.py')
    link(REPO, lab/'gate-training/kit/Memoir')
    if not args.identity_only:
        paths = read(model/'config-h14-alone.json')['paths']
        for src, key in [(args.models,'models'),(args.weights,'checkpoint'),(args.features,'features')]:
            link(src, model/paths[key])
    collect = args.action == 'collect'
    full = args.action == 'evaluate'
    if collect:
        dest = temp/'core'
        shutil.copytree(HERE/'core',dest,ignore=shutil.ignore_patterns('__pycache__'))
    else:
        dest = temp/'model'
        bundle(dest,args.kind)
    cfg = read(dest/'config.json')
    check_file(args.goal_head, cfg['head_sha256'])
    shutil.copyfile(args.goal_head,dest/'head.pt')
    if not collect:
        check_file(args.branch_head,cfg['fork']['sha256'])
        shutil.copyfile(args.branch_head,dest/'branch.pt')
    env = dict(os.environ,H14_LAB=str(lab),MEMOIR_DATASETS=str(args.datasets or lab),
               PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2' if full else '1',
               MKL_NUM_THREADS='2' if full else '1')
    cmd = [sys.executable,'-P','-u']
    if full:
        shutil.copyfile(HERE/'runtime/ir2r.py', temp/'table2_evaluate.py')
        shutil.copyfile(HERE/'evaluate.py', temp/'evaluate.py')
        cmd.extend([str(temp/'evaluate.py'),'--bundle',str(dest),'--output',str(args.output)])
        if args.identity_only:
            cmd.append('--identity-only')
        else:
            cmd.extend(['--receipt',str(args.receipt)])
    else:
        rosters = read(HERE/'configs/scans.json')
        panel, lo, hi, drop = GROUPS[args.group]
        loc = {'fit':'semantic/train_fit','discovery':'menu-eval-v2/discovery/native',
               'confirm':'duet-confirm/native'}[panel]
        (lab/loc).mkdir(parents=True)
        (lab/loc/'identity.json').write_text(json.dumps(rosters[panel]))
        revision = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
        rev = json.dumps({'memoir_commit':revision},indent=2)
        (temp/'revision.json').write_text(rev)
        args.output.mkdir(exist_ok=True,parents=True)
        stamp = args.output/'revision.json'
        if stamp.exists():
            if stamp.read_text()!=rev:
                raise ValueError('Use a new output directory for the new revision')
        else:
            with stamp.open('x') as f:
                f.write(rev)
        filename = 'collect.py' if collect else 'drive.py'
        for name in (filename,'go.sh'):
            shutil.copyfile(HERE/name,temp/name)
        cmd.extend([str(temp/filename),panel,str(args.output/args.group),str(lo),str(hi),str(drop)])
    subprocess.run(cmd,env=env,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','collect','dev','evaluate'])
    p.add_argument('--kind',choices=['factored','unlinked'],default='factored')
    p.add_argument('--group',choices=GROUPS,default='discovery')
    for name in ('goal-head','branch-head','datasets','weights','features','models','output','receipt'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--identity-only',action='store_true')
    a=p.parse_args()
    if not __debug__:
        p.error('Enable Python assertions')
    if a.action!='verify':
        if a.identity_only and a.action!='evaluate':
            p.error('Only evaluate supports --identity-only')
        if not a.goal_head or (a.action!='collect' and not a.branch_head):
            p.error('Supply --goal-head and, except for collection, --branch-head')
        if not a.identity_only and not all((a.datasets,a.models,a.weights,a.features,a.output)):
            p.error('Missing --datasets, --models, --weights, --features or --output')
        if a.action=='evaluate' and not a.identity_only and not a.receipt:
            p.error('A new full evaluation requires --receipt')
        if a.action=='dev' and a.group not in ('discovery','confirm'):
            p.error('dev allows only discovery or confirm')
        if a.identity_only:
            a.output=Path('identity-only')
    with TemporaryDirectory() as folder:
        if a.action=='verify':
            verify(Path(folder))
        else:
            launch(a,Path(folder))


if __name__=='__main__':
    main()
