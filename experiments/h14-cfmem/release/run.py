"""Verify the nokey2 release, replay local archives, or run the original frozen drivers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
COUNTER = CODE.parent / 'h14-counter'
H14 = CODE.parent / 'h14-memory'
REPO = CODE.parents[1]
DEV = REPO / 'results/20261213-h14-cfmem'
VAL = REPO / 'results/20261214-h14-cfmem'
HEADS = {'head.pt', 'teacher.pt', 'deploy.pt'}


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch for {path}')


def model_sources():
    # The two unchanged physical-policy modules were already published in H14COUNTER.
    sources = {k: COUNTER/'core'/k for k in ('forks.py', 'goal.py')}
    for name in ('signals.py', 'policy.py', 'world.py', 'policy.json', 'config.json'):
        sources[name] = CODE/'deploy'/name
    for name in ('cmdeploy', 'cross', 'evidence', 'memory', 'paired', 'value'):
        sources[name+'.py'] = CODE/(name+'.py')
    return sources


def verify():
    report = read(VAL/'validation.json')
    result = report['verified']
    check(HERE/'identity.json', report['protocol']['usage_limit']['frozen_identity_sha256'])
    identity = read(HERE/'identity.json')
    config, files = identity['config'], identity['code_files']
    for key, obj in [('config', config), ('code', files), ('checkpoint', config['weights'])]:
        assert digest(obj) == identity[key+'_sha256'] == result[key+'_sha256'], key
    model = report['model']
    sources = model_sources()
    assert set(sources) | HEADS == set(model)
    for name, path in sources.items():
        check(path, model[name])
    assert config['candidate_sources'] == {k:v for k,v in model.items() if k.endswith('.py')}
    assert config['weights']['bundle_assets'] == {k:v for k,v in model.items() if not k.endswith('.py')}
    assert config['policy'] == read(sources['config.json'])
    policy = read(sources['policy.json'])
    assert policy == config['policy']['crossmem']
    assert policy['mode'] == 'nokey' and policy['posthoc'] and policy['arm'] == 'exclusive'
    assert policy['seed'] == 417 and config['batch'] == 8 and config['seed'] == 0
    assert policy['weights_sha'] == model['deploy.pt'] and policy['teacher'] == model['teacher.pt']
    assert config['policy']['head_sha256'] == model['head.pt']
    runtime = {'execution_evaluate.py': HERE/'evaluate.py', 'table2_evaluate.py': COUNTER/'runtime/ir2r.py',
               'iter_env.py': REPO/'nav_src/envs/r2r/iter_env.py',
               'data_utils.py': REPO/'nav_src/envs/r2r/data_utils.py', 'utils/data.py': REPO/'utils/data.py',
               'source/ops.py': REPO/'utils/ops.py'}
    for name, expected in files.items():
        if name.startswith('bundle/'):
            path = sources[name[7:]]
        elif name.startswith('runtime/'):
            path = REPO/name[8:]
        elif name == 'source/vilmodel.py':
            # The original source snapshot is distinct from the simulator's runtime module.
            assert expected == policy['assets']['model']
            continue
        else:
            path = runtime.get(name, H14/name)
        check(path, expected)
    check(H14/'config-h14-alone.json', config['native_config_sha256'])
    check(H14/'bert-config.json', policy['assets']['cfg'])
    check(REPO/'pretrain/config/t5_config.json', policy['assets']['t5'])
    for name, sha in report['training'].items():
        check(DEV/name, sha)
    training = read(DEV/'training.json')
    for name, sha in training['source'].items():
        check(CODE/name, sha)
    runs = training['runs']
    count = sum(len(run['checkpoint']['training']) for run in runs.values())
    assert count == 27
    for run in runs.values():
        for name, sha in run['configuration']['code'].items():
            check(CODE/name, sha)
    fit = runs['fit1/fit']
    assets = fit['configuration']['assets']
    bank = assets['frozen']
    graft = bank['frozen']
    for stage, manifest in [('crossmem',bank), ('graft',graft), ('future',graft['upstream'])]:
        for name, sha in manifest['code'].items():
            shared = {'world.py':CODE/'deploy/world.py', 'memory.py':CODE/'memory.py'}
            check(shared.get(name, CODE/'upstream'/stage/name), sha)
    for name, sha in read(HERE/'support.json').items():
        check(CODE/name, sha)
    assert graft['donor_file'] == files['runtime/vlnbert/vilmodel.py']
    assert assets['teacher'] == model['teacher.pt']
    assert fit['configuration']['live']['seed'] == policy['seed']
    selected = read(CODE/'deploy/selection.json')
    check(CODE/'diagnostic.py', selected['source'])
    assert selected['parent'] == fit['frozen']
    assert selected['files']['nokey.json'] == model['policy.json']
    assert selected['files']['deploy.pt'] == fit['checkpoint']['files']['deploy.pt'] == model['deploy.pt']
    assert policy['train_sha'] == fit['checkpoint']['recipe']
    closed = read(DEV/'closed.json')['nokey2']
    dev = closed['pooled']
    assert sum(closed[k]['successes'] for k in ('discovery','confirm')) == dev['successes'] == 934
    assert dev['n'] == 963
    check(VAL/'comparison.json', result['comparison_sha256'])
    check(VAL/'tour-metrics.json', result['tour_scores_sha256'])
    check(VAL/'timeline-audit.json', result['timeline_audit_sha256'])
    pairs = read(VAL/'comparison.json')
    check(HERE/'compare.py', pairs['inputs']['compare.py'])
    check(CODE/'audit.py', pairs['inputs']['audit.py'])
    check(HERE/'run.sh', report['code']['run.sh'])
    cand = pairs['candidate']
    assert cand['hashes'] == result['raw']
    assert cand['access_id'] == result['access_id'] == report['protocol']['usage_limit']['budget_id']
    assert cand['n'] == result['instructions'] == 2349
    assert cand['successes'] == result['successes'] == 1949
    for key, value in result['metrics'].items():
        assert math.isclose(value, cand['metrics'][key], abs_tol=1e-8), key
    for ref in ('counter', 'future'):
        delta = pairs['vs_'+ref]
        assert delta['net'] == sum(delta['net_by_house'].values())
        assert cand['successes'] - pairs[ref]['successes'] == delta['recovered'] - delta['regressed'] == delta['net']
    tours = read(VAL/'tour-metrics.json')['tours']
    assert len(tours) == 33 and sum(t['n'] for t in tours) == cand['n']
    score = sum(t['n'] * t['t_nDTW'] for t in tours) / cand['n']
    assert math.isclose(score, cand['metrics']['t_ndtw'], abs_tol=1e-8)
    print(f"train_dev {dev['successes']}/{dev['n']} | {count} archived fits")
    print(f"val_unseen {cand['successes']}/{cand['n']} | SR {cand['metrics']['sr']:.4f} | SPL {cand['metrics']['spl']:.4f}")


def link(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(src.resolve(strict=True))


def compare(archives, temp):
    # Retain the original sibling paths and SHA of both audit modules.
    link(archives, temp/'outputs')
    scripts = temp/'scripts'
    (scripts/'h14_cfmem_20261213').mkdir(parents=True)
    (scripts/'h14_cfmem_20261214').mkdir()
    audit = scripts/'h14_cfmem_20261213/audit.py'
    runner = scripts/'h14_cfmem_20261214/compare.py'
    shutil.copyfile(CODE/'audit.py', audit)
    shutil.copyfile(HERE/'compare.py', runner)
    raw = subprocess.check_output([sys.executable, str(runner)])
    assert json.loads(raw) == read(VAL/'comparison.json')
    print('Full paired archive comparison matches the released summary.')


def assemble(dest, heads):
    hashes = read(VAL/'validation.json')['model']
    sources = model_sources()
    sources.update({name:heads/name for name in HEADS})
    for name, src in sources.items():
        check(src, hashes[name])
    dest.mkdir(parents=True)
    for name, src in sources.items():
        shutil.copyfile(src, dest/name)
        check(dest/name, hashes[name])


def launch(args, temp):
    # Map the two original source roots into a subprocess-local HOME.
    lab = temp/'runs/memoir-4060-target806-20261205'
    scale = lab/'scalevln'
    plan = scale/'remembered-planning'
    plan.mkdir(parents=True)
    for name in ('config-h14-alone.json','bert-config.json','expert.py','online.py'):
        shutil.copyfile(H14/name, scale/name)
    link(H14/'planner.py', plan/'planner.py')
    link(COUNTER/'runtime/physical_cpu.py', plan/'physical_cpu.py')
    link(REPO, lab/'gate-training/kit/Memoir')
    paths = read(scale/'config-h14-alone.json')['paths']
    for name, src in [('models',args.models), ('checkpoint',args.weights), ('features',args.features)]:
        link(src, scale/paths[name])
    orig = temp/'projects/Memoir'
    link(args.datasets, orig/'datasets')
    link(REPO/'utils/ops.py', orig/'utils/ops.py')
    link(REPO/'pretrain/config/t5_config.json', orig/'pretrain/config/t5_config.json')
    link(args.memoir_weights, temp/'projects/memoir-smoke-20261022/datasets/R2R/outputs/ir2r_result/ckpts/best_val_unseen')
    commit = read(VAL/'validation.json')['git']['memoir']
    source = orig/'vlnbert/vilmodel.py'
    source.parent.mkdir()
    source.write_bytes(subprocess.check_output(['git','-C',str(REPO),'show',commit+':vlnbert/vilmodel.py']))
    check(source, read(HERE/'identity.json')['code_files']['source/vilmodel.py'])
    model = temp/'model'
    assemble(model, args.heads)
    env = dict(os.environ, HOME=str(temp), H14_LAB=str(lab), MEMOIR_DATASETS=str(args.datasets.resolve()),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED='0')
    cmd = [sys.executable, '-P', '-u']
    if args.action == 'dev':
        panel = args.group
        sub = {'discovery':'menu-eval-v2/discovery/native','confirm':'duet-confirm/native'}[panel]
        roster = lab/sub/'identity.json'
        roster.parent.mkdir(parents=True)
        roster.write_text(json.dumps(read(COUNTER/'configs/scans.json')[panel]))
        shutil.copyfile(CODE/'go.sh', temp/'go.sh')
        shutil.copyfile(CODE/'deploy/drive.py', temp/'drive.py')
        rev = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip()
        (temp/'revision.json').write_text(json.dumps({'memoir_commit':rev}))
        cmd += [str(temp/'drive.py'), panel, str(args.output.resolve()), '0', '6', '0']
    else:
        env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        shutil.copyfile(COUNTER/'runtime/ir2r.py', temp/'table2_evaluate.py')
        shutil.copyfile(HERE/'evaluate.py', temp/'evaluate.py')
        cmd += [str(temp/'evaluate.py'), '--bundle', str(model), '--output', str(args.output.resolve()),
                '--receipt', str(args.receipt.resolve(strict=True))]
    subprocess.run(cmd, check=True, env=env, cwd=temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('verify')
    sub.add_parser('compare').add_argument('--archives', type=Path, required=True)
    for name in ('assemble','dev','evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--heads', type=Path, required=True)
        if name == 'assemble':
            continue
        for flag in ('datasets','models','weights','features','memoir-weights'):
            p.add_argument('--'+flag, type=Path, required=True)
        if name == 'dev':
            p.add_argument('--group', choices=['discovery','confirm'], required=True)
        else:
            p.add_argument('--receipt', type=Path, required=True)
    a = parser.parse_args()
    if not __debug__:
        parser.error('Python assertions are required')
    verify()
    if a.action == 'verify':
        return
    if a.action == 'evaluate':
        rec = read(a.receipt)
        used = read(VAL/'validation.json')['verified']['access_id']
        if rec['access_id'] == used or rec['access_id'] != a.output.name or rec['event'] != 'registered':
            parser.error('Use a new registered receipt and a matching output directory')
    if a.action == 'assemble':
        assemble(a.output, a.heads)
        return
    with TemporaryDirectory() as d:
        if a.action == 'compare':
            compare(a.archives, Path(d))
        else:
            launch(a, Path(d))


if __name__ == '__main__':
    main()
