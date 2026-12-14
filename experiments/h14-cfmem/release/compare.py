"""Read-only audit of frozen 4060 archives. No simulator, feature cache or ledger access.

python3 scripts/h14_cfmem_20261214/compare.py
python3 scripts/h14_cfmem_20261214/compare.py --check-archives
A positive delta always favors the candidate for success and SPL. For error
and path length the values are candidate minus reference in metres.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import runpy

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / 'outputs'
COUNTER = OUTPUTS / 'h14-counter-20261213/formal/H14COUNTER-20261213-FACTORED-B8-S0'
FUTURE = OUTPUTS / 'h14-future-20261213/formal/H14FUTURE-20261213-PATH-B8-S0'
CANDIDATE = OUTPUTS / 'h14-cfmem-20261214/formal/H14CFMEM-20261214-NOKEY-B8-S0'
AUDIT = HERE.parent / 'h14_cfmem_20261213/audit.py'
# Share only the per-instruction trace validator. The formal roster is interleaved
# across eight robot slots and the ground-truth labels arrive in a separate file.
check_episode = runpy.run_path(str(AUDIT))['episode']
N = 2349


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def identity(root, candidate):
    if not __debug__:
        raise RuntimeError('Re-run with assertions enabled')
    result, acc = root / 'result', root / 'access'
    raw = read(root / 'raw-sha256.json')
    assert set(raw) == {'complete.json', 'identity.json', 'metrics.json', 'episodes.jsonl',
                        'physical-timeline.jsonl.gz', 'predictions.json'}
    for name, expected in raw.items():
        assert sha(result / name) == expected, name
    ident, done = read(result / 'identity.json'), read(result / 'complete.json')
    cfg = ident['config']
    assert done['seed'] == cfg['seed'] == ident['seed'] == 0
    assert done['batch_size'] == cfg['batch'] == 8 and done['replicas'] == cfg['robots'] == 1
    assert done['split'] == ident['split'] == 'val_unseen' and not cfg['instruction_reset']
    assert done['completed_instructions'] == done['expected_instructions'] == N
    assert done['assets'] == ident['assets'] and '4060' in ident['gpu']
    assert all(ident[k] == v for k, v in read(acc / 'identity.json').items())
    assert ident['registration_sha256'] == sha(acc / 'registration.json')
    receipt = read(acc / 'registration.json')
    assert receipt['access_id'] == root.name and receipt['event'] == 'registered'
    for key, value in [('checkpoint', cfg['weights']), ('code', ident['code_files']), ('config', cfg)]:
        k = key + '_sha256'
        assert ident[k] == receipt['request'][k] == digest(value)
    assert ident['checkpoint_sha256'] == done['composite_checkpoint_sha256']
    bundle = read(acc / 'bundle-digests.json')
    assert bundle == {**cfg['candidate_sources'], **cfg['weights']['bundle_assets']}
    assert all(sha(root / 'bundle' / k) == v for k, v in bundle.items())
    assert read(root / 'bundle/config.json') == cfg['policy']
    if candidate:
        policy = cfg['policy']['crossmem']
        assert policy == read(root / 'bundle/policy.json')
        assert policy['mode'] == 'nokey' and policy['seed'] == 417
        assert policy['threshold'] == .01 and policy['weight'] == .15
        assert policy['weights_sha'] == bundle['deploy.pt'] and policy['teacher'] == bundle['teacher.pt']
        assert policy['world_sha'] == bundle['world.py']
        assert all(bundle[k] == v for k, v in policy['code'].items())
        assert read(acc / 'development.json')['model_sha'] == bundle
    if not candidate or (result / 'verified.json').exists():
        verified = read(result / 'verified.json')
        assert raw == verified['raw']
        assert verified['tour_scores_sha256'] == sha(result / 'tour-metrics.json')
        if not candidate or (acc / 'outcome.json').exists():
            assert read(acc / 'outcome.json')['report_sha256'] == sha(result / 'verified.json')
    return ident, done, raw


def check_preview(row, counts, visibility):
    """Validate observable candidate sets on the live and copied graphs.

    Photos acquired in this instruction may appear in the running graph. The
    previous-instruction restriction on retrieved neighbors is separately
    enforced by check_episode at the precise decision clock.
    """
    known, prefix = {None}, set()
    # The ordered replay in check_episode proves acquisition times for each
    # query. Independently check the visible edge sets against the source photo.
    for e in row['events']:
        if e['event'] == 'physical_panorama':
            assert e['at'] not in visibility
            visibility[e['at']] = {n for n, _, _ in e['visible']}
    q = [e for e in row['events'] if e['event'] == 'memory_forward']
    switched = {f['t'] for f in row['fork_log'] if f['switch']}
    forks = {f['t']: f for f in row['fork_log']}

    def evidence(step, scores, seen, permitted):
        assert step not in seen
        seen.add(step)
        permitted.add(step)
        assert set(dict(scores['local'])) == {None} | visibility[step]
        permitted.update(visibility[step])
        assert set(dict(scores['glob'])) == permitted
        assert set(dict(scores['fused'])) == permitted - seen

    for t, query in enumerate(q):
        evidence(query['virtual_vp'], row['evidence'][t], prefix, known)
        counts['cross_instruction_queries'] += int(query['source_iid'] != row['iid'])
        if t not in forks:
            continue
        f = forks[t]
        for j, branch in enumerate(f['branches']):
            seen, permitted = prefix.copy(), known.copy()
            executed = j == int(f['switch'])
            for step in branch:
                evidence(step['v'], step['evidence'], seen, permitted)
                counts['cross_instruction_previews'] += int(step['source'] != row['iid'])
                if executed:
                    i = step['t']
                    assert step['v'] == q[i]['virtual_vp'] and step['evidence'] == row['evidence'][i]
                    counts['executed_preview_steps_checked'] += 1
                    if i in switched:
                        executed = False


def metrics(result, rows, roster, hashes):
    official = read(result / 'metrics.json')
    for k, v in official.items():
        name = {'sr':'success', 'oracle_sr':'oracle_success', 'lengths':'trajectory_lengths',
                'steps':'trajectory_steps'}.get(k, k)
        scale = 100 if k in ('sr', 'oracle_sr', 'spl', 'nDTW', 'SDTW', 'CLS') else 1
        score = scale * math.fsum(r[name] for r in rows.values()) / N
        assert abs(score - v) < 1e-8, (k, score, v)
    tours = read(result / 'tour-metrics.json')
    assert tours['predictions_sha256'] == hashes['predictions.json']
    assert tours['trajectory'] == 'all physical viewpoints'
    assert len(tours['tours']) == len(roster) == 33
    assert {(t['scan'], t['index']): t['n'] for t in tours['tours']} == {
        key: len(ids) for key, ids in roster.items()}
    tour_score = math.fsum(t['n'] * t['t_nDTW'] for t in tours['tours']) / N
    assert abs(tour_score - tours['t_nDTW']) < 1e-8
    return dict(official, t_ndtw=tours['t_nDTW'])


def load(root, candidate=False):
    ident, done, hashes = identity(root, candidate)
    policy = ident['config']['policy']
    cfg = policy['crossmem'] if candidate else policy['fork']
    result = root / 'result'
    roster = {(scan, j): ids for scan, tours in ident['tours'].items() for j, ids in enumerate(tours)}
    order = {k: (tour, i) for tour, ids in roster.items() for i, k in enumerate(ids)}
    assert len(ident['tours']) == 11 and len(order) == sum(map(len, roster.values())) == N
    assert digest(sorted(order)) == done['member_ids_sha256']
    lines = (result / 'episodes.jsonl').read_text().splitlines()
    rows = {r['instr_id']: r for r in map(json.loads, lines)}
    raw = read(result / 'predictions.json')
    predictions = {p['instr_id']: p for p in raw}
    assert len(lines) == len(raw) == N and rows.keys() == order.keys() == predictions.keys()
    cursor, owners, banks = Counter(), {}, defaultdict(dict)
    trace, counts, recorded = {}, Counter(), Counter()
    visibility = defaultdict(dict)
    with gzip.open(result / 'physical-timeline.jsonl.gz', 'rt') as f:
        for row in map(json.loads, f):
            k = row['iid']
            assert k not in trace
            tour, index = order[k]
            assert cursor[tour] == index
            cursor[tour] += 1
            owner = row['events'][0]['robot_tour']
            assert owners.setdefault(owner, tour) == tour
            item, prediction = rows[k], predictions[k]
            assert row['scan'] == item['scan'] == prediction['scan'] == tour[0]
            assert row['paths'] == prediction['trajectory']
            assert row['paths'][0][0] == prediction['gt_path'][0]
            score = dict(ne=item['nav_error'], success=item['success'], spl=item['spl'],
                         meters=item['trajectory_lengths'])
            action = check_episode(dict(row, score_dev=score), banks[tour], cfg)
            check_preview(row, counts, visibility[tour])
            counts.update(action['counts'])
            recorded.update(row['counts'])
            # Pair by the roster's scene and tour, independent of padding order.
            action.update(tour=tour, start=digest(action['start']), gt=prediction['gt_path'])
            trace[k] = action
    assert len(owners) == len(cursor) == len(roster)
    assert trace.keys() == rows.keys() and recorded == Counter(done['counts'])
    assert all(counts[k] == done['counts'].get(k, 0) for k in
               ('queries', 'real_panorama_acquisitions', 'preview_queries', 'fork_calls', 'fork_switches'))
    scores = metrics(result, rows, roster, hashes)
    successes = sum(int(r['success']) for r in rows.values())
    assert abs(scores['sr'] - 100*successes/N) < 1e-8
    if (result / 'verified.json').exists():
        verified = read(result / 'verified.json')
        assert verified['successes'] == successes and verified['metrics'] == scores
    summary = dict(access_id=root.name, checkpoint=ident['checkpoint_sha256'], hashes=hashes,
                   successes=successes, n=N, tours=len(roster), metrics=scores, counts=dict(counts))
    return ident, trace, summary


def interval(scans):
    """Paired percentile bootstrap over houses, restating the uncertainty in pp."""
    rng = random.Random(20261214)
    units = [scans[s] for s in sorted(scans)]
    sr, spl = [], []
    for _ in range(20000):
        sample = rng.choices(units, k=len(units))
        n = sum(s['n'] for s in sample)
        sr.append(100*sum(s['net'] for s in sample)/n)
        spl.append(100*math.fsum(s['spl_sum'] for s in sample)/n)
    return dict(seed=20261214, draws=len(sr), unit='house',
                sr_pp=[sorted(sr)[i] for i in (499,19499)], spl_pp=[sorted(spl)[i] for i in (499,19499)])


def paired(old, new):
    a, x, r = old
    b, y, s = new
    assert all(a[k] == b[k] for k in ('assets', 'tours', 'h14'))
    assert x.keys() == y.keys()
    stats, scans = Counter(), defaultdict(Counter)
    for k in sorted(x):
        u, v = x[k], y[k]
        assert u['tour'] == v['tour'] and u['gt'] == v['gt']
        d = v['score']['success'] - u['score']['success']
        switched = u['switch'] != v['switch']
        moved = u['physical'] != v['physical']
        inherited = u['start'] != v['start']
        stats.update(recovered=d>0, regressed=d<0, net=int(d),
                     switch_changed=switched, physical_path_changed=moved,
                     endpoint_changed=u['physical'][-1]!=v['physical'][-1],
                     virtual_path_changed=u['thought']!=v['thought'], incoming_photos_changed=inherited,
                     recovered_same_incoming_photos=d>0 and not inherited,
                     regressed_same_incoming_photos=d<0 and not inherited,
                     changed_path_with_same_switch=moved and not switched)
        scans[u['tour'][0]].update(n=1, net=int(d), spl_sum=v['score']['spl']-u['score']['spl'])
    assert stats['net'] == s['successes']-r['successes'] == stats['recovered']-stats['regressed']
    delta = {k: s['metrics'][k]-r['metrics'][k] for k in s['metrics']}
    assert abs(delta['sr']-100*stats['net']/N) < 1e-8
    return dict(stats, delta=delta, paired_house_95pct=interval(scans),
                net_by_house={k: scans[k]['net'] for k in sorted(scans)})


def compare(dest=CANDIDATE, *, check_archives=False):
    counter, future = load(COUNTER), load(FUTURE)
    report = dict(inputs={p.name:sha(p) for p in (Path(__file__), AUDIT)},
                  counter=counter[2], future=future[2])
    if check_archives:
        return dict(report, future_vs_counter=paired(counter, future))
    new = load(Path(dest), candidate=True)
    return dict(report, candidate=new[2], vs_counter=paired(counter, new), vs_future=paired(future, new))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path, nargs='?', default=CANDIDATE)
    parser.add_argument('--check-archives', action='store_true', help='Only audit the two archived references')
    args = parser.parse_args()
    print(json.dumps(compare(args.dest, check_archives=args.check_archives), indent=2, allow_nan=False))
