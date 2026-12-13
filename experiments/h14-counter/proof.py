"""Replay all robot controls and read-only branch decisions, then compare with V2."""
from collections import Counter, OrderedDict, defaultdict
import gzip
import hashlib
import heapq
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / 'outputs/h14-counter-20261213'
PARENT = ROOT / 'outputs/h14-goal-20261213'
V2 = PARENT / 'formal/H14GOAL-20261213-PAIR-B8-S0/result'
SOURCE = {'discovery': PARENT/'deploy2/check2', 'confirm': PARENT/'deploy2/check'}
from verify_approach import replay, digest as sha, CAPACITY


def read(path):
    return json.loads(path.read_bytes())


def write(p, data):
    if p.exists():
        assert data == read(p), str(p)
    else:
        with p.open('x') as f:
            json.dump(data, f, indent=2, allow_nan=False)


def streams(path):
    with gzip.open(path, 'rt') as f:
        yield from map(json.loads, f)


def files(bundle):
    return {p.name: sha(p) for p in sorted(bundle.iterdir()) if p.is_file()}


def chart_path(bank, origins, dest):
    """DUET infers paths only from the panoramas already queried on this branch."""
    edges = defaultdict(dict)
    for u in origins:
        photo = bank[u]
        for v, _, xyz in photo['visible']:
            edges[u][v] = edges[v][u] = math.dist(photo['position'], xyz)
    queue, done = [(0., origins[-1], [])], set()
    while queue:
        d, u, path = heapq.heappop(queue)
        if u == dest:
            return path
        if u in done or u not in origins:
            continue
        done.add(u)
        for v, cost in edges[u].items():
            if v not in done:
                heapq.heappush(queue, (d + cost, v, path + [v]))
    raise AssertionError('unreachable proposed action')


def check_evidence(bank, prefix, evidence):
    """Every logit must refer to a candidate exposed in this instruction's graph."""
    seen = set(prefix)
    assert len(seen) == len(prefix)
    known = {None} | seen | {x for u in seen for x, _, _ in bank[u]['visible']}
    assert set(dict(evidence['local'])) == {None} | {x for x, _, _ in bank[prefix[-1]]['visible']}
    assert set(dict(evidence['glob'])) == known
    assert set(dict(evidence['fused'])) == known - seen
    assert 0.0 <= evidence['w'] <= 1.0


def inspect_branch(fork, j, bank, lru, origins, row, counts, horizon):
    expected = fork['a' if j == 0 else 'b']
    prefix = list(origins)
    steps = fork['branches'][j]
    limit = min(14 - fork['t'], horizon)
    assert 1 <= len(steps) <= limit
    future = []
    for offset, step in enumerate(steps, 1):
        assert step['t'] == fork['t'] + offset
        node = step['v']
        assert node == expected and node not in prefix and node in bank
        source = bank[node]
        assert source['stamp'] == step['stamp'] <= fork['clock']
        assert source['iid'] == step['source'] and step['physical'] == fork['physical']
        segment = chart_path(bank, prefix, node)
        assert segment == step['segment']
        before = segment[-2] if len(segment) > 1 else prefix[-1]
        bearing = next(b for x, b, _ in bank[before]['visible'] if x == node)
        assert bearing == step['view']
        hit = (step['stamp'], bearing) in lru
        assert hit is step['hit']
        counts['preview_hits' if hit else 'preview_forwards'] += 1
        counts['preview_queries'] += 1
        counts['cross_instruction_previews'] += source['iid'] != row['iid']
        counts['off_location_previews'] += node != step['physical']
        prefix.append(node)
        evidence = step['evidence']
        check_evidence(bank, prefix, evidence)
        future.append((node, evidence))
        moves = dict(evidence['fused'])
        assert not set(moves).intersection(prefix)
        expected = max(moves, key=moves.get)
    # No arbitrary truncation or inference beyond the boundary of acquired photos.
    assert len(steps) == limit or expected not in bank
    return future


def reconstruct(row, bank, lru, model, cfg, paired):
    iid = row['iid']
    log = row['fork_log']
    counts = Counter()
    assert len(log) <= 2 and len(row['evidence']) == row['counts']['queries']
    assert row['events'][0]['clock'] == len(bank)
    origins, features, checks = [], [], []
    stop_probabilities = {}
    switched = False
    for event in row['events']:
        if event['event'] == 'physical_panorama':
            assert event['at'] not in bank and event['stamp'] == len(bank) + 1
            bank[event['at']] = dict(event, iid=iid)
        if event['event'] == 'memory_forward':
            q = event
            origins.append(q['virtual_vp'])
            key = (q['source_stamp'], q['virtual_heading_view'])
            lru[key] = iid
            lru.move_to_end(key)
            if len(lru) > CAPACITY:
                lru.popitem(last=False)
        if event['event'] != 'thought_action':
            continue
        t = event['decision']
        root = origins[-1]
        assert t == q['decision'] == len(origins)-1
        check_evidence(bank, origins, row['evidence'][t])
        fused = row['evidence'][t]['fused']
        assert hashlib.sha256(json.dumps(fused, allow_nan=False).encode()).hexdigest() == event['logits_sha256']
        scores = dict(fused)
        best, probs = paired.confidence(scores)
        stop_probabilities[root] = probs[None]
        assert event['terminal'] == (best is None or t == 14)
        if event['terminal']:
            assert event['native_stop'] == max(stop_probabilities, key=stop_probabilities.get)
            assert bank[event['virtual_target']]['stamp'] == event['photo_stamp']
            continue
        top = sorted((x for x in scores if x is not None), key=scores.get, reverse=True)[:2]
        selected = best
        if (not switched and counts['fork_calls'] < 2 and len(top) == 2 and
                scores[top[0]] - scores[top[1]] < 4 and
                all(x in bank and bank[x]['iid'] != iid for x in top)):
            a, b = top
            one, two = (chart_path(bank, origins, x) for x in top)
            if one[0] != two[0]:
                f = log[counts['fork_calls']]
                assert f['t'] == t and f['origin'] == root and f['clock'] == len(bank)
                assert (f['a'], f['b']) == (a, b) and (one, two) == (f['first_path'], f['second_path'])
                assert f['gap'] == scores[a] - scores[b] and f['physical'] == q['physical_vp']
                assert len(f['branches']) == 2
                futures = [inspect_branch(f, k, bank, lru, origins, row, counts, paired.HORIZON) for k in (0, 1)]
                photos = {v: (p['position'], {x[0] for x in p['visible']}) for v, p in bank.items()}
                features.append(paired.inputs(f, photos, row['evidence'][:t+1], origins, futures, f['words']))
                assert len(f['p']) == 4
                assert f['score'] == f['p'][2] - f['p'][1] + cfg['weight'] * f['spl_delta']
                eligible = bool(features[-1][4][0] >= 0 and features[-1][3][1,15])
                assert eligible is f['eligible']
                counts['eligible'] += eligible
                counts['vetoed'] += not eligible and f['score'] >= cfg['threshold']
                switched = eligible and f['score'] >= cfg['threshold']
                assert switched is f['switch']
                selected = b if switched else a
                counts['fork_calls'] += 1
                counts['fork_switches'] += int(switched)
                counts['rejoining_previews'] += bool({v for v, _ in futures[0]} & {v for v, _ in futures[1]})
                checks.append(f['branches'][int(switched)])
        assert selected == event['virtual_target']
    assert len(log) == counts['fork_calls']
    for k in ('fork_calls', 'fork_switches', 'preview_queries', 'preview_hits', 'preview_forwards'):
        assert counts[k] == row['counts'].get(k, 0), (iid, k)
    for i, f in enumerate(log):
        # Original H14 proposals must agree on the executed side up to the next override.
        for step in checks[i]:
            assert step['v'] == origins[step['t']]
            assert step['evidence'] == row['evidence'][step['t']]
            counts['preview_steps_reproduced'] += 1
            if any(next_f['switch'] and next_f['t'] == step['t'] for next_f in log[i+1:]):
                break
    if features:
        logits, delta = model(*paired.tensors(features, 'cpu'))
        for f, p, d in zip(log, logits.softmax(-1).tolist(), delta.tolist(), strict=True):
            assert all(math.isclose(x, y, abs_tol=5e-5) for x, y in zip(p, f['p'], strict=True))
            assert math.isclose(d, f['spl_delta'], abs_tol=5e-5)
            counts['head_reproduced'] += 1
    return counts


def validate(path, bundle):
    import torch
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('frozen_pair', bundle/'memoir_forknet.py')
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    assert read(bundle/'config.json')['routing']=='forward_complete'
    cfg = read(bundle/'config.json')['fork']
    assert sha(bundle/'branch.pt') == cfg['sha256']
    model = paired.ForkNet(cfg['kind']).eval()
    model.load_state_dict(torch.load(bundle/'branch.pt', map_location='cpu', weights_only=True), strict=True)
    tours, banks, caches = {}, defaultdict(dict), defaultdict(OrderedDict)
    totals, events, seen = Counter(), Counter(), set()
    with torch.inference_mode():
        for row in streams(path):
            iid = row['iid']
            assert iid not in seen
            seen.add(iid)
            owner = row['events'][0]['robot_tour']
            try:
                events.update(replay(row, tours, True)['counts'])
                totals.update(reconstruct(row, banks[owner], caches[owner], model, cfg, paired))
            except (AssertionError, KeyError, ValueError, IndexError) as exc:
                raise ValueError(f'Failed fork replay for {iid}') from exc
    assert seen and totals['head_reproduced'] == totals['fork_calls']
    return dict(instructions=len(seen), tours=len(tours), forks=dict(totals), events=dict(events),
                timeline_sha=sha(path), audit_sha=sha(Path(__file__)))


def compare(a, b, formal=False):
    """Match V2 by actual instruction and tour, including indirect memory effects."""
    counts, houses = Counter(), defaultdict(Counter)
    changes, diffs = [], []
    if formal:
        def episodes(p):
            return {r['instr_id']: r for r in map(json.loads, (p.parent/'episodes.jsonl').read_text().splitlines())}
        a0, b0 = episodes(a), episodes(b)
    for old, new in zip(streams(a), streams(b), strict=True):
        iid, scan = old['iid'], old['scan']
        assert iid == new['iid'] and scan == new['scan']
        for key in ('at', 'view', 'robot_tour'):
            assert old['events'][0][key] == new['events'][0][key]
        def decisions(r):
            return [e for e in r['events'] if e['event'] == 'thought_action']
        d0, d1 = map(decisions, (old, new))
        kind, step = 'identical_actions', -1
        for x, y in zip(d0, d1):
            if x['terminal'] or y['terminal']:
                if x['terminal'] != y['terminal']:
                    kind = 'stop_time'
                elif x['virtual_target'] != y['virtual_target']:
                    kind = 'final_pose'
                break
            if x['virtual_target'] != y['virtual_target']:
                kind = 'branch'
                break
        if kind != 'identical_actions':
            step = x['decision']
        counts[kind] += 1
        counts['different_path'] += old['paths'] != new['paths']
        direct = bool(new['counts'].get('fork_switches', 0))
        counts['direct_switches'] += direct
        counts['indirect_action_change'] += not direct and kind != 'identical_actions'
        if formal:
            before, after = a0[iid], b0[iid]
        else:
            before, after = old['score_dev'], new['score_dev']
        diff = int(after['success'] - before['success'])
        diffs.append(after['spl']-before['spl'])
        h = houses[scan]
        h.update(n=1, net=diff, spl_sum=diffs[-1])
        if diff:
            assert kind != 'identical_actions'
            action = 'rescued' if diff > 0 else 'lost'
            counts[action] += 1
            counts[kind+'_'+action] += 1
            counts[('direct_' if direct else 'indirect_') + action] += 1
            changes.append(dict(iid=iid, scan=scan, first_difference=kind, step=step, net=diff,
                                original=x['virtual_target'], proposed=y['virtual_target'], direct=direct))
        counts['n'] += 1
    return dict(pair=dict(counts), changes=changes, houses=dict(houses), delta_spl_pp=100*mean(diffs),
                delta_sr_pp=100*(counts['rescued'] - counts['lost'])/len(diffs))


def evaluate(tag, phase):
    a, b, bundle = SOURCE[phase], D/tag/phase, D/tag/'model'
    s, ref = read(b/'summary.json'), read(a/'summary.json')
    files_sha = files(bundle)
    for root, summary in ((a, ref), (b, s)):
        assert summary['split'] == 'train_dev' and summary['arm'] == phase
        assert summary['timeline_sha256'] == sha(root/'timeline.jsonl.gz')
        assert summary['identity_sha256'] == sha(root/'identity.json')
    ident, prior = read(b/'identity.json'), read(a/'identity.json')
    assert ident['model'] == prior['model'] and ident['tours'] == prior['tours']
    assert ident['split'] == prior['split'] == 'train_dev'
    assert ident['config'] == dict(read(bundle/'config.json'), train_feature_drop=0., seed=0)
    assert all(v in ident['sha'].values() for v in files_sha.values())
    assert files_sha['head.pt'] == prior['config']['head_sha256']
    assert ident['config']['decoder'] == prior['config']['decoder']
    audit = validate(b/'timeline.jsonl.gz', bundle)
    pair = compare(a/'timeline.jsonl.gz', b/'timeline.jsonl.gz')
    assert audit['instructions'] == s['n'] == ref['n'] == pair['pair']['n']
    assert abs(s['sr'] - ref['sr'] - pair['delta_sr_pp']) < 1.e-6
    assert abs(s['spl'] - ref['spl'] - pair['delta_spl_pp']) < 1.e-6
    assert s['successes'] - ref['successes'] == pair['pair'].get('rescued', 0) - pair['pair'].get('lost', 0)
    assert audit['forks'].get('fork_switches', 0) == pair['pair']['direct_switches']
    print(tag, phase, ref['successes'], s['successes'], round(s['spl'], 3), pair['pair'])
    return dict(tag=tag, reference=ref, result=s, matched=pair, proof=audit, config=ident['config']['fork'],
                git=ident['git'], deployed_files=files_sha)


def check_eligibility(summary):
    groups = [summary[k] for k in SOURCE]
    net = [g['result']['successes'] - g['reference']['successes'] for g in groups]
    return (sum(net) > 0 and net[1] >= 0 and groups[1]['matched']['pair']['direct_switches'] > 0
            and all(g['result']['spl'] >= .975 * g['reference']['spl'] for g in groups))


def selection(tag):
    where = D/tag
    bundle = where/'model'
    config = read(bundle/'config.json')
    digests = files(bundle)
    assert config['fork']['sha256'] == digests['branch.pt'] and config['head_sha256'] == digests['head.pt']
    choice = next(p for p in sorted(D.glob('*/out/choice.json')) if sha(p) == config['fork_choice_sha256'])
    assert read(choice)['fork'] == config['fork']
    folder = choice.parent/config['fork']['kind']
    assert sha(choice.parent/'manifest.json') == read(choice)['manifest_sha']
    manifest = read(choice.parent/'manifest.json')
    assert manifest['code']['paired.py'] == digests['memoir_forknet.py']
    train = read(folder/'log.json')
    assert train['weights_sha'] == digests['branch.pt'] and sha(folder/'state.pt') == train['state_sha']
    assert train['training'] == sha(choice.parent/'manifest.json')
    assert all(s['split'] == 'train_fit' for s in manifest['summaries'].values())
    train = {k: v for k, v in train.items() if k != 'epochs'}
    summary = dict(tag=tag, split='train_dev', deployed_files=digests, training=train,
                   head_sha=config['head_sha256'], decoder=config['decoder'], fork=config['fork'],
                   choice_sha=sha(choice), manifest_sha=sha(choice.parent/'manifest.json'))
    for phase in SOURCE:
        report = read(where/(phase+'-audit.json'))
        assert report['config'] == config['fork'] and report['deployed_files'] == digests
        assert report['git'] == manifest['git']
        assert report['result'] == read(where/phase/'summary.json')
        assert report['result']['timeline_sha256'] == sha(where/phase/'timeline.jsonl.gz')
        assert report['proof']['audit_sha'] == sha(Path(__file__))
        summary[phase] = report
    groups = [summary[k] for k in SOURCE]
    summary['net'] = sum(g['result']['successes'] - g['reference']['successes'] for g in groups)
    n = sum(g['result']['n'] for g in groups)
    summary['delta_sr_pp'] = 100 * summary['net'] / n
    summary['delta_spl_pp'] = sum(g['matched']['delta_spl_pp'] * g['result']['n'] for g in groups) / n
    summary['eligible'] = check_eligibility(summary)
    print(tag, 'net', summary['net'], 'SPL delta pp', summary['delta_spl_pp'], 'eligible', summary['eligible'])
    return summary


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Audit requires enabled assertions.')
    phase = sys.argv[1]
    for tag in sys.argv[2:]:
        if phase == 'selection':
            write(D/tag/'selection.json', selection(tag))
        else:
            write(D/tag/(phase+'-audit.json'), evaluate(tag, phase))
