"""Read-only train_dev audit. Pass zero or more copied WSL run directories.

python3 audit.py outputs/h14-cfmem-20261213/{live1,shuffle1}
Each comparison is paired by tour and instruction. A changed incoming photo
bank indicates exposure to earlier decisions, not proof of a causal effect.
"""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2] / 'outputs/h14-counter-20261213'
PANELS = ('discovery', 'confirm')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_fork(f, event, fused, query, bank, seen, cfg, counts):
    a, b, t = f['a'], f['b'], f['t']
    assert t == event['decision'] < 14 and not event['terminal']
    assert f['origin'] == query['virtual_vp'] and f['physical'] == query['physical_vp']
    assert f['clock'] == len(bank)
    assert a == max(fused, key=fused.get)
    assert b == max((k for k in fused if k not in (None, a)), key=fused.get)
    assert all(bank[x][0] != query['_iid'] for x in (a, b))
    assert f['gap'] == fused[a] - fused[b] < 4.
    assert event['virtual_target'] == (b if f['switch'] else a)
    assert event['virtual_segment'] == f['second_path' if f['switch'] else 'first_path']
    assert len(f['branches']) == 2
    nodes, terminal = [], []
    for candidate, branch in zip((a, b), f['branches']):
        assert 1 <= len(branch) <= 7
        path = []
        for j, step in enumerate(branch, t + 1):
            assert step['t'] == j <= 14 and step['physical'] == f['physical']
            assert step['v'] == candidate == step['segment'][-1] and candidate not in seen
            assert (step['source'], step['stamp']) == bank[candidate][:2]
            assert step['stamp'] <= f['clock']
            path.append(candidate)
            scores = dict(step['evidence']['fused'])
            candidate = max(scores, key=scores.get)
        assert len(path) == 7 or j == 14 or candidate not in bank
        nodes.append(path)
        terminal.append(j == 14 or candidate is None)
        counts['preview_queries'] += len(path)

    first, second = f['first_path'][0], f['second_path'][0]
    assert first != second
    coords = (bank[x][3] for x in (f['origin'], first, second))
    root, u, v = coords
    dot = sum((x-r)*(y-r) for r, x, y in zip(root, u, v))
    # B is terminal either on STOP or at the final permitted decision.
    assert f['eligible'] == (dot >= 0 and terminal[1])
    p = f['p']
    assert len(p) == 4 and min(p) >= 0 and abs(sum(p)-1) < 1e-6
    score = p[2] - p[1] + cfg['weight'] * f['spl_delta']
    assert abs(score-f['score']) < 1e-10
    assert f['switch'] == (f['eligible'] and score >= cfg['threshold'])
    counts['fork_calls'] += 1
    counts['fork_switches'] += f['switch']
    counts['eligible'] += f['eligible']
    counts['intersect'] += bool(set(nodes[0]) & set(nodes[1]))
    if 'mode' not in cfg:
        return

    groups = f['neighbors']
    assert len(groups) == len(f['exclusive']) == len(f['attention']) == 2
    for side, group in enumerate(groups):
        assert 1 <= len(group) <= 6 and len(set(group)) == len(group)
        assert group[0] == (a, b)[side] and set(group).isdisjoint(seen)
        assert all(x in bank and bank[x][0] != query['_iid'] for x in group)
        # Verify the maximum search radius from observed edges alone.
        reachable = {group[0]}
        for _ in range(4):
            wave = {other for x in reachable for other in bank[x][5] if other in bank}
            reachable |= wave - seen - {a, b}
        assert set(group) <= reachable
        rival = set(groups[1-side]) | set(nodes[1-side])
        exclusive = [x not in rival for x in group] + [False]*(6-len(group))
        assert f['exclusive'][side] == exclusive
        counts['slots'] += len(group)
        counts['exclusive_slots'] += sum(exclusive)
        valid = [i < len(group) for i in range(6)] if cfg['mode'] == 'all' else exclusive
        weights = f['attention'][side]
        assert len(weights) == 7
        for j, w in enumerate(weights):
            assert len(w) == 6 and min(w) >= 0 and sum(w) <= 1.000001
            assert all(x == 0 for x, ok in zip(w, valid) if not ok or j >= len(nodes[side]))


def episode(r, bank, cfg):
    iid, events = r['iid'], r['events']
    reset = events[0]
    assert reset['event'] == 'reset' and reset['clock'] == len(bank)
    start = tuple((k, *v[:3]) for k, v in bank.items())
    log = r.get('fork_log', [])
    assert len(log) <= 2 and not any(f['switch'] for f in log[:-1])
    assert [f['t'] for f in log] == sorted({f['t'] for f in log})
    forks = {f['t']: f for f in log}
    counts = Counter()
    actual = [reset['at']]
    expected, seen, actions = reset['at'], set(), []
    meters = 0.
    pending = None
    for i, e in enumerate(events[1:], 1):
        kind = e['event']
        if kind == 'actual_graph_action':
            assert e['from_vp'] == actual[-1] and pending is None
            for x, y, *_ in e['simulated_edges']:
                assert x == actual[-1]
                actual.append(y)
            assert e['to'] == actual[-1]
            meters += e['charged_m']
        elif kind == 'physical_panorama':
            assert e['at'] == actual[-1] and e['at'] not in bank and pending is None
            assert e['stamp'] == len(bank)+1
            adjacent = {x[0] for x in e['visible']}
            for node, item in bank.items():
                if node in adjacent or e['at'] in item[5]:
                    adjacent.add(node)
                    item[5].add(e['at'])
            bank[e['at']] = (iid, e['stamp'], e['real_view'], e['position'], len(actions), adjacent)
            counts['real_panorama_acquisitions'] += 1
        elif kind == 'memory_forward':
            assert pending is None and e['decision'] == len(actions)
            assert e['physical_vp'] == actual[-1] and e['virtual_vp'] == expected
            assert e['current_clock'] == len(bank) and e['source_stamp'] <= len(bank)
            assert (e['source_iid'], e['source_stamp']) == bank[expected][:2]
            assert e['source_step'] == bank[expected][4]
            pending = dict(e, _iid=iid)
            seen.add(expected)
            counts['queries'] += 1
        elif kind == 'thought_action':
            t = e['decision']
            assert pending and t == len(actions)
            logits = r['evidence'][t]['fused']
            assert hashlib.sha256(json.dumps(logits).encode()).hexdigest() == e['logits_sha256']
            fused = dict(logits)
            if t in forks:
                check_fork(forks.pop(t), e, fused, pending, bank, seen, cfg, counts)
            elif not e['terminal']:
                assert e['virtual_target'] == max(fused, key=fused.get)
            expected = e['virtual_target']
            actions.append(expected)
            pending = None
        else:
            assert kind == 'physical_stop' and i == len(events)-1
            assert e['at'] == actual[-1] == expected
    assert events[-1]['event'] == 'physical_stop' and not forks and pending is None
    assert len(actions) == len(r['evidence']) <= 15 and actual == sum(r['paths'], [])
    for key in ('real_panorama_acquisitions', 'queries', 'fork_calls', 'fork_switches', 'preview_queries'):
        assert counts[key] == r['counts'].get(key, 0)
    score = r['score_dev']
    assert score['success'] == int(score['ne'] < 3) and 0 <= score['spl'] <= score['success']
    assert abs(score['meters'] - meters) < 1e-4
    changed = next(((f['t'], f['a'], f['b']) for f in log if f['switch']), None)
    return dict(iid=iid, tour=reset['robot_tour'], start=start, physical=actual, thought=actions,
                switch=changed, score=score, counts=counts)


def metrics(rows):
    n = len(rows)
    count = Counter(fork_calls=0, fork_switches=0, preview_queries=0)
    for item in rows:
        count.update(item['counts'])
    success = sum(x['score']['success'] for x in rows)
    mean = {k: math.fsum(x['score'][k] for x in rows)/n for k in ('ne', 'meters', 'spl')}
    mean['spl'] *= 100
    return dict(n=n, successes=success, sr=success*100/n, **mean, **count)


def panel(root, name, baseline):
    folder = root/name
    summary = read(folder/'summary.json')
    ident = read(folder/'identity.json')
    assert ident['split'] == summary['split'] == 'train_dev' and ident['panel'] == summary['arm'] == name
    assert summary['identity_sha256'] == sha(folder/'identity.json')
    timeline = folder/'timeline.jsonl.gz'
    assert summary['timeline_sha256'] == sha(timeline)
    config = ident['config']
    assert config['train_feature_drop'] == 0
    if baseline:
        assert ident['model'] == baseline['model'] and ident['tours'] == baseline['tours']
        for k in ident['sha'].keys() & baseline['sha'].keys():
            assert ident['sha'][k] == baseline['sha'][k]
    driver = 'drive.py' if baseline else 'collect.py'
    prefix, = [str(Path(x).parent)+'/' for x in ident['sha'] if Path(x).name == driver]
    for path, digest in ident['sha'].items():
        if path.startswith(prefix):
            local = root/path[len(prefix):]
            assert local.resolve().is_relative_to(root.resolve()) and sha(local) == digest, str(local)
    cfg = config.get('crossmem', config.get('fork', {}))
    if 'crossmem' in config:
        folder_model = root/'model'
        assert ident['git'] == read(root/'revision.json')
        assert all(config[k] == v for k, v in read(folder_model/'config.json').items())
        assert cfg == read(folder_model/'policy.json')
        assert cfg['weights_sha'] == config['crossmem_deploy_sha256'] == sha(folder_model/'deploy.pt')
        assert cfg['teacher'] == sha(folder_model/'teacher.pt')
        assert config['crossmem_policy_sha256'] == sha(folder_model/'policy.json')
        for key, digest in cfg['code'].items():
            assert sha(folder_model/key) == digest
    rows = []
    with gzip.open(timeline, 'rt') as stream:
        for scan, tours in ident['tours'].items():
            for number, ids in enumerate(tours):
                bank = {}
                for iid in ids:
                    frame = json.loads(next(stream))
                    row = frame.get('native', frame)
                    assert row['iid'] == iid and row['scan'] == scan
                    assert row['events'][0]['robot_tour'] == f'{scan}/{number}'
                    rows.append(episode(row, bank, cfg))
        assert next(stream, None) is None
    result = metrics(rows)
    for key in ('n', 'successes', 'sr', 'spl', 'ne', 'meters'):
        if key in summary:
            assert abs(result[key]-summary[key]) < 1e-8, key
    for key in ('queries', 'real_panorama_acquisitions', 'fork_calls', 'fork_switches', 'preview_queries'):
        assert result.get(key, 0) == summary['counts'].get(key, 0)
    result.update(summary_sha256=sha(folder/'summary.json'), identity_sha256=summary['identity_sha256'],
                  timeline_sha256=summary['timeline_sha256'])
    if 'crossmem' in config:
        result.update(mode=cfg['mode'], seed=cfg['seed'], threshold=cfg['threshold'], weight=cfg['weight'],
                      train_sha=cfg['train_sha'], weights_sha=cfg['weights_sha'], teacher_sha=cfg['teacher'])
    return rows, result, ident


def compare(old, new, cases):
    assert len(old) == len(new)
    out = Counter()
    for a, b in zip(old, new):
        assert (a['tour'], a['iid']) == (b['tour'], b['iid'])
        sr = b['score']['success'] - a['score']['success']
        spl = b['score']['spl'] - a['score']['spl']
        switch = a['switch'] != b['switch']
        moved = a['physical'] != b['physical']
        exposed = a['start'] != b['start']
        no_switch = a['switch'] is None and b['switch'] is None
        out.update(rescued=sr > 0, lost=sr < 0, net=sr, switch_changed=switch, physical_changed=moved,
                   thought_changed=a['thought'] != b['thought'], endpoint_changed=a['physical'][-1] != b['physical'][-1],
                   incoming_changed=exposed, changed_bank_and_path=exposed and moved,
                   changed_bank_and_path_no_switch=exposed and moved and no_switch,
                   rescued_no_switch=sr > 0 and no_switch, lost_no_switch=sr < 0 and no_switch)
        if cases is not None and (switch or moved or sr or spl):
            cases.append(dict(iid=b['iid'], tour=b['tour'], delta_sr=sr, delta_spl=spl,
                              physical_changed=moved, incoming_changed=exposed,
                              switch_t=[x['switch'][0] if x['switch'] else None for x in (a, b)]))
    new_score, old_score = metrics(new), metrics(old)
    return dict(out, sr_pp=new_score['sr']-old_score['sr'], spl_pp=new_score['spl']-old_score['spl'])


def main(paths):
    if not __debug__:
        raise RuntimeError('Audit requires Python assertions')
    runs = [('H14V2', BASE/'collect1'), ('check2', BASE/'check2')]
    runs += [(x.name, x) for x in paths]
    report, refs, data = {}, {}, {}
    for key, root in runs:
        assert key not in report, 'Use distinct run names'
        report[key], data[key] = {}, {}
        for p in PANELS:
            rows, report[key][p], ident = panel(root, p, refs.get(p))
            data[key][p] = rows
            refs.setdefault(p, ident)
        assert not (refs['discovery']['tours'].keys() & refs['confirm']['tours'].keys())
        data[key]['pooled'] = data[key]['discovery'] + data[key]['confirm']
        report[key]['pooled'] = metrics(data[key]['pooled'])
        for base, _ in runs[:3]:
            if base == key:
                break
            cases = []
            report[key]['vs_'+base] = {p: compare(data[base][p], data[key][p], cases if p == 'pooled' else None)
                                       for p in (*PANELS, 'pooled')}
            report[key]['vs_'+base]['cases'] = cases
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main([Path(x) for x in sys.argv[1:]])
