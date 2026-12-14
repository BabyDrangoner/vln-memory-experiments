"""Offline target join only. No path annotation or continuation enters the inference inputs."""
from pathlib import Path
import json,gzip,hashlib,sys
from collections import Counter

ROOT=Path.home()/'runs'
BANK=ROOT/'h14-crossmem-20261213/prep1/bank'
BASE=ROOT/'h14-graft-20261213/cache1/cache'
SOURCE=ROOT/'h14-counter-20261213/collect1'
ANNO=Path.home()/'projects/Memoir/datasets/R2R/annotations/R2R_train_enc.json'
FIT=['clean','natural','mid','more','hard']
DEV=['discovery','confirm']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def stream(p):
    with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def dump(p,r):
    with p.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
def future(path,root,groups):
    assert len(groups)==2 and all(1<=len(s)<=6 for s in groups)
    # Off-route forks carry no imitation loss. Do not snap them to a reference node.
    ok=path.count(root)==1
    suffix=path[path.index(root)+1:] if ok else []
    return ok,[[suffix.index(v)+1 if v in suffix else 0 for v in g]+[0]*(6-len(g)) for g in groups]
def label(panel,paths):
    m=read(BANK/(panel+'.json'))
    assert m['split']==('train_fit' if panel in FIT else 'train_dev')
    src=SOURCE/panel/'timeline.jsonl.gz'
    slots=BANK/(panel+'.jsonl.gz')
    assert sha(src)==m['source'] and sha(slots)==m['index']
    assert sha(BASE/(panel+'.json'))==m['labels']
    ref=read(BASE/(panel+'.json'))['labels']
    ix=stream(slots);out=[];owner=None;stats=Counter()
    for line in stream(src):
        row=line['native'];iid=row['iid'];path=paths[iid.split('_')[0]]
        assert path['scan']==row['scan'] and path['path'][0]==row['events'][0]['at']
        tour=row['events'][0]['robot_tour']
        if owner!=tour:owner=tour;bank={}
        assert len(bank)==row['events'][0]['clock']
        trials={r['fork']['t']:r['fork'] for r in line['trials']};seen=set()
        for e in row['events']:
            if e['event']=='physical_panorama':
                assert e['stamp']==len(bank)+1 and e['at'] not in bank
                bank[e['at']]=iid
            if e['event']!='memory_forward':continue
            root=e['virtual_vp'];seen.add(root);t=e['decision']
            if t not in trials:continue
            f=trials[t];uid,step,groups=next(ix);r=ref[len(out)]
            assert uid==iid==r['iid'] and step==t==r['t'] and root==r['origin']
            assert f['clock']==r['clock']==len(bank)
            assert [s[0] for s in groups]==[r['a'],r['b']]==[f['a'],f['b']]
            assert all(v in bank and bank[v]!=iid and v not in seen for g in groups for v in g)
            valid,hops=future(path['path'],root,groups)
            sides=[any(g) for g in hops]
            stats.update(forks=1,on_route=valid,covered=any(sides),both=all(sides),
                         only_a=sides[0] and not sides[1],only_b=sides[1] and not sides[0],
                         beyond=any(any(g[1:]) for g in hops),slots=sum(len(s) for s in groups),
                         correct_a_anchor=hops[0][0]>0,correct_b_anchor=hops[1][0]>0)
            out.append([valid,hops])
    assert next(ix,None) is None and len(out)==m['pairs']==len(ref)
    return out,dict(stats)
def main():
    folder=Path('labels');folder.mkdir()
    source=read(BANK/'manifest.json')
    assert sha(ANNO)==source['frozen']['upstream']['tokens']
    paths={str(x['path_id']):x for x in read(ANNO)}
    panels={};scans=set()
    for name in FIT+DEV:
        houses=set(read(SOURCE/name/'identity.json')['tours'])
        assert scans.isdisjoint(houses);scans.update(houses)
        data,report=label(name,paths)
        p=folder/(name+'.json');dump(p,data)
        panels[name]=dict(metrics=report,sha=sha(p),bank=read(BANK/(name+'.json')),scans=len(houses))
        print(name,report,flush=True)
    dump(folder/'summary.json',dict(panels=panels,source=sha(Path(__file__)),annotation=sha(ANNO),
        git=read(Path('revision.json')),base=sha(BANK/'manifest.json'),scope='train_fit, train_dev only'))
if __name__=='__main__':main()
