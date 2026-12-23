from pathlib import Path
import requests, json,hashlib, concurrent.futures,os,time,sys
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'datasets/R2R'
rev='4fb5ed6685645065b5cf637b6b2239183471c856'
def get(p,rec=None):
 target=D/p
 target.parent.mkdir(parents=True,exist_ok=True)
 url=f'https://huggingface.co/datasets/xyz9911/Memoir/resolve/{rev}/{p}'
 for n in range(6):
    try:
        if not target.is_file():
            r=requests.get(url,timeout=100,stream=True)
            if r.status_code!=200:raise ValueError((p,r.status_code))
            with target.with_suffix('.part').open('wb') as f:
                for chunk in r.iter_content(1<<20):f.write(chunk)
            target.with_suffix('.part').replace(target)
        data=target.read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        if rec:
            assert len(data)==rec['size']
            if 'lfs' in rec:assert sha==rec['lfs']['oid']
            else:assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==rec['oid']
        return p,sha
    except Exception as err:
        if n==5:raise RuntimeError((p,str(err)[:125])) from None
        time.sleep(2**n)
def main():
 r=requests.get(f'https://huggingface.co/api/datasets/xyz9911/Memoir/tree/{rev}?recursive=true',timeout=35)
 r.raise_for_status()
 tree={i['path']:i for i in r.json() if i['type']=='file'}
 items=[p for p in tree if p.startswith('annotations/ESA_Dataset/') and ('/Train/' in p or '/Basic/' in p or '/Scene/' in p or '/Test/Residential/User/' in p)]
 aug='annotations/R2R_prevalent_aug_train_enc.json'
 print(len(items),list(tree)[:1],aug in tree,flush=True)
 scans=set(); hashes={}
 with concurrent.futures.ThreadPoolExecutor(7) as pool:
    augget=pool.submit(get,aug,tree[aug])
    for p,sha in pool.map(lambda p:get(p,tree[p]),items):
        hashes[p]=sha
        rows=json.loads((D/p).read_bytes())
        s={v['scan'] for v in rows}
        print(p,len(s),len(rows),sum(len(v['instr_encodings']) for v in rows),sorted(s)[:2],max(len(t) for v in rows for t in v['instr_encodings']),flush=True)
        scans.update(s)
    assert len(items)==12
    inputs=[f'connectivity_full/{s}_connectivity.json' for s in sorted(scans|{'2t7WUuJeko7'})]
    for p,sha in pool.map(lambda p:get(p,tree.get(p)),inputs):hashes[p]=sha
    hashes[aug]=augget.result()[1]
    (D/'connectivity_full/scans.txt').write_text(''.join(s+'\n' for s in sorted(scans|{'2t7WUuJeko7'})))
    (ROOT/'gsa-data.json').write_text(json.dumps(dict(revision=rev,hashes=hashes),indent=2))
 print('verified',len(scans),flush=True)
if __name__=='__main__':main()
