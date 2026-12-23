"""Convert train-only annotations to stable compact indices for streaming DAgger."""
import hashlib,os,pickle,ijson,json,random,array
from pathlib import Path
import numpy as np, networkx as nx, h5py
from utils.data import load_nav_graphs
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'datasets/R2R'
p=D/'annotations'
out=ROOT/'fit'
out.mkdir(exist_ok=True)
def sha(f):
 with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
pins=json.loads((ROOT/'gsa-data.json').read_bytes())['hashes']
paths=[p/'ESA_Dataset/Train/R2R_train_enc.json',p/'R2R_prevalent_aug_train_enc.json']
graphs={};meta={}
for label,fn in zip(('train_fit','aug_fit'),paths):
 key=str(fn.relative_to(D));assert sha(fn)==pins[key]
 scans=set();episodes=[];ids=array.array('i');indices=[0];idx=array.array('i')
 with fn.open('rb') as r:
    for item in ijson.items(r,'item',use_float=True):
        scan=item['scan']
        scans.add(scan)
        for v in item['instr_encodings']:
            assert 0<len(v)<=512
            ids.extend(v);indices.append(len(ids));idx.append(len(episodes))
        episodes.append((scan,item['path'],item['heading']))
 print(label,len(episodes),len(scans),len(idx),max(np.diff(indices)),list(scans)[:2],flush=True)
 assert label=='train_fit' or scans<=set(graphs),scans-set(graphs)
 obj=(episodes,np.asarray(ids),np.asarray(indices),np.asarray(idx))
 with open(out/(label+'.pkl'),'wb') as dst:pickle.dump(obj,dst,protocol=5)
 meta[label]=dict(records=len(episodes),n=len(idx),annotations=key,sha256=sha(out/(label+'.pkl')))
 if label=='train_fit':
    for scan in sorted(scans):
        g=load_nav_graphs(str(D/'connectivity_full'),[scan])[scan]
        graphs[scan]=g
    with open(out/'distances.pkl','wb') as dst:pickle.dump({s:dict(nx.all_pairs_dijkstra_path_length(g,weight='weight')) for s,g in graphs.items()},dst,protocol=5)
    with h5py.File(next((D/'features').glob('*.hdf5')),'r') as f:
        views={};a=np.lib.format.open_memmap(out/'images.npy','w+',np.float32,(sum(map(len,graphs.values())),36,512))
        for s,g in graphs.items():
            for v in g:
                key=s+'_'+v
                a[len(views)]=f[key][:,:512]
                views[key]=len(views)
        a.flush()
        (out/'views.json').write_text(json.dumps(views,sort_keys=True))
        print('cached training observations',len(views))
def update():
 for name in ['distances.pkl','images.npy','views.json']:meta[name]=sha(out/name)
 (out/'identity.json').write_text(json.dumps(meta,sort_keys=True,indent=2))
 print(meta)
update()
