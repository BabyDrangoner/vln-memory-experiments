import networkx as nx
from types import SimpleNamespace
from terminal import choose,NATIVE,COVER

g=nx.DiGraph()
g.add_weighted_edges_from([('A','B',2),('B','A',2),('B','C',2),('B','D',3),('A','E',3),('E','D',1)])
pool=SimpleNamespace(photos={'A','B','E'},graph=g)
def end(d,front,pose='A'):
    return choose(pool,pose,'A',{'A':9.},{None:9.,**front},d)[0]
assert end(NATIVE,{'C':8.})=='A'
assert end(COVER,{'C':8.})=='B'
assert end(COVER,{'C':-5.})=='A'
assert end(COVER,{'D':9.})=='A'
pool.photos.remove('B')
assert end(COVER,{'C':8.})=='A'
pool.photos.add('B')
g.remove_edge('A','B')
assert end(COVER,{'C':8.})=='A'
print('Terminal coverage, 3m boundary, acquisition and directed reachability OK')
