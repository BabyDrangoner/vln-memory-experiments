"""The same causal trigger in collection and in the deployed policy."""
def fork_at(v,step,graph,logits,pool,iid):
    if step>=14 or max(logits,key=logits.get) is None:return None
    moves=sorted((u for u in logits if u is not None),key=logits.get,reverse=True)
    if len(moves)<2:return None
    a,b=moves[:2]
    if logits[a]-logits[b]>=4.:return None
    if not all(k in pool.photos and pool.photos[k]['origin_iid']!=iid for k in [a,b]):return None
    one,two=[graph.graph.path(v,k) for k in (a,b)]
    if one[0]==two[0]:return None
    return a,b,one,two
