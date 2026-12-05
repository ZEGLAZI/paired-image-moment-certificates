"""Original JWS block transformation used in the frozen full descriptor."""
import numpy as np

def transformed(raw,n,orbit=False):
    u,v=np.triu_indices(n)
    a=raw.astype('float64')
    a[...,:len(u)]*=np.where(u==v,1.,np.sqrt(2))
    if not orbit: return a
    partition={}
    for idx,(i,j) in enumerate(zip(u,v)):
        key=min(tuple(sorted(((i+b)%6 if i<6 else i,(j+b)%6 if j<6 else j))) for b in range(6))
        partition.setdefault(key,[]).append(idx)
    assert len(partition)==13
    return np.stack([a[...,b].mean(-1) for b in partition.values()],axis=-1)
