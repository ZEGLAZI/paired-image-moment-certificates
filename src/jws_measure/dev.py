"""Choose acquisition order using only the original tight sedimentary development field."""
import time
import numpy as np,pandas as pd
from dataset import R
from features import read_manifest,LKEYS,CKEYS
from model import Model,Cap
def load(scene):
    d=read_manifest(scene);n=int((d.role=='ref').sum())
    with np.load(R/f'{scene}_blocks.npz') as f:raw={k:f[k] for k in f.files}
    return d,n,raw,Model(raw,n)
def rows(raw,m,n):
    e,p=m.rings(*(raw[k][n:] for k in ('E7','E8','P')))
    for j in range(len(e)):
        a=m.angular(e[j],m.angles(p[j]))
        b={k:m.pooled(k,raw[k][j+n]) for k in LKEYS+CKEYS}
        yield a,b
if __name__=='__main__':
    while not (R/'SedTight_blocks.npz').exists():time.sleep(2)
    d,n,raw,m=load('SedTight');qs=list(rows(raw,m,n))
    opts=[LKEYS,CKEYS,CKEYS[:3],CKEYS[:6],CKEYS[:2],('L4','L2'),('L4','L1'),('L2','L1'),('L4',),('L2',),('L1',),tuple(k for k in CKEYS if k.endswith('4')),tuple(k for k in CKEYS if k.endswith('1'))]
    for missing in opts:
        gate=Cap(m,missing);counts=[0,0,0]
        for ang,b in qs:
            win,_=m.classify(ang,b);h,a,t=gate.inputs(ang,b)
            for l,mode in enumerate(('separate','one','shared')):
                k,lower=gate.decide(h,a,t,mode)
                assert lower<=0 or k==win
                counts[l]+=lower>1e-8
        print(missing,*counts,len(qs),flush=True)
