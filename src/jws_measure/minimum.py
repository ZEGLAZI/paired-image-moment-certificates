"""Minimum observation cost after the query is known, with a different-label witness per cheaper mask."""
import sys
import numpy as np
import pandas as pd
from dataset import R
from dev import load,rows
from native import Native
from cone import oracle
from shape_gate import CKEYS,LKEYS,SHAPE,FIXED,CODE,signs
from model import kernel,TOL
from policy import COST,CELLS,finite
BITS=np.array([[(mask>>k)&1 for k in range(9)] for mask in range(512)],dtype=bool)
WEIGHTS=(BITS@COST).astype(int)
MASK_ORDER=sorted(range(512),key=lambda j:(WEIGHTS[j],-int(BITS[j].sum()),j))
def attainable(m):
    grids=[]
    for k,name in enumerate(CKEYS):
        n=CELLS[k]
        v=CODE[:-1,None]+np.diff(CODE)[:,None]*np.arange(n+1)[None,:]/n
        center,scale=m.stats[name]
        grids.append(np.unique(np.clip((v.ravel()-center[7])/scale[7],-12,12)))
    return grids
def encode(z,grids,known):
    idx=np.full(9,-1,dtype=np.int16)
    for k in np.flatnonzero(~known):
        g=grids[k];j=np.searchsorted(g,z[k]);j=max(0,min(j,len(g)-1))
        if j>0 and abs(g[j-1]-z[k])<abs(g[j]-z[k]):j-=1
        idx[k]=j
    return idx
def decode(idx,true,grids):
    z=true.copy()
    for k in np.flatnonzero(idx>=0):z[k]=grids[k][idx[k]]
    return z
def flip(g,h,v,n2,beta,target,mask,lo,hi,proposed,grids):
    k=BITS[mask];mid=(lo+hi)/2
    for z in ([mid,proposed] if proposed is not None else [mid]):
        idx=encode(z,grids,k);val=g.full(h,v,n2,decode(idx,beta,grids))
        if val.max()-val[target]>TOL:return idx
    if np.all(k):return None
    ids=np.flatnonzero(~k);zb=np.broadcast_to(beta,(1<<len(ids),9)).copy()
    zb[:,ids]=(hi[ids]+lo[ids])/2+signs(len(ids))*(hi[ids]-lo[ids])/2
    norms=np.sqrt(n2+np.sum(zb*zb,axis=1));p=v[None,:]+zb@g.U.T
    zscores=kernel(h[None,:]+np.divide(p,norms[:,None],out=np.zeros_like(p),where=norms[:,None]>0))@g.m.A+g.m.prior
    dif=zscores.max(1)-zscores[:,target];best=int(dif.argmax())
    return encode(zb[best],grids,k) if dif[best]>TOL else None

def run(scene):
    d,n,raw,m=load(scene);g=Native(m);grids=attainable(m);dec=[];qids=[];masks=[];codes=[];numeric=[]
    for j,(ang,blocks) in enumerate(rows(raw,m,n)):
        z=np.concatenate([blocks[k] for k in CKEYS]);beta=z[SHAPE]
        h,v,n2=g.inputs(ang,np.concatenate([blocks[k] for k in LKEYS]),z[FIXED]);target=int(g.full(h,v,n2,beta).argmax());opens=[];checked=0
        numeric.append((h,v,n2,beta))
        for mask in MASK_ORDER:
            known=BITS[mask];lo=g.low.copy();hi=g.high.copy();lo[known]=hi[known]=beta[known]
            i,status,rv,ww=g.check(h,v,n2,lo,hi,'cone');checked+=1;via='continuous'
            if status!=1:
                k,marg=finite(g,h,v,n2,lo,hi)
                if marg>TOL:i,status,via=k,1,'codes'
            if status==1:
                assert i==target
                # Independently re-evaluate the positive sufficient set in a different implementation.
                if via=='continuous':
                    zproof={};i2,sign,_=oracle(g,h,v,n2,lo,hi,certificate=zproof)
                    assert sign=='safe' and i2==target,(scene,j,mask,sign)
                break
            idx=flip(g,h,v,n2,beta,target,mask,lo,hi,ww,grids)
            if idx is None:opens.append(mask)
            else:
                qids.append(j);masks.append(mask);codes.append(idx)
        else:raise AssertionError('fully observed score is not strict')
        lb=min([WEIGHTS[k] for k in opens]+[WEIGHTS[mask]])
        dec.append(dict(query=d.iloc[n+j]['name'],object=d.iloc[n+j].object,winner=d.iloc[target].object,
                        upper=WEIGHTS[mask],lower=lb,mask=mask,positive=via,checked=checked,unresolved=len(opens)))
    obs=pd.DataFrame(dec);obs.to_csv(R/f'{scene}_minimum.csv',index=False)
    np.savez_compressed(R/f'{scene}_lower_witnesses.npz',query=np.asarray(qids,dtype=np.int16),mask=np.asarray(masks,dtype=np.int16),code=np.array(codes,dtype=np.int16).reshape(-1,9))
    np.savez_compressed(R/f'{scene}_numeric.npz',h=np.stack([x[0] for x in numeric]),v=np.stack([x[1] for x in numeric]),norm2=np.array([x[2] for x in numeric]),beta=np.stack([x[3] for x in numeric]),U=g.U,A=m.A,prior=m.prior,ref=d.object.iloc[:n].to_numpy(dtype='U'),query=d['name'].iloc[n:].to_numpy(dtype='U'),lo=g.low,hi=g.high,**{f'grid{k}':a for k,a in enumerate(grids)},**{f'codes{k}':a for k,a in enumerate(g.codes)})
    print(scene,len(obs),'exact',int((obs.upper==obs.lower).sum()),'mean/median upper',obs.upper.mean(),obs.upper.median(),'lower',obs.lower.mean(),'witnesses',len(qids),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
