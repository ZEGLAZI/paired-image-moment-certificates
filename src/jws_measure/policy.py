"""Which colour moment to measure when two admissible descriptions give opposite labels."""
import numpy as np
from shape_gate import CKEYS,CODE
from model import kernel,TOL
COST=np.repeat([16.,4.,1.],3)
CELLS=np.tile([16,4,1],3)
def choose(g,h,v,norm2,lo,hi,i,rival,witness,policy):
    mask=hi>lo
    if not mask.any():raise ValueError('all measurements already available')
    if policy=='cheap' or (policy=='witness' and witness is None):
        return int(np.where(mask,COST,np.inf).argmin())
    mid=(hi+lo)/2;rc=np.sqrt(norm2+mid@mid);p=v+g.U@mid
    if policy=='gradient':
        scores=g.full(h,v,norm2,mid);scores[i]=-np.inf;rival=scores.argmax()
        D=g.m.A[:,i]-g.m.A[:,rival];grad=D*(8+2*(h+p/rc))
        deriv=(g.U.T@grad)/rc-(p@grad)*mid/rc**3
        utility=np.abs(deriv)*(hi-lo)/COST
    else:
        z=np.asarray(witness);rw=np.sqrt(norm2+z@z);q=v+g.U@z
        D=g.m.A[:,i]-g.m.A[:,rival]
        alpha=(h*h+8*h)@D+39*(g.m.prior[i]-g.m.prior[rival])
        beta=D*(8+2*h)
        coeff=(z+mid)*(alpha+((p+q)@beta)/(2*(rc+rw)))
        coeff+=(rw+rc)/2*(g.U.T@beta)+g.U.T@(D*(p+q))
        split=(z-mid)*coeff
        left=39*(rw*rw*(g.full(h,v,norm2,z)[i]-g.full(h,v,norm2,z)[rival])
                 -rc*rc*(g.full(h,v,norm2,mid)[i]-g.full(h,v,norm2,mid)[rival]))
        assert np.isclose(split.sum(),left,rtol=2e-8,atol=2e-8) and left<0
        utility=-split/COST
    return int(np.where(mask,utility,-np.inf).argmax())

def finite(g,h,v,n2,lo,hi):
    unknown=np.flatnonzero(hi>lo)
    if len(unknown)!=1 or CELLS[unknown[0]]!=1:return -1,-np.inf
    k=unknown[0]
    z=np.broadcast_to(lo,(len(g.codes[k]),9)).copy();z[:,k]=g.codes[k]
    r=np.sqrt(n2+np.sum(z*z,axis=1));p=v[None,:]+z@g.U.T
    s=h+np.divide(p,r[:,None],out=np.zeros_like(p),where=r[:,None]>0)
    scores=kernel(s)@g.m.A+g.m.prior;i=int(scores[0].argmax());diff=scores[:,[i]]-scores;diff[:,i]=np.inf
    return i,float(diff.min())
