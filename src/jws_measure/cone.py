"""Pairwise quadratic bounds on a radial projection of a box. No query labels enter a decision."""
import numpy as np
from shape_gate import signs
from model import kernel,TOL
class Rays:
    def __init__(self,H,lo,hi):
        self.H=H;self.lo=lo;self.hi=hi
        mid=(lo+hi)/2
        corners=mid+signs(len(mid))*(hi-lo)/2
        self.vertices=self.normalize(corners)
        self.center=self.normalize(mid[None])[0]
    def normalize(self,z):
        x=np.column_stack([np.full(len(z),self.H),z])
        return x/np.linalg.norm(x,axis=1,keepdims=True)
    def minimum(self,g):
        lo,hi,H=self.lo,self.hi,self.H
        rawlow=g[0]*H+np.minimum(g[1:]*lo,g[1:]*hi).sum()
        if rawlow>=0:
            s=self.vertices@g;k=s.argmin()
            return s[k]-1e-11,self.vertices[k]
        g0=-g[0];gz=-g[1:];left=0.;right=np.linalg.norm(g)/H+1e-12
        for _ in range(18):
            t=(left+right)/2
            d=H*(H*t-g0)+(np.maximum(0,t*lo-gz)*lo-np.maximum(0,gz-t*hi)*hi).sum()
            if d>=0:right=t
            else:left=t
        t=(right+left)/2
        x=np.clip(gz,t*lo,t*hi)
        r=gz-x;pol0=-np.maximum(r*lo,r*hi).sum()/H
        low=-np.linalg.norm(np.r_[g0-pol0,x])-1e-11
        s=np.r_[t*H,x];s/=np.linalg.norm(s)
        return low,s

def oracle(gate,h,v,norm2,lo,hi,rounds=12,selected=None,certificate=None):
    """Report a strict win, a counterexample in the continuous box, or an unresolved margin."""
    terms=gate.terms(h,v,norm2,lo,hi)
    if terms is None:return -1,'open',0
    i=int((kernel(terms[-3])@gate.m.A+gate.m.prior).argmax()) if selected is None else selected
    simple=gate.tangent(i,h,terms);simple[i]=np.inf
    if np.min(simple)>TOL:
        if certificate is not None:certificate.update(lower=float(simple.min()))
        return i,'safe',0
    mask=hi!=lo;fixed=~mask;H=np.sqrt(norm2+lo[fixed]@lo[fixed])
    if H<1e-10:return i,'open',0
    V=np.column_stack([(v+gate.U[:,fixed]@lo[fixed])/H,gate.U[:,mask]])
    rays=Rays(H,lo[mask],hi[mask])
    D=gate.contr[i][0];calls=0;unknown=False;lb_all=simple.copy()
    for j in np.argsort(simple):
        if simple[j]>TOL:break
        d=D[:,j];Q=V.T@(d[:,None]*V);Q=(Q+Q.T)/2
        b=V.T@((8+2*h)*d);a=(h*h+8*h)@d+39*(gate.m.prior[i]-gate.m.prior[j])
        lam=np.linalg.eigvalsh(Q)[0]-1e-10;P=Q-lam*np.eye(len(b));u=rays.center.copy()
        passed=False
        for _ in range(rounds):
            pu=P@u;grad=b+2*pu;lower,s=rays.minimum(grad);calls+=1
            lb_all[j]=max(lb_all[j],(a+lam-u@pu+lower)/39)
            if lb_all[j]>TOL:
                passed=True;break
            if a+b@s+s@Q@s < -39*TOL:
                if certificate is not None:
                    z=lo.copy();z[mask]=H*s[1:]/s[0]
                    certificate.update(witness=z.tolist(),rival=int(j),margin=(a+b@s+s@Q@s)/39)
                return i,'witness',calls
            move=s-u;den=2*move@P@move;gap=-grad@move
            if gap<1e-12:break
            u=u+(1 if den<=1e-16 else np.clip(gap/den,0,1))*move
        if not passed:unknown=True
    if certificate is not None:certificate.update(lower=float(lb_all.min()))
    return i,'open' if unknown else 'safe',calls
