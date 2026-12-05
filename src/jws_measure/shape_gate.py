"""Certified class contrasts with a common, unknown normalization for withheld shape coordinates."""
from functools import lru_cache
import numpy as np
from model import kernel,unit,TOL
from features import CKEYS,LKEYS,source
CODE=np.unique(source.MG_BETA_GRID.log().to(__import__('torch').float16).numpy().astype(float))
SHAPE=np.arange(7,72,8)
FIXED=np.setdiff1d(np.arange(72),SHAPE)
ORDER=(6,7,8,3,4,5,0,1,2)
BATCHES=(ORDER[:6],ORDER[6:7],ORDER[7:8],ORDER[8:])

@lru_cache(maxsize=10)
def signs(dim):
    rows=np.arange(1<<dim,dtype=np.int32)[:,None]
    return (2*((rows>>np.arange(dim))&1)-1).astype(float)

def lowratio(lo,hi,nmin,nmax):
    return np.minimum(lo/nmin,lo/nmax),np.maximum(hi/nmin,hi/nmax)

def linear_support(c,w,known2,lo,hi):
    """Lower bound of (c+w*z)/||(known,z)||; exact at positive extrema and in the polar limit."""
    c=np.atleast_1d(c);w=np.atleast_2d(w);a=np.sqrt(known2)
    if a<1e-10:raise ValueError('zero known component in cone support')
    fixed=lo==hi
    c=c+w[:,fixed]@lo[fixed];a=np.sqrt(a*a+lo[fixed]@lo[fixed])
    lo,hi,w=lo[~fixed],hi[~fixed],w[:,~fixed]
    if len(lo)==0:return c/a
    mid=(lo+hi)/2;rad=(hi-lo)/2
    nonneg=(c+w@mid-np.abs(w)@rad)>=-1e-12
    out=np.empty_like(c)
    if nonneg.any():
        corners=mid+signs(len(mid))*rad
        out[nonneg]=np.min((c[nonneg,None]+w[nonneg]@corners.T)/np.sqrt(a*a+np.sum(corners*corners,axis=1)),axis=1)
        # If the numerical guard treated a slightly negative numerator as nonnegative,
        # subtract its conservative box-wide magnitude as well.
        out[nonneg]-=2e-12/a
    if (~nonneg).any():
        g0=-c[~nonneg]/a;g=-w[~nonneg]
        left=np.zeros(len(g));right=np.sqrt(g0**2+np.einsum('ij,ij->i',g,g))/a+1e-12
        for _ in range(13):
            s=(left+right)/2
            lower=s[:,None]*lo;upper=s[:,None]*hi
            d=a*(a*s-g0)+np.sum(np.maximum(0,lower-g)*lo-np.maximum(0,g-upper)*hi,axis=1)
            right=np.where(d>=0,s,right);left=np.where(d<0,s,left)
        s=(left+right)/2
        x=np.clip(g,s[:,None]*lo,s[:,None]*hi);z=g-x
        pol=-np.maximum(z*lo,z*hi).sum(1)/a
        out[~nonneg]=-np.sqrt((g0-pol)**2+np.einsum('ij,ij->i',x,x))
    return out-1e-11

def cubic_min(a,b,c):
    # Minimum of a*x+b*x^2+c*x^3 on [-1,1], with real stationary points.
    f=lambda x:((c*x+b)*x+a)*x
    result=np.minimum(f(-1.),f(1.))
    disc=b*b-3*c*a
    valid=(disc>=-1e-14)&(np.abs(c)>1e-14)
    dd=np.sqrt(np.maximum(0,disc))
    for root in ((-b-dd)/(3*np.where(valid,c,1)),(-b+dd)/(3*np.where(valid,c,1))):
        result=np.minimum(result,np.where(valid&(abs(root)<=1),f(root),np.inf))
    nearly=np.abs(c)<=1e-14
    x=np.clip(-a/(2*np.where(b!=0,b,1)),-1,1)
    result=np.minimum(result,np.where(nearly&(b>0),a*x+b*x*x-np.abs(c),np.inf))
    return result-1e-13

class ShapeGate:
    def __init__(self,m):
        self.m=m;self.U=m.refs[1][:,SHAPE]/2;self.F=m.refs[1][:,FIXED]/2
        self.codes=[]
        for k in CKEYS:
            mean,scale=[q[7] for q in m.stats[k]]
            self.codes.append(np.clip((CODE-mean)/scale,-12,12))
        self.low=np.array([v[0] for v in self.codes]);self.high=np.array([v[-1] for v in self.codes])
        self.contr=[]
        for i in range(m.n):
            D=m.A[:,[i]]-m.A
            quad=np.einsum('rk,rj,rl->jkl',self.U,D,self.U,optimize=True)
            self.contr.append((D,quad,m.prior[i]-m.prior))
    def inputs(self,angular,lum,scatter):
        h=angular+.5*self.m.refs[0]@unit(np.asarray(lum).ravel())
        f=np.asarray(scatter).ravel()
        return h,self.F@f,float(f@f)
    def full(self,h,v,norm2,beta):
        norm=np.sqrt(norm2+beta@beta)
        q=h+(v+self.U@beta)/norm if norm else h
        return kernel(q)@self.m.A+self.m.prior
    def terms(self,h,v,norm2,lo,hi):
        mid=(lo+hi)/2;rad=(hi-lo)/2
        n0=norm2+mid@mid
        rmin=np.sqrt(norm2+np.clip(0,lo,hi)@np.clip(0,lo,hi))
        ext=np.maximum(np.abs(lo),np.abs(hi));rmax=np.sqrt(norm2+ext@ext)
        if rmin<1e-12:return None
        p=v+self.U@mid
        sigma=np.abs(self.U)@rad
        s0=h+p/np.sqrt(n0)
        sl,su=lowratio(p-sigma,p+sigma,rmin,rmax)
        sl=h+np.maximum(-.5,sl);su=h+np.minimum(.5,su)
        return mid,rad,n0,rmin,rmax,p,s0,sl,su
    def separate(self,i,terms):
        D,_,prior=self.contr[i];sl,su=terms[-2:]
        return kernel(sl)@np.maximum(D,0)+kernel(su)@np.minimum(D,0)+prior
    def tangent(self,i,h,terms):
        D,_,prior=self.contr[i];mid,rad,n0,rmin,rmax,p,s0,sl,su=terms
        coeff=D*(8+2*s0[:,None]);centre=p@coeff
        width=np.abs(coeff.T@self.U)@rad
        lower=lowratio(centre-width,centre+width,rmin,rmax)[0]-centre/np.sqrt(n0)
        maxsq=np.maximum(np.square(sl-s0),np.square(su-s0))
        return kernel(s0)@D+prior+(lower+maxsq@np.minimum(D,0))/39
    def secant(self,i,h,terms):
        D,Q,prior=self.contr[i];mid,rad,n0,rmin,rmax,p,_,_,_=terms
        alpha=(h*h+8*h)@D+39*prior
        lincoef=D*(8+2*h[:,None])
        L=p@lincoef;l=(lincoef.T@self.U)*rad[None,:]
        d=rad**2;s=2*mid*rad
        denom=rmin+rmax
        q0=(n0+rmin*rmax)/denom;q1=s/denom;q2=d/denom
        cc=p*p@D+alpha*n0+L*q0
        lin=2*((D*p[:,None]).T@self.U)*rad+alpha[:,None]*s+L[:,None]*q1+l*q0
        mat=Q*rad[None,:,None]*rad[None,None,:]
        diag=np.diagonal(mat,axis1=1,axis2=2)+alpha[:,None]*d+L[:,None]*q2+l*q1
        cubic=l*q2
        terms2=2*mat+l[:,:,None]*q1[None,None,:]+l[:,None,:]*q1[None,:,None]
        mixed2=np.abs(np.triu(terms2,1)).sum((1,2))
        mixed3=(np.abs(l)@(np.sum(q2)-q2))
        residual=np.minimum(0,L-np.abs(l).sum(1))*(rmax-rmin)**2/(4*denom)
        raw=cc+cubic_min(lin,diag,cubic).sum(1)-mixed2-mixed3+residual
        # The sign alone matters; convert to a conservative normalized margin for auditing.
        return raw/(39*np.where(raw>=0,rmax*rmax,rmin*rmin))
    def vertices(self,i,h,norm2,terms):
        D,Q,prior=self.contr[i];mid,rad,_,rmin,rmax,p,_,_,_=terms
        active=rad>0;d=rad[active]**2;denom=rmin+rmax
        delta=signs(int(active.sum()))*rad[active]
        # Candidate scores at the corners of the polynomial secant surrogate, shared across rivals.
        ncorner=p[None,:]+delta@self.U[:,active].T
        square=norm2+mid[~active]@mid[~active]+np.square(delta+mid[active]).sum(1)
        chord=(square+rmin*rmax)/denom
        poly=(h*h+8*h)[None,:]*square[:,None]+(8+2*h)[None,:]*ncorner*chord[:,None]+ncorner*ncorner
        corner=poly@self.m.A+39*square[:,None]*self.m.prior
        lowest=(corner[:,[i]]-corner).min(0)
        alpha=(h*h+8*h)@D+39*prior
        coef=D*(8+2*h[:,None]);L=p@coef;l=(coef.T@self.U[:,active])*rad[active]
        l1=np.abs(l).sum(1)
        diag=np.diagonal(Q,axis1=1,axis2=2)[:,active]*d+alpha[:,None]*d+L[:,None]*d/denom+l*(2*mid[active]*rad[active]/denom)
        gap=np.maximum(0,diag+l1[:,None]*d/denom).sum(1)
        radius_err=(rmax-rmin)**2/(4*denom)
        lb=lowest-gap+np.minimum(0,L-l1)*radius_err
        # An alternative candidate winning at a corner rules out universal dominance on this box.
        actual=kernel(h[None,:]+ncorner/np.sqrt(square[:,None]))@self.m.A+self.m.prior
        possible=np.all(actual[:,[i]]>=actual-1e-10)
        return lb/(39*np.where(lb>=0,rmax*rmax,rmin*rmin)),possible
    def affine(self,i,h,v,norm2,lo,hi,terms):
        D,_,prior=self.contr[i];p,s0,sl,su=terms[-4:]
        coef=D*(8+2*s0[:,None]);sapprox=linear_support(v@coef,coef.T@self.U,norm2,lo,hi)
        delta= np.maximum((sl-s0)**2,(su-s0)**2) @ np.minimum(D,0)
        return kernel(s0)@D+prior+(sapprox-(s0-h)@coef+delta)/39
    def evaluate(self,h,v,norm2,lo,hi,mode='secant',last=False):
        z=self.terms(h,v,norm2,lo,hi)
        if z is None:return -1,-np.inf
        i=int((kernel(z[-3])@self.m.A+self.m.prior).argmax());D,_,prior=self.contr[i]
        if mode=='separate':bounds=self.separate(i,z)
        elif mode=='tangent':bounds=self.tangent(i,h,z)
        elif mode=='affine':bounds=self.affine(i,h,v,norm2,lo,hi,z)
        else:
            bounds=np.maximum(self.tangent(i,h,z),self.secant(i,h,z))
        bounds[i]=np.inf
        if mode=='combined' and bounds.min()<=TOL:
            bounds=np.maximum(bounds,self.affine(i,h,v,norm2,lo,hi,z));bounds[i]=np.inf
        if mode in ('vertices','split','combined') and bounds.min()<=TOL:
            more,possible=self.vertices(i,h,norm2,z)
            bounds=np.maximum(bounds,more);bounds[i]=np.inf
            if mode in ('split','combined') and possible and bounds.min()<=TOL and np.max(hi-lo)>0:
                # Bisect the coordinate of largest effect on the closest unresolved class.
                D=self.contr[i][0];rival=int(bounds.argmin())
                importance=np.abs(self.U.T@(D[:,rival]*(8+2*z[-3])))*(hi-lo)
                k=int(importance.argmax()) if importance.max()>0 else int(np.argmax(hi-lo))
                mid=(lo[k]+hi[k])/2;u=hi.copy();u[k]=mid;lower=lo.copy();lower[k]=mid
                halves=[]
                for l,r in [(lo,u),(lower,hi)]:
                    sub=self.terms(h,v,norm2,l,r)
                    vv,_=self.vertices(i,h,norm2,sub)
                    halves.append(np.maximum.reduce([self.tangent(i,h,sub),self.secant(i,h,sub),vv]))
                bounds=np.maximum(bounds,np.minimum(*halves));bounds[i]=np.inf
        return i,float(bounds.min())
    def last(self,h,v,norm2,lo,hi):
        k=2                         # fine scale, whole image; exactly one MGGD region
        if not np.all(np.delete(hi-lo,k)==0):raise ValueError('only the final shape code may vary')
        z=np.broadcast_to(lo,(len(self.codes[k]),9)).copy();z[:,k]=self.codes[k]
        rr=np.sqrt(norm2+np.sum(z*z,axis=1));dot=v[None,:]+z@self.U.T
        s=h+np.divide(dot,rr[:,None],out=np.zeros_like(dot),where=rr[:,None]>0)
        allscores=kernel(s)@self.m.A+self.m.prior;winner=allscores[0].argmax()
        diff=allscores[:,[winner]]-allscores;diff[:,winner]=np.inf
        return int(winner),float(diff.min())
