"""Independent NumPy verification of a proposed winner on a closed feature box."""
from functools import lru_cache
import numpy as np

TOL=1e-8
WEIGHT=np.repeat([16,4,1],3)
CELLS=np.tile([16,4,1],3)
BITS=(np.arange(512)[:,None] & (1<<np.arange(9)))!=0
COST=BITS@WEIGHT

@lru_cache(maxsize=12)
def vertices(dim):
    return ((np.arange(1<<dim)[:,None]>>np.arange(dim)) & 1).astype(float)

class Problem:
    def __init__(self, dataset, index):
        self.h=dataset['h'][index]; self.v=dataset['v'][index]; self.n2=dataset['norm2'][index]
        self.U=dataset['U']; self.A=dataset['A']; self.prior=dataset['prior']
        self.z=dataset['beta'][index]; self.lo=dataset['lo']; self.hi=dataset['hi']
        self.target=int(self.scores(self.z)[0].argmax())
    def scores(self,z):
        z=np.atleast_2d(z)
        n=np.sqrt(self.n2+(z*z).sum(1))[:,None]
        p=self.v+z@self.U.T
        s=self.h+np.divide(p,n,out=np.zeros_like(p),where=n>0)
        return ((s+8)*s/39)@self.A+self.prior
    def box(self,mask):
        return np.where(BITS[mask],self.z,self.lo),np.where(BITS[mask],self.z,self.hi)
    def margins(self,z):
        score=self.scores(z); out=score[:,[self.target]]-score
        out[:,self.target]=np.inf
        return out
    def proves(self,lo,hi):
        """Strict certificate. No query labels or unobserved values enter the calculation."""
        obs=lo==hi
        H=np.sqrt(self.n2+lo[obs]@lo[obs]); lo0=lo[~obs]; hi0=hi[~obs]
        if np.all(obs):return self.margins(lo).min()>TOL
        if H<1e-10:return False
        V=np.column_stack(((self.v+self.U[:,obs]@lo[obs])/H,self.U[:,~obs]))
        mid=(lo+hi)/2; rad=(hi-lo)/2
        r=np.sqrt(self.n2+mid@mid); lowr=np.sqrt(self.n2+np.square(np.clip(0,lo,hi)).sum()); highr=np.sqrt(self.n2+np.maximum(hi*hi,lo*lo).sum())
        p=self.v+self.U@mid; sigma=abs(self.U)@rad
        s0=self.h+p/r; low=self.h+np.maximum(-.5,np.minimum((p-sigma)/lowr,(p-sigma)/highr)); high=self.h+np.minimum(.5,np.maximum((p+sigma)/lowr,(p+sigma)/highr))
        D=self.A[:,[self.target]]-self.A; linear=(8+2*s0[:,None])*D
        center=p@linear; width=abs(linear.T@self.U)@rad
        lower=self.margins(mid)[0]+(np.minimum((center-width)/lowr,(center-width)/highr)-center/r+np.maximum((high-s0)**2,(low-s0)**2)@np.minimum(0,D))/39
        candidates=np.flatnonzero(lower<TOL+1e-11)
        if not len(candidates):return True
        corners=lo0+vertices(len(lo0))*(hi0-lo0)
        rays=np.column_stack((np.full(len(corners),H),corners)); rays/=np.linalg.norm(rays,axis=1)[:,None]
        x0=np.r_[H,mid[~obs]]/r
        def support(b):
            if b[0]*H+np.minimum(b[1:]*lo0,b[1:]*hi0).sum()>=0:
                values=rays@b;k=values.argmin();return values[k]-1e-11,rays[k]
            # Bound via a feasible polar vector. Refining the projection changes tightness only.
            y=-b; L=0.; R=np.linalg.norm(y)/H+1e-12
            for _ in range(32):
                t=(L+R)/2; xi=np.clip(y[1:],lo0*t,hi0*t); residual=y[1:]-xi
                der=H*(t*H-y[0])-np.maximum(residual*lo0,residual*hi0).sum()
                if der<0:L=t
                else:R=t
            t=(L+R)/2; xi=np.clip(y[1:],lo0*t,hi0*t); residual=y[1:]-xi
            polar=np.r_[-np.maximum(residual*lo0,residual*hi0).sum()/H,residual]
            feasible=np.r_[H*t,xi]; feasible/=np.linalg.norm(feasible)
            return -np.linalg.norm(y-polar)-1e-11,feasible
        for rival in candidates:
            d=D[:,rival]; Q=V.T@(d[:,None]*V); Q=(Q+Q.T)/2
            b=V.T@(d*(8+2*self.h)); a=(self.h*(8+self.h))@d+39*(self.prior[self.target]-self.prior[rival]); shift=np.linalg.eigvalsh(Q)[0]-1e-10
            P=Q-np.eye(len(b))*shift; x=x0.copy()
            for _ in range(64):
                px=P@x; direction=b+2*px; low, y=support(direction)
                if (a+shift-x@px+low)/39>TOL:break
                delta=y-x; gap=-direction@delta
                if gap<1e-13:return False
                curv=2*delta@P@delta; x+=delta*(1 if curv<1e-16 else np.clip(gap/curv,0,1))
            else:return False
        return True

def contents(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
