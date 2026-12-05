"""Frozen gallery, exact full ridge scores, and normalized-block completion geometry."""
import numpy as np
from dataset import LKEYS,CKEYS,LEVELS
KERNEL_SCALE=39.
TOL=1e-8

def kernel(s):return (s*s+8*s)/KERNEL_SCALE

def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)

def weights():
    xy=np.array([(u,v) for v in (-.75,-.25,.25,.75) for u in (-.75,-.25,.25,.75)])
    a=np.arange(32)*2*np.pi/32
    p=np.asarray([(r*np.cos(b),r*np.sin(b)) for r in (.35,.70) for b in a])
    return np.maximum(0,1-np.abs(p[:,None]-xy[None])/.5).prod(axis=2)

class Model:
    def __init__(self,blocks,n):
        self.n=n;self.weights=weights();self.stats={}
        for group in (LKEYS,CKEYS[:3],CKEYS[3:6],CKEYS[6:]):
            a=np.stack([blocks[k][:n] for k in group],axis=1)
            for k in group:self.stats[k]=a.mean((0,1)),a.std((0,1)).clip(1e-4)
        for k in ('E7','E8','P'):
            a=blocks[k][:n];self.stats[k]=a.mean((0,1)),a.std((0,1)).clip(1e-4)
        self.refs=[unit(np.concatenate([self.normal(k,blocks[k][:n]) for k in keys],axis=1)) for keys in (LKEYS,CKEYS)]
        e,p=self.rings(*(blocks[k][:n] for k in ('E7','E8','P')))
        self.pbank=np.ascontiguousarray(np.stack([np.roll(p,i,axis=2) for i in range(32)],axis=1).reshape(n,32,-1))
        self.ebank=np.ascontiguousarray(np.stack([np.roll(e,i,axis=2) for i in range(32)],axis=1).reshape(n,32,-1))
        a=np.stack([self.angles(q) for q in p])
        for i in range(n):
            a[i,i]=0;a[:i,i]=-a[i,:i]%32
        g=(self.refs[0]@self.refs[0].T+self.refs[1]@self.refs[1].T)/2
        e0=np.stack([self.angular(x,i) for x,i in zip(e,a)])
        gram=kernel(g+e0);gram=(gram+gram.T)/2
        penalty=np.trace(gram)*13/(11*n)
        self.prior=np.full(n,1/n)
        self.A=np.linalg.solve(gram+penalty*np.eye(n),np.eye(n)-self.prior)
    def normal(self,k,x):
        m,s=self.stats[k];return np.clip((x-m)/s,-12,12)
    def rings(self,e7,e8,pilot):
        out=[]
        for k,z in zip(('E7','E8','P'),(e7,e8,pilot)):
            v=(self.weights@self.normal(k,z)).reshape(len(z),2,32,-1)
            v-=v.mean(2,keepdims=True);v=v.reshape(len(z),-1)
            if np.any(np.linalg.norm(v,axis=1)<1e-8):raise ValueError('degenerate original energy or angular pilot')
            out.append(unit(v).reshape(len(z),2,32,-1))
        return np.concatenate(out[:2],axis=3)/np.sqrt(2),out[2]
    def angles(self,p):
        return (self.pbank.reshape(self.n*32,-1)@p.ravel()).reshape(self.n,32).argmax(1)
    def angular(self,e,angles):
        return np.exp(8*(self.ebank[np.arange(self.n),angles]@e.ravel()-1))
    def pooled(self,stage,z):
        return self.normal(stage,z).ravel()
    def classify(self,ang,b):
        vs=[unit(np.concatenate([b[k] for k in keys])) for keys in (LKEYS,CKEYS)]
        score=kernel(ang+(self.refs[0]@vs[0]+self.refs[1]@vs[1])/2)@self.A+self.prior
        return int(score.argmax()),score

def masks(keys,missing):
    return np.concatenate([np.full(13 if k[0]=='L' else 8,k in missing) for k in keys])

def minpoly(a,b,c,lo,hi):
    left=a+b*lo+c*lo**2;right=a+b*hi+c*hi**2
    vert=np.clip(-b/(2*np.where(c!=0,c,1)),lo,hi)
    return np.where(c>0,np.minimum(np.minimum(left,right),a+b*vert+c*vert**2),np.minimum(left,right))

class Cap:
    def __init__(self,model,missing):
        self.m=model;self.missing=tuple(missing);colour=missing[0][0]=='C';self.other=int(not colour)
        self.keys=CKEYS if colour else LKEYS;self.otherkeys=LKEYS if colour else CKEYS
        self.hidden=masks(self.keys,missing);self.visible=tuple(k for k in self.keys if k not in missing)
        ref=model.refs[int(colour)]/2
        self.U=np.ascontiguousarray(ref[:,self.hidden]);self.V=np.ascontiguousarray(ref[:,~self.hidden])
        self.unorm=np.linalg.norm(self.U,axis=1);self.extra=12*np.sqrt(self.U.shape[1])
        self.pre={}
        for i in range(model.n):
            D=model.A[:,[i]]-model.A
            Q=np.einsum('rk,rj,rl->jkl',self.U,D,self.U,optimize=True)
            # One outward numerical guard also covers eigenvalue rounding.
            eig=np.linalg.eigvalsh(Q)[:,0]-1e-11
            self.pre[i]=(D,eig)
    def inputs(self,angular,b):
        other=unit(np.concatenate([b[k] for k in self.otherkeys]))
        z=np.concatenate([b[k] for k in self.visible]) if self.visible else np.array([],dtype=float)
        length=np.linalg.norm(z);va=self.V@unit(z) if length else np.zeros(self.m.n)
        h=angular+.5*self.m.refs[self.other]@other
        floor=length/np.hypot(length,self.extra)
        if length==0:floor=0.
        return h,va,floor
    def candidate(self,h,a):
        return int((kernel(h+a)@self.m.A+self.m.prior).argmax())
    def separate(self,i,h,a,floor):
        # Exact extremum of a*t +/- norm(u)*sqrt(1-t*t), t in [floor,1].
        rs=np.hypot(a,self.unorm)
        best=np.maximum(floor,np.divide(a,rs,out=np.zeros_like(a),where=rs>0))
        worst=np.maximum(floor,np.divide(-a,rs,out=np.zeros_like(a),where=rs>0))
        upper=h+a*best+self.unorm*np.sqrt(np.maximum(0,1-best*best))
        lower=h+a*worst-self.unorm*np.sqrt(np.maximum(0,1-worst*worst))
        d=self.pre[i][0]
        return kernel(lower)@np.maximum(d,0)+kernel(upper)@np.minimum(d,0)+self.m.prior[i]-self.m.prior
    def common(self,i,h,a,floor,parts=8):
        D,eig=self.pre[i]
        # All quantities are multiplied by 39. The same unknown angular coordinate applies to every reference.
        c0=(h*h+8*h)@D+39*(self.m.prior[i]-self.m.prior)
        c1=((8+2*h)*a)@D;c2=(a*a)@D
        b0=(D*(8+2*h)[:,None]).T@self.U;b1=2*(D*a[:,None]).T@self.U
        grid=np.linspace(floor,1,parts+1)
        lo=grid[None,:-1];hi=grid[None,1:]
        n02=np.einsum('ij,ij->i',b0,b0)[:,None]
        cross=np.einsum('ij,ij->i',b0,b1)[:,None]
        n12=np.einsum('ij,ij->i',b1,b1)[:,None]
        length2=n02+2*cross*grid+n12*grid**2
        least=minpoly(c0[:,None],c1[:,None],c2[:,None],lo,hi)
        least-=np.sqrt(np.maximum(0,np.maximum(length2[:,:-1],length2[:,1:]))*(1-lo*lo))
        least+=eig[:,None]*np.where(eig[:,None]<0,1-lo*lo,1-hi*hi)
        return least.min(1)/39
    def decide(self,h,a,floor,mode):
        i=self.candidate(h,a)
        mar=self.separate(i,h,a,floor) if mode=='separate' else self.common(i,h,a,floor,1 if mode=='one' else 8)
        mar[i]=np.inf
        return i,float(mar.min())
