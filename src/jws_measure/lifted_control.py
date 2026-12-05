"""Independent classical McCormick relaxation on the same rays, at the first decision only."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from proof import contents,TOL
R=Path(__file__).resolve().parent/'results'

def polytope(H,lo,hi):
    n=len(lo)+1; small=np.clip(0,lo,hi)**2; large=np.maximum(lo**2,hi**2); rmin=H**2+small.sum(); rmax=H**2+large.sum()
    # Exact coordinatewise range obtained by optimizing the other squared coordinates.
    l=np.r_[H/np.sqrt(rmax),lo/np.sqrt(lo**2+np.where(lo<0,rmin-small,rmax-large))]
    u=np.r_[H/np.sqrt(rmin),hi/np.sqrt(hi**2+np.where(hi>0,rmin-small,rmax-large))]
    ij=list(zip(*np.triu_indices(n)));index={pair:n+k for k,pair in enumerate(ij)};dim=n+len(ij);A=[];rhs=[];bounds=list(zip(l,u));eq=np.zeros(dim)
    def row(terms,b):
        c=np.zeros(dim)
        for k,w in terms:c[k]+=w
        A.append(c);rhs.append(b)
    for i,j in ij:
        y=index[i,j];prods=[l[i]*l[j],l[i]*u[j],u[i]*l[j],u[i]*u[j]]
        bounds.append((0. if i==j and l[i]*u[j]<=0 else min(prods),max(prods)))
        for p,q in ((l[i],l[j]),(u[i],u[j])):row([(j,p),(i,q),(y,-1)],p*q)
        for p,q in ((l[i],u[j]),(u[i],l[j])):row([(j,-p),(i,-q),(y,1)],-p*q)
        if i==j:eq[y]=1
    a=np.r_[1,lo/H];b=np.r_[1,hi/H]
    for i in range(1,n):
        row([(0,a[i]),(i,-1)],0);row([(i,1),(0,-b[i])],0)
        row([(index[0,0],a[i]),(index[0,i],-1)],0);row([(index[0,i],1),(index[0,0],-b[i])],0)
        for j in range(i,n):
            # Pairwise products of nonnegative linear ray constraints, including square terms.
            for p,sp in ((a[i],1),(b[i],-1)):
                for q,sq in ((a[j],1),(b[j],-1)):
                    sign=sp*sq; row([(index[i,j],-sign),(index[0,j],sign*p),(index[0,i],sign*q),(index[0,0],-sign*p*q)],0)
    M=csr_matrix(A); rhs=np.asarray(rhs); bds=np.array(bounds)
    return M,rhs,eq,bds,ij

def run(scene):
    d=contents(R/f'{scene}_numeric.npz'); first=pd.read_csv(R/f'{scene}_first.csv'); records=[]
    for idx,r in enumerate(first.itertuples()):
        h=d['h'][idx];v=d['v'][idx];H=np.sqrt(d['norm2'][idx]);lo=d['lo'];hi=d['hi'];m=(hi+lo)/2;rad=(hi-lo)/2;r0=np.sqrt(H**2+m@m);U=d['U'];A=d['A'];prior=d['prior'];p=v+U@m;s=h+p/r0
        scores=((s+8)*s/39)@A+prior;i=scores.argmax();D=A[:,[i]]-A;bp=(8+2*s[:,None])*D;cen=p@bp;bw=abs(bp.T@U)@rad
        nl=np.sqrt(H**2+(np.clip(0,lo,hi)**2).sum());nh=np.sqrt(H**2+np.maximum(hi*hi,lo*lo).sum());width=abs(U)@rad
        sl=h+np.maximum(-.5,np.minimum((p-width)/nl,(p-width)/nh));su=h+np.minimum(.5,np.maximum((p+width)/nl,(p+width)/nh));rem=np.maximum((sl-s)**2,(su-s)**2)@np.minimum(0,D)
        tang=scores[i]-scores+(np.minimum((cen-bw)/nl,(cen-bw)/nh)-cen/r0+rem)/39;tang[i]=np.inf; ordered=np.argsort(tang); candidates=ordered[tang[ordered]<=TOL]; solves=0;ok=True
        if len(candidates):
            M,rhs,eq,bd,ij=polytope(H,lo,hi);V=np.column_stack((v/H,U));E=csr_matrix(eq[None,:]);left,right=bd.T
            for j in candidates:
                ds=D[:,j];Q=V.T@(ds[:,None]*V);Q=(Q+Q.T)/2;b=V.T@((8+2*h)*ds);a=(h*(8+h))@ds+39*(prior[i]-prior[j]);c=np.r_[b,[Q[s,t]*(1 if s==t else 2) for s,t in ij]]
                fit=linprog(c,A_ub=M,b_ub=rhs,A_eq=E,b_eq=[1.],bounds=bd,method='highs');solves+=1
                if not fit.success:ok=False;break
                lam=np.maximum(0,-fit.ineqlin.marginals);eta=-fit.eqlin.marginals[0]; residual=c+M.T@lam+eq*eta
                lower=a-lam@rhs-eta+np.minimum(residual*left,residual*right).sum()-1e-10
                if lower<=39*TOL:ok=False;break
        assert not ok or (r.status==1 and d['ref'][i]==r.full),(scene,r.query)
        records.append(dict(query=r.query,object=r.object,lp_certified=int(ok),quadratic=int(r.status==1),lp_calls=solves))
    out=pd.DataFrame(records);out.to_csv(R/f'{scene}_lifted.csv',index=False); print(scene,len(out),'LP',out.lp_certified.sum(),'quadratic',out.quadratic.sum(),'LP calls',out.lp_calls.sum(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
