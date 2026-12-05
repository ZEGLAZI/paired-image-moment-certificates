"""Verify every minimum of the four native galleries with FLINT/Arb real balls.

Floating point proposes rivals, tangents and shifts. Only comparisons of guaranteed
enclosures can accept a sufficient mask or a counterexample. Checks survive python -O.
"""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from flint import arb_mat
from balls import arb, exact, vec, col, row, matrix, diag_times, dot, norm, floor64, ceil64, require, GUARD, evidence_root

ROOT = evidence_root()
sys.path.insert(0,str(ROOT/'jws_measure'))
from model import Model
from dataset import CKEYS
BASE = ROOT/'jws_measure/results'
SCENES = ('Igneous','Drexel','Meta','COIL')
BITS = ((np.arange(512)[:,None] >> np.arange(9)) & 1).astype(bool)
COST = BITS @ np.repeat([16,4,1],3)
CELLS = np.tile([16,4,1],3)


def load_np(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def midpoint_array(m):
    return np.array([float(x.mid()) for x in m.entries()]).reshape(m.nrows(),m.ncols())


def min_lower(bounds):
    return min(floor64(x) for x in bounds)


def prove_spd(matrix_p):
    """Interval LDL transpose without pivoting. All exact leading pivots must be positive."""
    n = matrix_p.nrows()
    l = [[arb(0) for _ in range(n)] for _ in range(n)]
    diag = []
    for k in range(n):
        pivot = matrix_p[k,k]-sum(l[k][i]*l[k][i]*diag[i] for i in range(k))
        if not pivot > 0:
            return False
        diag.append(pivot)
        for j in range(k+1,n):
            l[j][k]=(matrix_p[j,k]-sum(l[j][i]*l[k][i]*diag[i] for i in range(k)))/pivot
    return True


def verified_shift(Q):
    mid = midpoint_array(Q)
    guess = float(np.linalg.eigvalsh((mid+mid.T)/2)[0])
    identity = arb_mat(Q.nrows(),Q.ncols())
    for i in range(Q.nrows()):
        identity[i,i] = 1
    for gap in (1e-10,1e-8,1e-6):
        shift = exact(guess-gap)
        P=Q-identity*shift
        if prove_spd(P):
            return shift,P
    # Symmetric Gershgorin discs furnish an independent one-sided fallback.
    bounds=[Q[i,i]-sum(abs(Q[i,j]) for j in range(Q.ncols()) if i!=j) for i in range(Q.nrows())]
    shift=exact(min_lower(bounds))
    require(all(x>shift for x in bounds),"inconclusive Gershgorin shift")
    return shift,Q-identity*shift


class Domain:
    def __init__(self,H,lo,hi):
        self.H=H
        self.lo=lo
        self.hi=hi
        self.hmid=float(H.mid())
        self.l=np.array([float(q) for q in lo])
        self.u=np.array([float(q) for q in hi])
        vectors=np.array([[self.hmid,*c] for c in itertools.product(*zip(self.l,self.u))])
        self.float_rays=vectors/np.linalg.norm(vectors,axis=1)[:,None]
        self.rays=None

    def vertex_rays(self):
        if self.rays is None:
            rows=[]
            for z in itertools.product(*zip(self.lo,self.hi)):
                ray=[self.H,*z]
                scale=norm(ray)
                rows.append([t/scale for t in ray])
            self.rays=arb_mat(rows)
        return self.rays

    def proposal(self,c):
        if c[0]*self.hmid+np.minimum(c[1:]*self.l,c[1:]*self.u).sum()>=0:
            values=self.float_rays@c
            k=int(np.argmin(values))
            return values[k],self.float_rays[k],None
        y=-c
        left,right=0.,np.linalg.norm(y)/self.hmid+1e-12
        for _ in range(32):
            t=(left+right)/2
            xi=np.clip(y[1:],self.l*t,self.u*t)
            e=y[1:]-xi
            derivative=self.hmid*(t*self.hmid-y[0])-np.maximum(e*self.l,e*self.u).sum()
            if derivative<0:
                left=t
            else:
                right=t
        t=(left+right)/2
        xi=np.clip(y[1:],self.l*t,self.u*t)
        e=y[1:]-xi
        pole=np.r_[-np.maximum(e*self.l,e*self.u).sum()/self.hmid,e]
        ray=np.r_[self.hmid*t,xi]
        ray/=np.linalg.norm(ray)
        return -np.linalg.norm(y-pole),ray,e

    def support(self,c,trial_e):
        minimum=c[0]*self.H+sum((cj*l).min(cj*u) for cj,l,u in zip(c[1:],self.lo,self.hi))
        if minimum>=0:
            values=(self.vertex_rays()*col(c)).entries()
            return min(x.lower() for x in values),"vertices"
        # This polar formula is valid even when the sign test is inconclusive.
        e=vec(trial_e if trial_e is not None else np.zeros(len(self.lo)))
        p0=-sum((ej*l).max(ej*u) for ej,l,u in zip(e,self.lo,self.hi))/self.H
        return -norm([-c[0]-p0,*[-cj-ej for cj,ej in zip(c[1:],e)]]),"polar"


class InconclusiveBound(ArithmeticError):
    """The proposed tangent did not establish the margin on this box."""


def cell_witness_grid(table, cells, mean, scale):
    """Enumerate concrete assignments with adjacent log-shape codes at one partition."""
    left = np.repeat(np.arange(len(table)-1), cells+1)
    count_high = np.tile(np.arange(cells+1), len(table)-1)
    use_high = np.arange(cells)[None,:] < count_high[:,None]
    assigned = np.where(use_high, table[left+1,None], table[left,None])
    pooled = assigned.mean(axis=1)
    standardized = np.clip((pooled-mean)/scale, -12, 12)
    values, first = np.unique(standardized, return_index=True)
    records = pd.DataFrame(dict(grid_index=np.arange(len(values)), cells=cells,
                                lower_code=left[first], cells_at_upper_code=count_high[first],
                                pooled_hex=[float(v).hex() for v in pooled[first]],
                                standardized_hex=[float(v).hex() for v in values]))
    return values,records


def decode_witnesses(query_z, masks, codes, grids):
    """Retain measured bits and decode every unread value from a concrete marginal assignment."""
    masks = np.asarray(masks)
    codes = np.asarray(codes)
    require(masks.ndim==1 and (not len(masks) or masks.dtype.kind in 'iu'),
            "noninteger mask")
    require(codes.shape==(len(masks),9) and codes.dtype.kind in 'iu', "invalid code array")
    require(((0<=masks)&(masks<512)).all(), "mask outside 0..511")
    if not len(masks):
        return np.empty((0,9),dtype=np.float64)
    measured = BITS[masks]
    require((codes[measured]==-1).all() and (codes[~measured]>=0).all(),
            "a measured coordinate requires -1 and an unread coordinate requires a grid index")
    observed = np.broadcast_to(np.asarray(query_z,dtype=np.float64), codes.shape)
    zs = observed.copy()
    for k,grid in enumerate(grids):
        unread = ~measured[:,k]
        indices = codes[unread,k]
        require((indices<len(grid)).all(), "grid index out of bounds")
        zs[unread,k] = grid[indices]
    require(np.array_equal(zs.view(np.uint64)[measured], observed.view(np.uint64)[measured]),
            "measured coordinates changed")
    return zs


def check_identity(left, right):
    """Diagnostic agreement at one common completion; box certification is a separate test."""
    error=left-right
    require(error.is_finite() and error.contains(0) and abs(error)<GUARD,
            "direct and reduced margin enclosures inconsistent")
    return ceil64(abs(error))


class Gallery:
    def __init__(self,scene):
        self.data=d=load_np(BASE/f'{scene}_numeric.npz')
        self.parameters(d)
        raw=load_np(BASE/f'{scene}_blocks.npz')
        n=len(d['ref'])
        fm=Model(raw,n)
        # The extractor stores the 160 log-shape codes in binary16 before binary64 pooling.
        table=np.loadtxt(BASE/'log_shape_grid.txt').astype(np.float16).astype(np.float64)
        require(len(table)==160 and np.all(np.diff(table)>0),"native log shape table")
        self.grids=[]
        self.grid_witnesses=[]
        for k,cells in enumerate(CELLS):
            mean,scale=[v[7] for v in fm.stats[CKEYS[k]]]
            grid,records=cell_witness_grid(table,int(cells),mean,scale)
            singleton=np.clip((table-mean)/scale,-12,12)
            require(np.array_equal(grid,d[f'grid{k}']) and np.array_equal(singleton,d[f'codes{k}']),
                    "concrete cell pooling does not reproduce the archived marginal grid")
            require(grid[0]==d['lo'][k] and grid[-1]==d['hi'][k],"marginal range mismatch")
            self.grids.append(grid)
            records.insert(0,'group',k)
            self.grid_witnesses.append(records)
        require(((d['beta']>=d['lo'])&(d['beta']<=d['hi'])).all(),"query outside frozen marginal range")
        hidden=np.arange(7,72,8)
        known=np.setdiff1d(np.arange(72),hidden)
        colour=np.concatenate([fm.normal(k,raw[k][n:]) for k in CKEYS],axis=1)
        require(np.array_equal(fm.refs[1][:,hidden]/2,d['U']),"gallery U mismatch")
        require(np.array_equal(colour[:,hidden],d['beta']),"observed native shape coordinates mismatch")
        self.colour_inputs(fm.refs[1][:,known]/2,colour[:,known])

    def colour_inputs(self,F,features):
        self.features=np.asarray(features,dtype=np.float64)
        self.M=matrix(np.column_stack((F,self.data['U'])))
        self.v=matrix(F)*matrix(self.features).transpose()
        self.n2=[dot(coordinates,coordinates) for coordinates in map(vec,self.features)]

    def parameters(self,d):
        self.U=matrix(d['U'])
        self.A=matrix(d['A'])
        self.at=self.A.transpose()
        self.absU=matrix(np.abs(d['U']))
        self.usq=[dot(r,r) for r in self.U.tolist()]
        self.pi=vec(d['prior'])
        self.contrasts={}

    def contrasts_for(self,w):
        if w not in self.contrasts:
            d=arb_mat(self.A.nrows(),self.A.ncols(),[self.A[i,w]-self.A[i,j] for i in range(self.A.nrows()) for j in range(self.A.ncols())])
            neg=arb_mat(d.nrows(),d.ncols(),[(-x).nonnegative_part() for x in d.entries()])
            self.contrasts[w]=d,neg
        return self.contrasts[w]


class Query:
    def __init__(self,g,i,target):
        self.g=g
        self.i=i
        self.w=target
        data=g.data
        self.h=vec(data['h'][i])
        # Include the exact contraction of the extracted colour entries and its recorded binary value.
        self.v=[g.v[j,i].union(exact(x)) for j,x in enumerate(data['v'][i])]
        self.n2=g.n2[i].union(exact(data['norm2'][i]))
        require(self.n2>0,"normalization includes zero")
        self.z=data['beta'][i]
        self.cap=[(v*v/self.n2+usq).sqrt() for v,usq in zip(self.v,g.usq)]
        self.D,self.neg=g.contrasts_for(target)
        self.dp=[g.pi[target]-q for q in g.pi]
        self.stats=Counter()
        self.f=vec(g.features[i])
        self.full_identity_upper=0.
        self.quadratic_identity_upper=0.

    def direct_margins(self,z):
        """Unreduced Eq. (3), directly from M and the full colour vector (f,z)."""
        x=self.f+vec(z)
        radius=norm(x)
        require(radius>0,"full score direction undefined")
        unit_x=col([t/radius for t in x])
        s=[h+c for h,c in zip(self.h,(self.g.M*unit_x).entries())]
        output=(self.g.at*col([t*(8+t)/39 for t in s])).entries()
        scores=[p+v for p,v in zip(self.g.pi,output)]
        return [scores[self.w]-v for v in scores]

    def observed_margins(self):
        direct=self.direct_margins(self.z)
        contracted=self.full(self.z)
        self.full_identity_upper=max(check_identity(x,y) for x,y in zip(direct,contracted))
        observed=[v for j,v in enumerate(direct) if j!=self.w]
        require(all(v>GUARD for v in observed),"reported floating winner fails the direct real-score check")
        return observed

    def full(self,z):
        zs=vec(z)
        r=(self.n2+dot(zs,zs)).sqrt()
        s=[h+(v+p)/r for h,v,p in zip(self.h,self.v,(self.g.U*col(zs)).entries())]
        values=(row([s0*(8+s0) for s0 in s])*self.D).entries()
        return [v/39+p for v,p in zip(values,self.dp)]

    def score_bounds(self,lo,hi):
        if np.array_equal(lo,hi):
            self.stats['point']+=1
            return [x for j,x in enumerate(self.full(lo)) if j!=self.w]
        low,high=vec(lo),vec(hi)
        mid=[(l+u)/2 for l,u in zip(low,high)]
        rad=[abs(l-m).max(abs(u-m)) for l,u,m in zip(low,high,mid)]
        r=(self.n2+dot(mid,mid)).sqrt()
        near=vec(np.clip(0.,lo,hi))
        lowr=(self.n2+dot(near,near)).sqrt()
        highr=(self.n2+sum((l*l).max(u*u) for l,u in zip(low,high))).sqrt()
        p=[v+t for v,t in zip(self.v,(self.g.U*col(mid)).entries())]
        sigma=(self.g.absU*col(rad)).entries()
        s0=[h+q/r for h,q in zip(self.h,p)]
        errors=[]
        for h,q,w,cap,s in zip(self.h,p,sigma,self.cap,s0):
            lower=h+((q-w)/lowr).min((q-w)/highr).max(-cap)
            upper=h+((q+w)/lowr).max((q+w)/highr).min(cap)
            variation=abs(upper-s).max(abs(lower-s))
            errors.append(variation*variation)
        weights=[8+2*t for t in s0]
        centers=(row([q*y for q,y in zip(p,weights)])*self.D).entries()
        coefs=diag_times(weights,self.g.U).transpose()*self.D
        absolute=arb_mat(coefs.nrows(),coefs.ncols(),[abs(q) for q in coefs.entries()])
        widths=(row(rad)*absolute).entries()
        remainder=(row(errors)*self.neg).entries()
        m0=(row([s*(8+s) for s in s0])*self.D).entries()
        affine=[pi+(m+((c-w)/lowr).min((c-w)/highr)-c/r-rem)/39
                for pi,m,c,w,rem in zip(self.dp,m0,centers,widths,remainder)]
        needed=[j for j,b in enumerate(affine) if j!=self.w and not b>GUARD]
        self.stats['affine']+=len(affine)-1-len(needed)
        if needed:
            known=np.flatnonzero(lo==hi)
            unknown=np.flatnonzero(lo!=hi)
            obs=vec(lo[known])
            H=(self.n2+dot(obs,obs)).sqrt()
            V=arb_mat([[ (v+sum(self.g.U[j,int(k)]*x for k,x in zip(known,obs)))/H,
                          *[self.g.U[j,int(k)] for k in unknown]] for j,v in enumerate(self.v)])
            domain=Domain(H,[low[k] for k in unknown],[high[k] for k in unknown])
            x0=np.r_[domain.hmid,[(lo[k]+hi[k])/2 for k in unknown]]
            x0/=np.linalg.norm(x0)
            anchor=[H,*[mid[k] for k in unknown]]
            anchor_norm=norm(anchor)
            unit_anchor=[c/anchor_norm for c in anchor]
            direct=self.direct_margins(mid)
            for j in needed:
                affine[j]=self.quadratic(j,V,domain,x0,unit_anchor,direct[j])
        return [b for j,b in enumerate(affine) if j!=self.w]

    def quadratic(self,j,V,domain,x0,unit_anchor,direct_margin):
        d=[self.D[t,j] for t in range(len(self.h))]
        Q=V.transpose()*diag_times(d,V)
        shift,P=verified_shift(Q)
        b=(V.transpose()*col([v*(8+2*h) for v,h in zip(d,self.h)])).entries()
        a=39*self.dp[j]+sum(v*h*(8+h) for v,h in zip(d,self.h))
        value=(a+dot(b,unit_anchor)+dot(unit_anchor,(Q*col(unit_anchor)).entries()))/39
        error=check_identity(value,direct_margin)
        self.quadratic_identity_upper=max(self.quadratic_identity_upper,error)
        self.stats['quadratic_identity_checks']+=1
        pc=midpoint_array(P)
        bc=np.array([float(x.mid()) for x in b])
        offset=float((a+shift).mid())
        x=x0.copy()
        for _ in range(96):
            cx=pc@x
            direction=bc+2*cx
            estimate,y,e=domain.proposal(direction)
            if (offset-x@cx+estimate)/39>0:
                trial=vec(x)
                px=(P*col(trial)).entries()
                c=[bb+2*pp for bb,pp in zip(b,px)]
                support,kind=domain.support(c,e)
                bound=(a+shift-dot(trial,px)+support)/39
                if bound>GUARD:
                    self.stats['quadratic_'+kind]+=1
                    return bound
            step=y-x
            gap=-direction@step
            if gap<1e-15:
                break
            curv=2*step@pc@step
            x+=step*(1 if curv<1e-16 else np.clip(gap/curv,0,1))
        raise InconclusiveBound(f"inconclusive quadratic certificate: query {self.i}, rival {j}")

    def cheaper(self,masks,codes,cost):
        data=self.g.data
        zs=decode_witnesses(self.z,masks,codes,self.g.grids)
        needed=set(np.flatnonzero(COST<cost).tolist())
        require(len(set(masks))==len(masks) and needed.issubset(set(masks)),"incomplete mask coverage")
        if not len(masks):
            return 0,None
        require(((zs>=data['lo'])&(zs<=data['hi'])).all(),"inadmissible counterexample")
        # A double-precision evaluation only nominates an adverse class per row.
        r=np.sqrt(data['norm2'][self.i]+(zs*zs).sum(axis=1))
        s=data['h'][self.i]+(data['v'][self.i]+zs@data['U'].T)/r[:,None]
        scores=((s+8)*s/39)@data['A']+data['prior']
        scores[:,self.w]=-np.inf
        rivals=np.argmax(scores,axis=1)
        worst=float('inf')
        for rival in np.unique(rivals):
            j=int(rival)
            z=zs[rivals==j]
            zm=matrix(z)
            proj=zm*self.g.U.transpose()
            d=col([self.D[k,j] for k in range(len(self.h))])
            ww=[]
            for i,zrow in enumerate(zm.tolist()):
                rn=(self.n2+dot(zrow,zrow)).sqrt()
                ss=[h+(v+proj[i,t])/rn for t,(h,v) in enumerate(zip(self.h,self.v))]
                ww.append([q*(8+q) for q in ss])
            vals=(arb_mat(ww)*d).entries()
            adverse=[-(self.dp[j]+q/39) for q in vals]
            require(all(q>GUARD for q in adverse),f"unresolved cheaper mask for query {self.i}")
            worst=min(worst,min_lower(adverse))
        return len(masks),worst


def accepted_box(q,mask,nodes,data):
    low=np.where(BITS[mask],q.z,data['lo'])
    high=np.where(BITS[mask],q.z,data['hi'])
    stack=[(low,high,'')]
    visited=set()
    lower=float('inf')
    while stack:
        l,u,address=stack.pop()
        if address not in nodes:
            bounds=q.score_bounds(l,u)
            require(all(v>GUARD for v in bounds),f"unresolved positive box for query {q.i}")
            lower=min(lower,min_lower(bounds))
            continue
        visited.add(address)
        k,v,w=nodes[address]
        require(l[k]<=v<=u[k],"invalid subdivision")
        if w is None:
            codes=np.unique(data[f'codes{k}'])
            hits=codes[(codes>=l[k])&(codes<=u[k])]
            require(CELLS[k]==1 and len(hits)==1 and hits[0]==v,"invalid singleton code")
            l=l.copy();u=u.copy();l[k]=u[k]=v
            stack.append((l,u,address+'0'))
        else:
            require(v<=w<=u[k],"invalid subdivision right edge")
            if w>v:
                codes=data[f'codes{k}']
                require(CELLS[k]==1 and not np.any((codes>v)&(codes<w)),"gap in subdivision")
            u0=u.copy();u0[k]=v
            l1=l.copy();l1[k]=w
            stack.extend([(l,u0,address+'0'),(l1,u,address+'1')])
    require(set(nodes)==visited,"unreachable tree node")
    return lower


def run(scene,out):
    g=Gallery(scene)
    data=g.data
    witnesses=load_np(BASE/f'{scene}_lower_witnesses.npz')
    for key in ('query','mask','code'):
        require(witnesses[key].dtype.kind in 'iu',"noninteger archived indices")
    require(witnesses['mask'].ndim==1 and witnesses['query'].shape==witnesses['mask'].shape and
            witnesses['code'].shape==(len(witnesses['mask']),9),"malformed witness table")
    require(((witnesses['query']>=0)&(witnesses['query']<len(data['query']))).all(),"unknown witness query")
    tab=pd.read_csv(BASE/f'{scene}_verified.csv')
    fp=BASE/f'{scene}_refinement.json'
    extra=json.loads(fp.read_text()) if fp.exists() else {}
    names=list(data['ref'])
    rows=[]
    for i,r in enumerate(tab.itertuples()):
        require(isinstance(r.mask,(int,np.integer)) and 0<=r.mask<512 and
                data['query'][i]==r.query and r.lower==r.upper==COST[r.mask],"query/mask mismatch")
        q=Query(g,i,names.index(r.winner))
        observed=q.observed_margins()
        ref=extra.get(str(i),{})
        pos=ref.get(str(r.mask),{})
        nodes=pos.get('evidence',{}) if pos.get('status')=='sufficient' else {}
        positive=accepted_box(q,r.mask,nodes,data)
        select=witnesses['query']==i
        masks=witnesses['mask'][select].tolist()
        codes=witnesses['code'][select]
        for mask,entry in ref.items():
            if entry['status']=='witness':
                masks.append(int(mask))
                idx=np.asarray(entry['evidence'])
                require(idx.shape==(9,) and idx.dtype.kind in 'iu',"invalid refinement witness")
                codes=np.vstack([codes,idx])
        num,adverse=q.cheaper(masks,codes,r.lower)
        rows.append(dict(scene=scene,query=r.query,winner=r.winner,mask=r.mask,minimum=r.lower,
                         positive_lower=positive,observed_lower=min_lower(observed),witnesses=num,
                         cheaper_masks=int((COST<r.lower).sum()),adverse_lower=adverse,
                         full_identity_upper=q.full_identity_upper,
                         quadratic_identity_upper=q.quadratic_identity_upper,**q.stats))
        if i%100==99:
            print(scene,i+1,"queries enclosed",flush=True)
    require(len(rows)==len(data['query']),"incomplete gallery")
    table=pd.DataFrame(rows)
    table.to_csv(out/f'minimum_{scene}.csv',index=False)
    pd.concat(g.grid_witnesses,ignore_index=True).to_csv(out/f'native_grid_{scene}.csv',index=False)
    print(scene,len(rows),"minima:",int(table.witnesses.sum()),"adverse completions",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes',nargs='*')
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for scene in args.scenes or SCENES:
        require(scene in SCENES,"unknown gallery")
        run(scene,args.out)
