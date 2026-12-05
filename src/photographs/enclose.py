"""Outward-rounded replay of camera obstruction and segment certificates (python-flint)."""
from pathlib import Path
import argparse,sys,itertools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from flint import arb,arb_mat,ctx
from camera import JWS,Proto,changed

ctx.prec=128
ZERO=arb(0);ONE=arb(1);EX=ONE/1000;EH=ONE/100000;GUARD=ONE/100000000

def exact(a):return arb(float(a))
def vec(a):return [exact(v) for v in a]
def matrix(a):return arb_mat(*a.shape,np.asarray(a,dtype=float).ravel().tolist())
def col(a):return arb_mat(len(a),1,list(a))
def dot(a,b):return sum((x*y for x,y in zip(a,b,strict=True)),ZERO)
def norm(a):return dot(a,a).sqrt()
def down(a):return float(np.nextafter(float(a.lower()),-np.inf))
def up(a):return float(np.nextafter(float(a.upper()),np.inf))
def mid(a,b):return [(x+y)/2 for x,y in zip(a,b)]
def shifted(x,k,v):out=x.copy();out[k]=v;return out
def space(a,b,t):return [u+t*(v-u) for u,v in zip(a,b)]
def diff(a,b):return [u-v for u,v in zip(a,b)]
def off(x,k):return x[:k]+x[k+1:]
def check(c,msg):
    if not c:raise ArithmeticError(msg)


class Real:
    def __init__(self,model):
        self.model=model;self.labels=model.labels
        if isinstance(model,JWS):
            self.M=matrix(model.M);self.MT=self.M.transpose();self.rows=[norm(row) for row in self.M.tolist()]
            self.A=matrix(model.A);self.pi=vec(model.prior)
            self.delta={(w,j):[self.A[i,w]-self.A[i,j] for i in range(len(self.pi))]
                        for w,j in itertools.permutations(range(len(self.pi)),2)}
        else:
            self.proto=[vec(v) for v in model.p];self.sq=[dot(p,p) for p in self.proto]
            self.delta={(w,j):[2*(a-b) for a,b in zip(self.proto[w],self.proto[j])]
                        for w,j in itertools.permutations(range(len(self.proto)),2)}
    def prep(self,h,x):
        if hasattr(self,'M'):
            return x,h,(self.M*col(x)).entries(),dot(x,x)
        return x,h,None,None
    def hybrid(self,source,k,v):
        x,h,m,sq=source
        if m is None:return self.prep(h,shifted(x,k,v))
        dv=v-x[k]
        return shifted(x,k,v),h,[n+self.M[i,k]*dv for i,n in enumerate(m)],sq+(v-x[k])*(v+x[k])
    def kernels(self,source):
        x,h,m,sq=source
        if m is None:return x
        rr=sq.sqrt();return [(8+s)*s/39 for s in (a+b/rr for a,b in zip(h,m))]
    def margin(self,w,j,kernels):
        delta=self.delta[w,j]
        if hasattr(self,'M'):return self.pi[w]-self.pi[j]+dot(delta,kernels)
        return self.sq[j]-self.sq[w]+dot(delta,kernels)
    def minimum(self,w,source):
        z=self.kernels(source)
        return min(self.margin(w,j,z).lower() for j in range(len(self.labels)) if j!=w)
    def affine(self,h,x,rx,w,k):
        return min((self.margin(w,j,x)-rx*norm(off(self.delta[w,j],k))).lower()
                   for j in range(len(self.labels)) if j!=w)
    def verify_direction(self,h,x,rh,rx,w):
        xx,hh,m,squared=self.prep(h,x)
        r=squared.sqrt()
        if not r>rx:return None
        s=[h_i+m_i/r for h_i,m_i in zip(h,m)];q=rx/r
        chord=q*(2/(1+(1-q*q).sqrt())).sqrt()
        corners=[rh+n*chord for n in self.rows];kernels=[u*(8+u)/39 for u in s]
        lows=[]
        for j in range(len(self.labels)):
            if j==w:continue
            d=self.delta[w,j];alpha=[v*(8+2*z) for v,z in zip(d,s)]
            loss=rh*sum(map(abs,alpha),ZERO)+chord*norm((self.MT*col(alpha)).entries())
            loss+=sum(((-v).nonnegative_part()*width*width for v,width in zip(d,corners)),ZERO)
            lows.append((self.margin(w,j,kernels)-loss/39).lower())
        return min(lows)


def certify_segment(model,ha,hb,xa,xb,k,ww,rh=EH,rx=EX,depth=16,trace=None):
    if not hasattr(model,'M'):
        val=min(model.affine(h,shifted(x,k,v[k]),rx,w,k) for h,x in ((ha,xa),(hb,xb)) for v,w in zip((xa,xb),ww))
        state='yes' if val>GUARD else 'no'
        return state,1,down(val)
    dh=max(abs(v).upper() for v in diff(ha,hb));dx=norm(off(diff(xa,xb),k))
    stack=[(0,0)];nleaf=0;worst=None
    while stack:
        i,l=stack.pop();rad=ONE/(2**(l+1));t=(2*i+1)*rad
        h=space(ha,hb,t);x=space(xa,xb,t)
        lows=[model.verify_direction(h,shifted(x,k,v[k]),rh+rad*dh,rx+rad*dx,w) for v,w in zip((xa,xb),ww)]
        if all(v is not None and v>GUARD for v in lows):
            if trace is not None:trace.append(dict(index=i,depth=l,margin_a=down(lows[0]),margin_b=down(lows[1])))
            m=min(lows);nleaf+=1
            worst=m if worst is None else min(worst,m)
        elif l<depth:stack.extend(((2*i+1,l+1),(2*i,l+1)))
        else:return 'open',nleaf,np.nan
    return 'yes',nleaf,down(worst)


def local_counter(model,ha,hb,xa,xb,k,ww):
    m=model.model
    for t in (0.,1.,.5,.25,.75):
        h=np.array([float(v) for v in space(ha,hb,exact(t))])
        x=np.array([float(v) for v in space(xa,xb,exact(t))])
        for side,(xx,w) in enumerate(zip((xa,xb),ww)):
            u=changed(x,k,float(xx[k]));r=np.linalg.norm(u);direction=u/r
            s=h+m.M@direction;d=m.A[:,[w]]-m.A;alpha=(8+2*s)[:,None]*d
            g=m.M.T@alpha;g-=direction[:,None]*(direction@g)[None,:];g[k,:]=0
            g*=-.99999/(np.linalg.norm(g,axis=0)[None,:]+1e-100)
            hbase=space(ha,hb,exact(t));xbase=shifted(space(xa,xb,exact(t)),k,xx[k])
            for j in range(len(model.labels)):
                if j==w:continue
                deltas=vec(g[:,j]);check(norm(deltas)<=ONE and deltas[k]==0,'inadmissible colour counterexample')
                hx=[b-EH*int(a) for b,a in zip(hbase,np.sign(alpha[:,j]))]
                xh=[b+EX*a for b,a in zip(xbase,deltas)]
                val=model.margin(w,j,model.kernels(model.prep(hx,xh)))
                if val<0:return True,up(val),t,side,j
    return False,np.nan,np.nan,-1,-1


def init(study):global ROOT;ROOT=Path(study);ctx.prec=128


def run_case(filename):
    meta=pd.read_csv(filename,keep_default_na=False,dtype={'geometry':str})
    spec=meta.specimen.iloc[0];panel=meta.panel.iloc[0];tag=Path(filename).stem
    with np.load(Path(filename).with_suffix('.npz')) as file:xx,hh=file['x'],file['h']
    results=ROOT/'audit'/(tag+'_decisions.csv.gz');rows=[]
    decisions=pd.read_csv(results,float_precision='round_trip') if results.is_file() else pd.DataFrame()
    with np.load(ROOT/'models/image_galleries.npz') as par:jws=JWS(par,panel)
    with np.load(ROOT/'models'/(panel+'_model.npz')) as par:proto=Proto(par)
    for name,base in (('JWS',jws),('Prototype',proto)):
        model=Real(base);frames=[model.prep(vec(h),vec(x)) for h,x in zip(hh,xx)]
        verified=[int(base.score(h,x).argmax()) for h,x in zip(hh,xx)]
        for w,f in zip(verified,frames):check(model.minimum(w,f)>0,'measured winner')
        if decisions.empty:continue
        for row in decisions[decisions.model==name].itertuples():
            fa,fb=frames[row.a],frames[row.b];xa,ha=fa[:2];xb,hb=fb[:2];k=63+row.target
            wa,wb=verified[row.a],verified[row.b];ww=(wa,wb);check(ww==(row.winner_a,row.winner_b),'labels')
            o=dict(model=name,panel=panel,specimen=spec,geometry=row.geometry,primary_axis=row.primary_axis,
                   a=row.a,b=row.b,target=row.target,rival_id=row.rival_id,corner_side=row.corner_side,
                   corner_rival=row.corner_rival,box='corner_no',box_worst=np.nan,segment='corner_no',
                   segment_bound=np.nan,leaves=0,refutation_t=np.nan,refutation_side=-1,refutation_rival=-1)
            if not row.cross:
                w=ww[row.corner_side]
                src,other=(fb,xa) if row.corner_side==0 else (fa,xb)
                z=model.kernels(model.hybrid(src,k,other[k]))
                margin=model.margin(w,row.corner_rival,z)
                check(margin<0,'corner refutation');o['box_worst']=up(margin);rows.append(o);continue
            for src,other,w in ((fb,xa,wa),(fa,xb,wb)):
                check(model.minimum(w,model.hybrid(src,k,other[k]))>GUARD,'crossed endpoints')
            hc=mid(ha,hb);xc=mid(xa,xb);rx=norm(off(diff(xa,xb),k))/2
            if name=='JWS':
                # Stronger than a midpoint cube. This mix is inside every coordinate box
                # containing both observed h vectors; xc excluding k is in their convex colour hull.
                sides=[]
                for si,(v,w) in enumerate(zip((xa,xb),ww)):
                    x=shifted(xc,k,v[k]);r=np.array([float(abs(a-b)/2) for a,b in zip(ha,hb)])
                    rival,_,sg=base.h_counter(np.array(list(map(float,hc))),np.array(list(map(float,x))),r,w)
                    mix=[m-int(q)*abs(a-b)/2 for m,q,a,b in zip(hc,sg,ha,hb)]
                    margin=model.margin(w,rival,model.kernels(model.prep(mix,x)))
                    sides.append((up(margin),si,rival))
                val,si,j=min(sides)
                check(val<0,'independent box counterexample')
                o.update(box='coordinate_box_no',box_worst=val,corner_side=si,corner_rival=j)
            else:
                v=min(model.affine(hc,shifted(xc,k,z[k]),rx,w,k) for z,w in zip((xa,xb),ww))
                # Build an upper enclosure of the minimum as well before asserting failure.
                exact_margins=[(model.margin(w,j,shifted(xc,k,z[k]))-rx*norm(off(model.delta[w,j],k)))
                               for z,w in zip((xa,xb),ww) for j in range(len(model.labels)) if j!=w]
                val=min(up(q) for q in exact_margins);check(val<0,'negative midpoint minimum');o.update(box='midpoint_no',box_worst=val)
            if row.segment=='open' and name=='JWS':
                no,neg,t,si,j=local_counter(model,ha,hb,xa,xb,k,ww)
                if no:o.update(segment='tube_counter',segment_bound=neg,refutation_t=t,refutation_side=si,refutation_rival=j)
                else:
                    state,n,l=certify_segment(model,ha,hb,xa,xb,k,ww);o.update(segment=state,leaves=n,segment_bound=l)
            else:
                state,n,l=certify_segment(model,ha,hb,xa,xb,k,ww);check(state==row.segment,'directional decision')
                if state=='no' and name=='Prototype':
                    vals=[model.margin(w,j,shifted(x,k,z[k]))-EX*norm(off(model.delta[w,j],k))
                          for x in (xa,xb) for z,w in zip((xa,xb),ww) for j in range(len(model.labels)) if j!=w]
                    check(any(v<0 for v in vals),'certified affine negative')
                o.update(segment=state,leaves=n,segment_bound=l)
            rows.append(o)
    folder=ROOT/'certified';folder.mkdir(exist_ok=True,parents=True)
    if rows:pd.DataFrame(rows).to_csv(folder/(tag+'.csv.gz'),index=False)
    return len(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    files=sorted((a.study/'frames').glob('*.csv'))
    with ProcessPoolExecutor(a.workers,mp_context=get_context('spawn'),initializer=init,initargs=(str(a.study.resolve()),)) as pool:
        n=list(pool.map(run_case,files))
    print(sum(n),'candidate decisions replayed with outward rounding',flush=True)


if __name__=='__main__':main()
