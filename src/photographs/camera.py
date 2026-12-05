"""Audit photographed correct/error pairs and a common segment of nuisance coordinates."""
import argparse, itertools, json, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd

EH=1e-5
EX=.001
GUARD=1e-8

class JWS:
    def __init__(self,file,panel):
        key=panel+'_continuous_'
        self.M=file[key+'M'].astype(float);self.A=file[key+'A'].astype(float);self.prior=file[key+'prior'].astype(float)
        self.labels=file[key+'names'].astype(str);self.normM=np.linalg.norm(self.M,axis=1)
    def score(self,h,x):
        s=h+self.M@x/np.linalg.norm(x)
        return self.prior+(s*(8+s))@self.A/39
    def bound(self,h,x,rh,rx,w):
        t=self.M@x;rr=np.linalg.norm(x)
        if rr<=rx:return -np.inf
        s=h+t/rr
        q=rx/rr;chord=q*np.sqrt(2/(1+np.sqrt(1-q*q)))
        d=self.A[:,[w]]-self.A
        alpha=(8+2*s)[:,None]*d
        width=rh+self.normM*chord
        loss=rh*abs(alpha).sum(0)+chord*np.linalg.norm(self.M.T@alpha,axis=0)+(width*width)@np.maximum(-d,0.)
        scores=self.prior+(s*(8+s))@self.A/39
        values=scores[w]-scores-loss/39;values[w]=np.inf
        return float(values.min())
    def h_counter(self,h,x,rh,w):
        # A feasible box corner per rival. The selected j and corner are sufficient
        # for a refutation even when the corner is not the true global minimum.
        s=h+self.M@x/np.linalg.norm(x);d=self.A[:,[w]]-self.A
        signs=np.sign(d*(8+2*s)[:,None])
        v=s[:,None]-rh*signs
        m=self.prior[w]-self.prior+np.sum(d*v*(8+v),axis=0)/39;m[w]=np.inf
        j=int(np.argmin(m))
        return j,float(m[j]),signs[:,j]

class Proto:
    def __init__(self,file):
        self.p=file['prototypes'].astype(float);self.labels=file['labels'].astype(str)
    def score(self,h,x):
        return -np.sum((self.p-x)**2,axis=1)
    def bound(self,h,x,rx,w,k):
        score=self.score(h,x);diff=np.delete(self.p-self.p[w],k,axis=1)
        mar=score[w]-score-2*rx*np.linalg.norm(diff,axis=1);mar[w]=np.inf
        return float(mar.min())


def changed(x,k,value):
    y=x.copy();y[k]=value;return y


def segment(model,h0,h1,x0,x1,k,ww):
    dh=np.max(abs(h1-h0));dx=np.linalg.norm(np.delete(x1-x0,k))
    def middle(t):
        h=h0+t*(h1-h0);x=x0+t*(x1-x0)
        return h,[changed(x,k,xx[k]) for xx in (x0,x1)]
    if isinstance(model,Proto):
        lb=min(model.bound(h,changed(o,k,xx[k]),EX,w,k) for h,o in ((h0,x0),(h1,x1)) for xx,w in zip((x0,x1),ww))
        return ('yes' if lb>GUARD else 'no',1,lb)
    todo=[(0,0)];accepted=0;worst=np.inf
    while todo:
        n,level=todo.pop();rad=2.**(-level-1);mid=(2*n+1)*rad
        h,branches=middle(mid)
        for x,w in zip(branches,ww):
            if model.score(h,x).argmax()!=w:return 'no',accepted,-np.inf
        rs=[model.bound(h,x,EH+rad*dh,EX+rad*dx,w) for x,w in zip(branches,ww)]
        lo=min(rs)
        if lo>GUARD:
            worst=min(worst,lo);accepted+=1
        elif level>=16:
            return 'open',accepted,lo
        else:
            todo.extend(((2*n+1,level+1),(2*n,level+1)))
    return 'yes',accepted,worst


def midpoint(model,ha,hb,xa,xb,k,ww):
    h=(ha+hb)/2;xm=(xa+xb)/2
    rh=np.max(abs(hb-ha))/2;rx=np.linalg.norm(np.delete(xb-xa,k))/2
    if isinstance(model,Proto):
        m=min(model.bound(h,changed(xm,k,xx[k]),rx,w,k) for xx,w in zip((xa,xb),ww))
        return ('yes' if m>GUARD else 'exact_no',m,-1,-1)
    lbs=[]
    for side,(xx,w) in enumerate(zip((xa,xb),ww)):
        x=changed(xm,k,xx[k]);j,v,sg=model.h_counter(h,x,rh,w)
        if v < -1e-10:return 'h_corner',v,side,j
        lbs.append(model.bound(h,x,rh,rx,w))
    lo=min(lbs)
    return ('yes' if lo>GUARD else 'open',lo,-1,-1)

def measure(model,ha,hb,xa,xb,wa,wb,k):
    dh=np.max(abs(hb-ha));dx=np.linalg.norm(np.delete(xb-xa,k))
    negatives=[]
    for b,(h,x,other,w) in enumerate(((hb,xb,xa,wa),(ha,xa,xb,wb))):
        ss=model.score(h,changed(x,k,other[k]))
        m=ss[w]-ss;m[w]=np.inf
        j=int(np.argmin(m));negatives.append((m[j],b,j))
    m,side,j=min(negatives)
    row=dict(dh=dh,dx=dx,cross_margin=m,cross=int(m>GUARD),corner_side=side,corner_rival=j,
             segment='corner_no',leaves=0,segment_lb=np.nan,ball='corner_no',ball_value=m,ball_side=side,ball_rival=j)
    if m>GUARD:
        state,leaves,low=segment(model,ha,hb,xa,xb,k,(wa,wb))
        ball,v,b,rival=midpoint(model,ha,hb,xa,xb,k,(wa,wb))
        row.update(segment=state,leaves=leaves,segment_lb=low,ball=ball,ball_value=v,ball_side=b,ball_rival=rival)
    return row


def init(study):
    global ROOT
    ROOT=Path(study)


def run_case(filename):
    meta=pd.read_csv(filename,keep_default_na=False,dtype={'geometry':str,'light':str})
    spec=meta.specimen.iloc[0];panel=meta.panel.iloc[0]
    with np.load(Path(filename).with_suffix('.npz')) as file:
        xx,hh,jw=file['x'],file['h'],file['w']
    with np.load(ROOT/'models/image_galleries.npz') as par:jws=JWS(par,panel)
    with np.load(ROOT/'models'/(panel+'_model.npz')) as par:proto=Proto(par)
    total_pairs=0;allrows=[];counts=[];frames=[]
    for name,model in (('JWS',jws),('Prototype',proto)):
        wins=[int(model.score(h,x).argmax()) for h,x in zip(hh,xx)]
        if name=='JWS':assert np.array_equal(wins,jw)
        gt=np.where(model.labels==spec)[0].item()
        pairs=switch=correct_error=orig_h=0
        for geo,g in meta.groupby('geometry',sort=False):
            for a,b in itertools.combinations(g.index,2):
                pairs+=1;wa,wb=wins[a],wins[b]
                orig_h+=int(np.max(abs(hh[a]-hh[b]))<=2*EH)
                if wa==wb:continue
                switch+=1
                if gt not in (wa,wb):continue
                correct_error+=1
                for k in range(9):
                    val=measure(model,hh[a],hh[b],xx[a],xx[b],wa,wb,63+k)
                    allrows.append(dict(panel=panel,model=name,specimen=spec,geometry=geo,primary_axis=int(g.primary_axis.iloc[0]),
                                        a=a,b=b,target=k,winner_a=wa,winner_b=wb,rival_id=model.labels[wb if wa==gt else wa],**val))
        counts.append(dict(panel=panel,model=name,specimen=spec,photos=len(meta),correct=sum(w==gt for w in wins),
                           pairs=pairs,switches=switch,correct_error=correct_error,fixed_h=orig_h))
        frames.append(wins)
    out=ROOT/'audit';out.mkdir(exist_ok=True,parents=True)
    tag=Path(filename).stem
    pd.DataFrame(counts).to_csv(out/(tag+'_counts.csv'),index=False)
    if allrows:pd.DataFrame(allrows).to_csv(out/(tag+'_decisions.csv.gz'),index=False)
    return tag,len(allrows),sum(q['segment']=='yes' for q in allrows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    files=sorted((a.study/'frames').glob('*.csv'))
    with ProcessPoolExecutor(a.workers,mp_context=get_context('spawn'),initializer=init,initargs=(str(a.study.resolve()),)) as pool:
        for i,x in enumerate(pool.map(run_case,files)):
            if (i+1)%10==0 or i==len(files)-1: print('Completed',i+1,'/',len(files),flush=True)


if __name__=='__main__':main()
