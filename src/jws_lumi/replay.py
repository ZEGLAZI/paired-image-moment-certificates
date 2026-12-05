"""Reopen stored images, evaluate the original entry point and the continuous estimator, check bounds."""
import hashlib,sys
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from smooth import Smooth,smooth_check
from vision import ROOT,JWS,Classifier,ImageBlocks,CKEYS,LKEYS,stage
from certificate import check,EPS_H,EPS_F
from live import Engine

def table(directory,pattern):
    files=sorted(p for p in directory.glob(pattern) if p.stat().st_size>5)
    return pd.concat([pd.read_csv(x) for x in files],ignore_index=True) if files else pd.DataFrame()
def decode(p):
    x=cv2.imread(str(p),cv2.IMREAD_UNCHANGED);assert x is not None
    return np.ascontiguousarray(x[:,:,::-1])
def direct(x,cl):
    div=1 if x.dtype.kind=='f' else np.iinfo(x.dtype).max
    t=torch.tensor(x.copy()).permute(2,0,1).contiguous().float()[None]/div
    ob=ImageBlocks(t,cl.tf);e,p=cl.m.rings(*ob.rings_grid());ang=cl.m.angular(e[0],cl.m.angles(p[0]));zs={k:cl.m.pooled(k,stage(ob,k)[0]) for k in LKEYS+CKEYS}
    return cl.m.classify(ang,zs)[1]
def margin(s,y):return s[y]-np.max(np.delete(s,y))
def samples(cl,a,b,k,lowera,lowerb,smooth=False):
    rng=np.random.default_rng(41119);h=(a.h+b.h)/2;f=(a.f+b.f)/2;z=(a.z+b.z)/2
    for fr,limit in zip((a,b),(lowera,lowerb)):
        basez=fr.z.copy() if not smooth else z.copy();basez[k]=fr.z[k]
        other=[i for i in range(len(basez)) if i!=k] if smooth else []
        for j in range(32):
            q=rng.normal(size=len(f)+len(other));q*=EPS_F/np.linalg.norm(q);sty=basez.copy()
            if other:sty[other]+=q[len(f):]
            sc=cl.scores(h+EPS_H*rng.choice([-1.,1.],size=len(h)),f+q[:len(f)],sty);assert margin(sc,fr.w)>=limit-1e-10
    return 64
@torch.inference_mode()
def run():
    cl=Classifier();sm=Smooth();en=Engine(cl.m);res=ROOT/'results';records=[];select=table(res/'confirmation','*_selected.csv').to_dict('records')
    natural=table(res/'natural','*_boundaries.csv')
    for n,r in natural[(natural.exact+natural.primary)>0].iterrows():
        batch=pd.read_csv(res/'natural'/f'{r.object}_boundaries.csv');ix=int(batch[batch.angle==r.angle].reset_index(drop=True).query('a==@r.a and b==@r.b').index[0]);select.append(dict(**r.to_dict(),pair=f'{r.object}_{r.angle}_{ix}',method='lamps_initial',centre='lamp_initial'))
    for r in select:
        base=ROOT/'work'/'natural_pairs' if r['centre']=='lamp_initial' else res/'pairs';stem=r['pair'];fa,fb=[base/f'{stem}_{c}.png' for c in 'ab'];aa,bb=decode(fa),decode(fb);a,b=cl.run(aa),cl.run(bb);q=check(a,b,cl)
        assert q['primary']==int(r['primary']) and q['exact']==int(r['exact']) and q['k']==int(r['k']) and a.w!=b.w and np.any(aa!=bb)
        for pix,fr,path in ((aa,a,fa),(bb,b,fb)):
            independent=direct(pix,cl);assert np.max(abs(independent-fr.s))<1e-10
            if aa.dtype==np.uint8:assert en.decide(path,'direct')[0]==fr.w and en.decide(path,'witness')[0]==fr.w
        if q['exact']:assert np.array_equal(a.f,b.f) and np.array_equal(a.h,b.h)
        if q['primary']:samples(cl,a,b,q['k'],q['lower_a'],q['lower_b'])
        h=(a.h+b.h)/2;f=(a.f+b.f)/2;k=q['k'];_,tr0=cl.path(h,f,a.z);_,tr1=cl.path(h,f,b.z)
        z0,z1=b.z.copy(),a.z.copy();swap=cl.scores(a.h,a.f,z0).argmax()==b.w and cl.scores(b.h,b.f,z1).argmax()==a.w
        assert swap
        sa,sb=sm.run(aa),sm.run(bb);ss=smooth_check(sa,sb,k,sm)
        if ss['smooth_primary']:samples(sm,sa,sb,k,ss['smooth_la'],ss['smooth_lb'],True)
        px=aa.astype(float)-bb.astype(float);p=np.any(px!=0,axis=2)
        records.append(dict(pair=stem,object=r['object'],angle=r['angle'],centre=r['centre'],method=r.get('method','lamps'),bits=aa.dtype.itemsize*8,k=k,label_a=cl.refs[a.w],label_b=cl.refs[b.w],exact=q['exact'],primary=q['primary'],stable=q['stable_margin'],raw_changes=q['raw_changes'],dh=q['dh'],df=q['df'],margin_a=a.margin,margin_b=b.margin,lower_a=q['lower_a'],lower_b=q['lower_b'],first=q['first_selected'],stop_after_k=q['online_both_immediate'],path_a=' '.join(map(str,tr0)),path_b=' '.join(map(str,tr1)),swap=int(swap),pixels=int(p.sum()),rms255=float(np.sqrt((px**2).mean())*255/np.iinfo(aa.dtype).max),max_codes=int(np.abs(px).max()),hash_a=hashlib.sha256(fa.read_bytes()).hexdigest(),hash_b=hashlib.sha256(fb.read_bytes()).hexdigest(),**ss))
    pd.DataFrame(records).to_csv(res/'replay.csv',index=False)
    confirmed=[]
    stored=sorted((res/'continuous').glob('*.npz'))+sorted((res/'covariance').glob('*.npz'))
    for f in stored:
        cd=f.parent;stem=f.stem;obj,method=stem.rsplit('_',1);r=pd.read_csv(cd/f'{stem}.csv').iloc[0]
        with np.load(f) as z:aa,bb=z['a'],z['b']
        a,b=sm.run(aa),sm.run(bb);q=smooth_check(a,b,int(r.target),sm);assert q['smooth_primary']==1 and q['smooth_a']==r.smooth_a and q['smooth_b']==r.smooth_b
        assert np.array_equal(aa[:,:,0]+aa[:,:,1],bb[:,:,0]+bb[:,:,1])
        samples(sm,a,b,int(r.target),q['smooth_la'],q['smooth_lb'],True)
        confirmed.append(dict(object=obj,method=method,file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rms255=r.rms255,**q))
    pd.DataFrame(confirmed).to_csv(res/'continuous_replay.csv',index=False);print('verified',len(records),'native samples and',len(confirmed),'continuous samples',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run()
