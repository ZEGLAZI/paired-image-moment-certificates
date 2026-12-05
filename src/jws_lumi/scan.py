"""Locate transitions of complete pixel predictions along a colour intervention."""
import itertools,sys,hashlib
import numpy as np,pandas as pd,torch
from chroma import Tangents,raw_direction,frame_at
from vision import ROOT,JWS,Lighting,Classifier
from certificate import check

AMPS=(-1.,-.53,-.23,-.08,-.02,0.,.02,.08,.23,.53,1.)

def scan(img,tan,cl,method,k,save=None):
    ref=tan.direction(k)
    if ref is None:return [],[]
    d=ref if method=='projected' else raw_direction(tan,k)
    if d is None:return [],[]
    # Match the RMS of the intended continuous RGB interventions group by group.
    rms=np.linalg.norm(ref);d=d*(rms/np.linalg.norm(d))
    anchor=cl.run(img)
    def get(t):
        ia=frame_at(img,d,t);return (ia,cl.run(ia)) if t else (ia,anchor)
    def pack(a,b,f,g,l,r,phase):
        q=check(f,g,cl);rm=float(np.sqrt(np.mean(((a.astype(float)-b.astype(float))*(255/np.iinfo(a.dtype).max))**2)));q.update(label_a=cl.refs[f.w],label_b=cl.refs[g.w],t0=l,t1=r,phase=phase,rms255=rm,pixels=int(np.any(a!=b,axis=2).sum()),method=method,target=k,target_hit=int(q['k']==k),full_swap=0)
        if q['k']>=0 and q['class_switch']:
            q['full_swap']=int(cl.scores(f.h,f.f,g.z).argmax()==g.w and cl.scores(g.h,g.f,f.z).argmax()==f.w)
        if save and (q['exact'] or q['primary']):save(a,b,q)
        return q
    profiles={t:get(t) for t in AMPS}; wide=[]; roots=[]
    for a,b in zip(AMPS,AMPS[1:]):
        ia,fa=profiles[a];ib,fb=profiles[b]
        if fa.w==fb.w:continue
        wide.append(pack(ia,ib,fa,fb,a,b,'interval'))
        l,r=a,b
        for _ in range(25):
            t=(l+r)/2;ii,ff=get(t)
            if ff.w==fa.w:l=t;ia,fa=ii,ff
            else:r=t;ib,fb=ii,ff
        roots.append(pack(ia,ib,fa,fb,l,r,'transition'))
    return wide,roots

def pilot(bits,idx):
    raw=pd.read_csv(ROOT/'work/exposures.csv');li=Lighting(raw[(raw.object=='Bark')&(raw.angle==60)],ROOT/'work/sources');cl=Classifier();centers=pd.read_csv(ROOT/f'work/pilot_Bark_60_{bits}.csv');r=centers.iloc[idx%len(centers)];a,b,t=(r.a,r.b,(r.l+r.u)/2) if idx>=0 else ('main','top',0.);img=li.render(a,b,t,bits);tan=Tangents(img,cl);rows=[]
    for method in ('projected','gradient'):
        for k in range(3,9):
            w,rt=scan(img,tan,cl,method,k);rows.extend(w+rt)
            print(method,k,len(rt),sum(q['primary'] for q in w+rt),sum(q['exact'] for q in w+rt),flush=True)
    pd.DataFrame(rows).to_csv(ROOT/f'work/scan_Bark_{bits}_{idx}.csv',index=False)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);pilot(int(sys.argv[1]),int(sys.argv[2]))
