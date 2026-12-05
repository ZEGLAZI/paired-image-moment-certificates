"""Continuous-estimator control. Symmetric, common-luminance floating RGB pairs."""
import sys
import cv2,numpy as np,pandas as pd,torch
from vision import ROOT,JWS,Lighting,Classifier
from chroma import Tangents,raw_direction,covariance_direction
from validate import select
from smooth import Smooth,smooth_check
GRID=2**20

def base_at(li,aa,bb,t):
    v=np.clip(((1-t)*li.radiance(aa)+t*li.radiance(bb))/li.exposure,0,1)
    srgb=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
    from PIL import Image
    q=np.stack([np.asarray(Image.fromarray(srgb[:,:,i].astype('float32')).resize((224,224),Image.Resampling.BICUBIC)) for i in range(3)],2)
    return ((np.rint(np.clip(q,0,1)*GRID)/GRID).astype('float32'))
def twin(base,d,amp):
    bi=np.rint(base*GRID).astype(int);r,g=bi[:,:,0],bi[:,:,1];room=np.minimum.reduce([r,g,GRID-r,GRID-g]);v=np.clip(np.rint(d*amp*GRID),-room,room).astype(int)
    a=bi.copy();b=bi.copy();a[:,:,0]+=v;a[:,:,1]-=v;b[:,:,0]-=v;b[:,:,1]+=v
    a=a.astype('float32')/float(GRID);b=b.astype('float32')/float(GRID);assert np.array_equal(a[:,:,0]+a[:,:,1],b[:,:,0]+b[:,:,1]);return a,b
def run_one(obj,tab,cl,native,methods=('projected','gradient')):
    if obj=='Bark':angle=60;li=Lighting(tab[(tab.object==obj)&(tab.angle==angle)],ROOT/'work/sources');pairs=[('main','top')]
    else:angle,li,pairs=select(obj,tab,native)
    rec=[];examples=[]
    if not pairs:return rec,examples
    for la,lb in pairs[:1]:
        left,right=0.,1.;lf,rf=cl.run(base_at(li,la,lb,left)),cl.run(base_at(li,la,lb,right))
        if lf.w==rf.w:return rec,examples
        for _ in range(17):
            t=(left+right)/2;fr=cl.run(base_at(li,la,lb,t))
            if fr.w==lf.w:left=t;lf=fr
            else:right=t;rf=fr
        t0=(left+right)/2;yc,yd=lf.w,rf.w;base=base_at(li,la,lb,t0);tan=Tangents(base,cl)
        for method in methods:
            chosen=[]
            for k in (5,8,4,7,3,6):
                d=tan.direction(k)
                if d is None:continue
                if method in ('gradient','covariance'):
                    ge=raw_direction(tan,k) if method=='gradient' else covariance_direction(tan,k)
                    if ge is None:continue
                    d=ge*(np.linalg.norm(d)/np.linalg.norm(ge))
                for amp in (.025,.012,.035,.04,.12,.32,.7):
                    def ev(t):
                        pa,pb=twin(base_at(li,la,lb,t),d,amp);a,b=cl.run(pa),cl.run(pb)
                        mean=float((a.s[yc]-a.s[yd]+b.s[yc]-b.s[yd])/2)
                        return mean,pa,pb,a,b
                    def keep(t,out,mode):
                        m,ia,ib,a,b=out;q=smooth_check(a,b,k,cl)
                        q.update(object=obj,method=method,angle=angle,light_a=la,light_b=lb,light_t=t,anchor=t0,target=k,amp=amp,mode=mode,rms255=float(255*np.mean((ia-ib)**2)**.5))
                        rec.append(q)
                        if q['smooth_primary']:
                            key=(q['smooth_stable'],min(q['smooth_la'],q['smooth_lb']))
                            if not chosen or key>chosen[0]:chosen[:]=[key,ia,ib,q]
                        return q
                    root=ev(t0);q=keep(t0,root,'fixed')
                    if q['smooth_primary'] and q['smooth_stable']:break
                    # Re-centre at the midpoint of the two branches. Both directions receive the same budget.
                    prev=None;lo=hi=None
                    for step in (.001,.006,.035):
                        tlo=max(0.,t0-step);thi=min(1.,t0+step)
                        L=ev(tlo);H=ev(thi)
                        if L[0]*H[0]<=0:lo,hi=tlo,thi;break
                    if lo is None:continue
                    best=(t0,root);bestabs=abs(root[0])
                    for j in range(9):
                        mid=(lo+hi)/2;v=ev(mid)
                        if abs(v[0])<bestabs:best=mid,v;bestabs=abs(v[0])
                        if v[0]*L[0]>0:lo=mid;L=v
                        else:hi=mid;H=v
                    q=keep(*best,'balanced')
                    if q['smooth_primary'] and q['smooth_stable']:break
                if chosen and chosen[0][0]:break
            if chosen:
                _,ia,ib,q=chosen;examples.append((method,ia,ib,q))
    return rec,examples
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);tab=pd.read_csv(ROOT/'work/exposures.csv');cl=Smooth();na=Classifier();out=ROOT/'results'/'continuous';out.mkdir(exist_ok=True)
    objs=['Bark'] if len(sys.argv)==1 else sorted(set(tab.object)-{'Bark'})[int(sys.argv[1])::int(sys.argv[2])]
    for obj in objs:
        rec,ex=run_one(obj,tab,cl,na);pd.DataFrame(rec).to_csv(out/f'{obj}_trials.csv',index=False)
        for method,a,b,q in ex:np.savez_compressed(out/f'{obj}_{method}.npz',a=a,b=b);pd.DataFrame([q]).to_csv(out/f'{obj}_{method}.csv',index=False)
        print(obj,len(rec),[(m,q['smooth_stable']) for m,a,b,q in ex],flush=True)
