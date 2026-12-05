"""Reproduce the external camera-collection check using the frozen JWS and Drexel search."""
import argparse,hashlib,io,itertools,json,os,re,sys,tarfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
BASE=Path(__file__).resolve().parent
project = BASE.parent if (BASE.parent/'jws_lumi').is_dir() else BASE.parent.parent
LAB=Path(os.environ.get('JWS_LUMI',str(project/'jws_lumi'))).resolve()
sys.path.insert(0,str(LAB))
from vision import CKEYS,LKEYS,Frame,Classifier,ImageBlocks,build_transform,stage,Native
from model import Model
from chroma import raw_ratios,smooth_logs,Tangents,raw_direction,covariance_direction
from smooth import Smooth,smooth_check
from continuous import base_at,twin
from certificate import check
from acquire import recognize,cost
OUT=BASE/'results';DATA=BASE/'inputs'
SCALES=(7,8,5);POSES=((1,2,3,10),(4,5,6,11),(7,8,9,12))
def rid(spec,scale,idx):return f'{spec}__{scale}_{idx}'
def source(spec,scale,idx):
    with Image.open(DATA/(rid(spec,scale,idx)+'.png')) as im:return np.array(im.convert('RGB'))
def resize(x):return np.array(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC))
def prepare(archive):
    DATA.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);records=[]
    with tarfile.open(archive,'r:') as tar:
        for m in tar:
            if not m.isfile():continue
            bits=Path(m.name).parts
            if len(bits)<4:continue
            mt=re.search(r'scale_(\d+)_im_(\d+)_col\.png$',bits[-1])
            if not mt:continue
            scale,idx=map(int,mt.groups())
            if not (scale in SCALES or (scale,idx)==(6,1)):continue
            cat,sample=bits[-3:-1];spec=cat+'-'+sample;key=rid(spec,scale,idx);buf=tar.extractfile(m).read();(DATA/(key+'.png')).write_bytes(buf)
            records.append(dict(specimen=spec,material=cat,sample=sample,scale=scale,idx=idx,member=m.name,sha256=hashlib.sha256(buf).hexdigest()))
    tab=pd.DataFrame(records).sort_values(['specimen','scale','idx']);tab.to_csv(OUT/'sources.csv',index=False)
    names=sorted(tab.specimen.unique());assert len(names)==44 and tab.material.nunique()==11;tf=build_transform();clip=type('Wavelets',(),{'tf':tf})();orig={};smooth={}
    with torch.inference_mode():
        for spec in names:
            image=resize(source(spec,6,1));x=torch.tensor(image).permute(2,0,1).contiguous().float()[None]/255
            im=ImageBlocks(x,tf);parts=[*im.rings_grid(),*[stage(im,k) for k in LKEYS+CKEYS]]
            ratios={k:smooth_logs(r).mean() for k,r in zip(CKEYS,raw_ratios(image,clip))}
            for k,raw in zip(('E7','E8','P')+LKEYS+CKEYS,parts):
                a=raw[0].copy();orig.setdefault(k,[]).append(a);b=a.copy()
                if k in ratios:b[-1]=ratios[k]
                smooth.setdefault(k,[]).append(b)
    for name,blocks in [('native',orig),('smooth',smooth)]:np.savez_compressed(OUT/(name+'.npz'),**{k:np.stack(a) for k,a in blocks.items()},names=np.array(names))
    print(len(names),len(tab),flush=True)
def gallery(smooth, gallery_type=Native):
    kind='smooth' if smooth else 'native';cls=Smooth if smooth else Classifier;cl=cls.__new__(cls)
    with np.load(OUT/(kind+'.npz')) as z:
        cl.refs=z['names'];cl.m=Model({k:z[k] for k in z.files if k!='names'},len(cl.refs))
    cl.tf=build_transform();cl.g=gallery_type(cl.m);return cl
class Blend:
    def __init__(self,ims):
        self.exposure=1.;self.rads={}
        unmatched=len({im.shape[:2] for im in ims.values()})!=1
        for i,im in ims.items():
            v=im.astype(float)/255;rad=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
            if unmatched:
                rad=np.stack([np.asarray(Image.fromarray(rad[:,:,channel].astype('float32')).resize((224,224),Image.Resampling.BICUBIC)) for channel in range(3)],axis=2).astype(float)
            self.rads[i]=rad
    def radiance(self,k):return self.rads[k]
def observed(spec,cl):
    rows=[];pairs=[];choice=None
    for scale in SCALES:
        for pi,codes in enumerate(POSES):
            if any(not (DATA/(rid(spec,scale,k)+'.png')).is_file() for k in codes):continue
            ims={k:source(spec,scale,k) for k in codes};frames={k:cl.run(resize(im)) for k,im in ims.items()}
            for k,fr in frames.items():
                rec=dict(specimen=spec,scale=scale,pose=pi,light=k,true=spec,winner=cl.refs[fr.w],correct=int(cl.refs[fr.w]==spec))
                for method in ('witness','gradient'):
                    y,reads,_=recognize(cl.g,fr.h,cl.g.F@fr.f,float(fr.f@fr.f),lambda j:fr.z[j],method)
                    assert y==fr.w;rec[method]=cost(reads)[0]
                rows.append(rec)
            eligible=[]
            for a,b in itertools.combinations(codes,2):
                q=check(frames[a],frames[b],cl);pairs.append(dict(specimen=spec,scale=scale,pose=pi,a=a,b=b,**q))
                if frames[a].w!=frames[b].w:eligible.append((a,b))
            if choice is None and eligible:
                eligible.sort(key=lambda p:hashlib.sha256(f'{spec}|{scale}|{pi}|{p[0]}|{p[1]}'.encode()).digest())
                a,b=eligible[0];choice=(scale,pi,a,b,Blend({a:ims[a],b:ims[b]}))
    pd.DataFrame(rows).to_csv(OUT/(spec+'_observed.csv'),index=False);pd.DataFrame(pairs).to_csv(OUT/(spec+'_pairs.csv'),index=False)
    return choice
def search(obj,choice,cl,methods=('projected','gradient','covariance')):
    rec=[];examples=[]
    if choice is None:return rec,examples
    scale,angle,la,lb,li=choice;pairs=[(la,lb)]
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
                        q.update(object=obj,method=method,scale=scale,pose=angle,light_a=la,light_b=lb,light_t=t,anchor=t0,target=k,amp=amp,mode=mode,rms255=float(255*np.mean((ia-ib)**2)**.5))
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
def run(i,n):
    native,sm=gallery(False),gallery(True)
    order=sorted(native.refs,key=lambda name:(not name.endswith('-sample_d'),name))
    for spec in order[i::n]:
        if (OUT/(spec+'_pairs.csv')).exists() and (not spec.endswith('-sample_d') or (OUT/(spec+'_trials.csv')).exists()):continue
        choice=observed(spec,native)
        if spec.endswith('-sample_d'):
            rec,examples=search(spec,choice,sm);pd.DataFrame(rec).to_csv(OUT/(spec+'_trials.csv'),index=False)
            for mode,a,b,q in examples:
                file=OUT/(spec+'_'+mode+'.npz');np.savez_compressed(file,a=a,b=b)
                with np.load(file) as pix:
                    fa,fb=sm.run(pix['a']),sm.run(pix['b']);v=smooth_check(fa,fb,int(q['target']),sm)
                    assert v['smooth_primary']==1 and v['smooth_a']==q['smooth_a'] and v['smooth_b']==q['smooth_b']
                pd.DataFrame([q]).to_csv(OUT/(spec+'_'+mode+'.csv'),index=False)
        print(spec,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    else:run(int(sys.argv[1]),int(sys.argv[2]))
