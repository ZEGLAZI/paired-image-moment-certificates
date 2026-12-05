"""Frozen JWS and calibrated variants of measurements of one stationary specimen."""
from pathlib import Path
import hashlib,sys
import numpy as np,pandas as pd
from PIL import Image
import torch,OpenEXR
ROOT=Path(__file__).resolve().parent
JWS=Path(__import__('os').environ.get('JWS_ROOT',str(ROOT.parent/'jws_measure'))).resolve();sys.path.insert(0,str(JWS))
from features import CKEYS,LKEYS,stage,ImageBlocks,build_transform
from dev import load
from native import Native
from model import unit,kernel
from shape_gate import SHAPE,FIXED
from acquire import recognize

class Frame:
    def __init__(self,blocks,m,g):
        e,p=m.rings(*blocks[:3]);self.a=m.angles(p[0]);ang=m.angular(e[0],self.a); b={k:m.pooled(k,x[0]) for k,x in zip(LKEYS+CKEYS,blocks[3:])}; raw=[x.ravel() for x in blocks[:3+len(LKEYS)]];raw+= [x[0,:7] for x in blocks[3+len(LKEYS):]];self.raw=np.concatenate(raw)
        z=np.concatenate([b[k] for k in CKEYS]); self.z=z[SHAPE];self.f=z[FIXED];self.h,self.v,self.n2=g.inputs(ang,np.concatenate([b[k] for k in LKEYS]),self.f);self.s=g.full(self.h,self.v,self.n2,self.z); self.w=int(np.argmax(self.s));self.margin=float(self.s[self.w]-np.max(np.delete(self.s,self.w)))

class Classifier:
    def __init__(self, gallery_type=Native):
        reg,n,_,self.m=load('Drexel');self.refs=reg.object.iloc[:n].to_numpy();self.g=gallery_type(self.m);self.tf=build_transform()
    @torch.inference_mode()
    def run(self,array):
        denom=255. if array.dtype==np.uint8 else 65535.;x=torch.from_numpy(np.array(array,copy=True)).permute(2,0,1).contiguous().float()[None]/denom
        im=ImageBlocks(x,self.tf);parts=[*im.rings_grid(),*[stage(im,k) for k in LKEYS+CKEYS]];return Frame(parts,self.m,self.g)
    def scores(self,h,f,z):return self.g.full(h,self.g.F@f,float(f@f),z)
    def path(self,h,f,z):
        return recognize(self.g,h,self.g.F@f,float(f@f),lambda k:z[k],'witness')[:2]

class Lighting:
    def __init__(self,records,folder):
        self.tab=records.set_index('target');self.names=self.tab.index.tolist();self.raw={};self.folder=folder;anchor=self.tab.loc['main'];self.white=anchor[['wr','wg','wb']].to_numpy(dtype=float);ref=self.radiance('main');self.exposure=float(np.percentile(ref,99));self.h,self.w,_=ref.shape
    def radiance(self,key):
        if key in self.raw:return self.raw[key]
        row=self.tab.loc[key];path=self.folder/row.member;assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
        with OpenEXR.File(str(path),separate_channels=True) as f:raw=np.stack([f.channels()[c].pixels for c in 'RGB'],axis=2).astype(float)
        intensity=np.mean(row[['wr','wg','wb']].to_numpy(dtype=float)/self.white);a=raw/self.white/intensity;self.raw[key]=a;return a
    def render(self,ka,kb,t,bits=8):
        x,y=self.radiance(ka),self.radiance(kb);v=np.clip(((1-t)*x+t*y)/self.exposure,0,1);srgb=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
        if bits==8:
            return np.asarray(Image.fromarray(np.rint(srgb*255).astype('uint8')).resize((224,224),Image.Resampling.BICUBIC))
        if bits!=16:raise ValueError(bits)
        hi=np.stack([np.asarray(Image.fromarray(srgb[:,:,i].astype('float32')).resize((224,224),Image.Resampling.BICUBIC)) for i in range(3)],axis=2)
        return np.rint(np.clip(hi,0,1)*65535).astype('uint16')

def diff(a,b,cl):
    dz=np.flatnonzero(a.z!=b.z);k=int(dz[0]) if len(dz)==1 else -1; dh=abs(a.h-b.h);df=abs(a.f-b.f);w0,w1=a.w,b.w
    da=cl.scores(a.h,a.f,b.z);db=cl.scores(b.h,b.f,a.z)
    return dict(dh=float(dh.max()),df=float(df.max()),dfnorm=float(np.linalg.norm(df)),raw_diff=int(np.count_nonzero(a.raw!=b.raw)),theta_diff=int(sum(a.a!=b.a)),dz=len(dz),k=k,flips=int(w0!=w1),cross=int(da.argmax()==w1 and db.argmax()==w0 and w0!=w1),m0=a.margin,m1=b.margin,label0=cl.refs[w0],label1=cl.refs[w1])
