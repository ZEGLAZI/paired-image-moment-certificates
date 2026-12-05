"""Refit the gallery with interpolated continuous shape; verify certificates under measured errors."""
import hashlib
import cv2,numpy as np,pandas as pd,torch
from PIL import Image
from chroma import moments,smooth_logs,raw_ratios
from vision import CKEYS,LKEYS,Frame,ImageBlocks,Classifier,JWS,ROOT,stage,load,Native
from model import Model
from certificate import EPS_H,EPS_F,TOL,robust_margin

class Smooth(Classifier):
    def __init__(self, gallery_type=Native):
        super().__init__(gallery_type);reg,n,raw,_=load('Drexel')
        for i,row in enumerate(reg.iloc[:n].itertuples()):
            im=np.asarray(Image.open(JWS/row.file));ratios=raw_ratios(im,self)
            for name,r in zip(CKEYS,ratios):raw[name][i,-1]=smooth_logs(r).mean()
        self.m=Model(raw,n);self.g=gallery_type(self.m)
    @torch.inference_mode()
    def run(self,array):
        denom=1. if array.dtype.kind=='f' else float(np.iinfo(array.dtype).max)
        x=torch.from_numpy(np.array(array,copy=True)).permute(2,0,1).contiguous().float()[None]/denom
        im=ImageBlocks(x,self.tf);parts=[*im.rings_grid(),*[stage(im,k) for k in LKEYS]]
        for k in CKEYS:
            s,v=int(k[1]),int(k[2]);values=stage(im,k);rat=moments(im.re[s][0],v).numpy()
            values[0,-1]=smooth_logs(rat).mean();parts.append(values)
        return Frame(parts,self.m,self.g)

def smooth_check(a,b,k,cl):
    h=(a.h+b.h)/2;f=(a.f+b.f)/2;z=(a.z+b.z)/2;za=z.copy();zb=z.copy();za[k]=a.z[k];zb[k]=b.z[k]
    dh=float(abs(a.h-b.h).max());dv=float(np.linalg.norm(np.r_[a.f-b.f,np.delete(a.z-b.z,k)]));sw=a.w!=b.w
    swapA=a.z.copy();swapA[k]=b.z[k];swapB=b.z.copy();swapB[k]=a.z[k]
    swap=sw and cl.scores(a.h,a.f,swapA).argmax()==b.w and cl.scores(b.h,b.f,swapB).argmax()==a.w
    la=robust_margin(cl,h,f,za,a.w,EPS_H,EPS_F);lb=robust_margin(cl,h,f,zb,b.w,EPS_H,EPS_F)
    common=dh<=2*EPS_H and dv<=2*EPS_F
    return dict(smooth_switch=int(sw),smooth_swap=int(swap),smooth_k=k,smooth_dh=dh,smooth_dv=dv,smooth_dz=float(abs(a.z[k]-b.z[k])),smooth_feasible=int(common),smooth_primary=int(common and sw and min(la,lb)>TOL),smooth_la=la,smooth_lb=lb,smooth_ma=a.margin,smooth_mb=b.margin,smooth_stable=int(min(a.margin,b.margin)>=1e-4),smooth_a=cl.refs[a.w],smooth_b=cl.refs[b.w])
