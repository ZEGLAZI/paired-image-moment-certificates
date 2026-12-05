"""Access multiscale blocks of the transfer JWS only when a caller requests them."""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import rankdata
from dataset import ROOT,R,W,LEVELS,LKEYS,CKEYS
sys.path.insert(0,str(ROOT/'upstream'))
import wavelets_original as source
from jws_frozen import transformed

def normal_tied(x):
    ranks=rankdata(x.cpu().numpy(),axis=1,method='average').astype('float32')
    u=(torch.from_numpy(ranks)-.5)/x.shape[1]
    return np.sqrt(2)*torch.erfinv((2*u-1).clamp(-.99999,.99999))
source.rank_gaussian=normal_tied

def build_transform():
    return source.DTCWTForward(J=3,biort='near_sym_b',qshift='qshift_b').eval()

def pixels(path):
    with Image.open(path) as im: a=np.copy(np.asarray(im.convert('RGB')))
    return torch.from_numpy(a).permute(2,0,1).contiguous().float()[None]/255

def cells(a,level):
    # BCHW -> (B * regions, samples, channels). Orientation is already a sample axis for colour.
    b,c,h,w=a.shape
    if h%level or w%level:raise ValueError('image dimensions must be multiples of 32')
    return a.reshape(b,c,level,h//level,level,w//level).permute(0,2,4,3,5,1).reshape(b*level**2,-1,c)

class ImageBlocks:
    def __init__(self,x,transform):
        self.b=len(x)
        _,coeff=transform(source.rgb_to_opponent(x))
        self.re=[t[...,0].float() for t in coeff]
        powers=[a*a+t[...,1].float()**2 for a,t in zip(self.re,coeff)]
        mags=[torch.sqrt(v+1e-10) for v in powers]
        mid=mags[1][:,0];hw=mid.shape[-2:]
        means=[F.interpolate(v[:,0].mean(1,keepdim=True),size=hw,mode='bilinear',align_corners=False) for v in mags]
        self.nine=torch.cat([mid,*means],dim=1)
        self.powers=powers
    def rings_grid(self):
        def log(x):return x.clamp_min(1e-10).log()
        x=cells(self.nine,4);energy=log(x.square().mean(1));energy=torch.cat((energy[:,:6].sort(1).values,energy[:,6:]),1)
        es=[energy.reshape(self.b,16,9)];ps=[];col=[]
        for a,p in zip(self.re,self.powers):
            b,c,o,h,w=a.shape
            # Moments over six orientations and all pixels in a cell.
            z=cells(a.reshape(b,c*o,h,w),4).reshape(b*16,-1,c,o)
            col.append(log(z.square().mean((1,3))).reshape(b,16,3))
            pp=cells(p[:,0],4).mean(1).mean(1)
            ps.append(log(pp).reshape(b,16,1))
        tq=lambda v:v.to(torch.float16).numpy().astype(float)
        return tq(es[0]),tq(torch.cat(col,dim=-1)),tq(torch.cat(ps,dim=-1))
    def luminance(self,level):
        x=cells(self.nine,level)
        f=source.fit_copula(x)[0].to(torch.float16).numpy()
        return transformed(f,9,True).reshape(self.b,level**2,13).mean(1)
    def colour(self,scale,level):
        a=self.re[scale];b,c,o,h,w=a.shape
        z=cells(a.reshape(b,c*o,h,w),level).reshape(b*level**2,-1,c,o).permute(0,1,3,2).reshape(b*level**2,-1,3)
        f=source.fit_mggd(z)[0].to(torch.float16).numpy()
        return transformed(f,3).reshape(b,level**2,8).mean(1)

def stage(im,key):
    return im.luminance(int(key[1])) if key[0]=='L' else im.colour(int(key[1]),int(key[2]))

def read_manifest(scene):
    d=pd.read_csv(R/(scene+'_manifest.csv'))
    return pd.concat([d[d.role=='ref'].sort_values('object'),d[d.role=='query'].sort_values('name')],ignore_index=True)

@torch.inference_mode()
def extract(scene):
    while not (R/(scene+'_manifest.csv')).exists():time.sleep(2)
    d=read_manifest(scene);data={};tf=build_transform()
    for i,r in enumerate(d.itertuples()):
        ob=ImageBlocks(pixels(ROOT/r.file),tf);g=ob.rings_grid()
        for k,a in zip(['E7','E8','P'],g):data.setdefault(k,[]).append(a[0])
        for k in LKEYS+CKEYS:data.setdefault(k,[]).append(stage(ob,k)[0])
    np.savez_compressed(R/f'{scene}_blocks.npz',**{k:np.stack(v) for k,v in data.items()})
    print(scene,len(d),'images, extracted blocks',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for s in sys.argv[1:]:extract(s)
