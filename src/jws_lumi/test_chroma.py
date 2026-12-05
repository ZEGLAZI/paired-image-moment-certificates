import sys,time
import numpy as np,pandas as pd,torch
from PIL import Image
from vision import ROOT,JWS,Lighting,Classifier,diff
from chroma import Tangents,images,raw_ratios
from certificate import check

def run(bits,idx):
    case='Bark';angle=60;raw=pd.read_csv(ROOT/'work/exposures.csv');li=Lighting(raw[(raw.object==case)&(raw.angle==angle)],ROOT/'work/sources');cl=Classifier();old=pd.read_csv(ROOT/f'work/pilot_{case}_{angle}_{bits}.csv');r=old.iloc[idx%len(old)];b,m,t=(r.a,r.b,(r.l+r.u)/2) if idx>=0 else ('main','top',0.);img=li.render(b,m,t,bits);clock=time.time();tan=Tangents(img,cl);print('build',time.time()-clock,'base',r.a,r.b,cl.run(img).margin,flush=True);rows=[]
    for k in (3,4,5,6,7,8):
        d=tan.direction(k)
        if d is None:continue
        for amp in (.01,.02,.04,.08,.14,.23,.36,.53,.75,1.):
            ia,ib=images(img,d,amp);l=cl.run(ia);rr=cl.run(ib);q=check(l,rr,cl);q.update(target=k,amp=amp,labela=cl.refs[l.w],labelb=cl.refs[rr.w]);rows.append(q)
            if q['class_switch'] and q['delta_groups']==1: print('cross',bits,idx,k,amp,q,flush=True)
    df=pd.DataFrame(rows);df.to_csv(ROOT/f'work/chroma_{bits}_{idx}.csv',index=False); print('end',bits,idx,'delta,cross',df.groupby(['delta_groups','class_switch']).size().to_dict(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(int(sys.argv[1]),int(sys.argv[2]))
