from pathlib import Path
import sys
import numpy as np,pandas as pd,torch
from PIL import Image
from vision import ROOT,JWS,Lighting,Classifier,diff

def run(obj='Bark',angle=60,bits=8):
    raw=pd.read_csv(ROOT/'work/exposures.csv');light=Lighting(raw[(raw.object==obj)&(raw.angle==angle)],ROOT/'work/sources');cl=Classifier(); rows=[];roots=[];cache={}
    def get(a,b,t):
        key=a if t==0 else b if t==1 else (a,b,t)
        if key not in cache:cache[key]=cl.run(light.render(a,b,t,bits))
        return cache[key]
    for key in light.names:
        f=get('main',key,1);rows.append([key,cl.refs[f.w],f.margin]);
    print('endpoints',rows,flush=True)
    arr=light.render('main','main',0,bits)
    if bits==8:print('anchor exact',np.array_equal(arr,np.asarray(Image.open(JWS/f'work/views/Drexel/Drexel_{obj}_{angle:03}.png'))),flush=True)
    for a in light.names:
        for b in light.names[light.names.index(a)+1:]:
            fa=get(a,b,0); fb=get(a,b,1)
            if fa.w==fb.w:continue
            l=0.;u=1.; left=fa;right=fb
            for it in range(24):
                t=(l+u)/2;f=get(a,b,t)
                if f.w==left.w:l=t;left=f
                else:u=t;right=f
            q=dict(a=a,b=b,l=l,u=u,**diff(left,right,cl));roots.append(q)
            if q['dz']>0 and q['cross']:print('shape crossing',q,flush=True)
            cache={k:v for k,v in cache.items() if isinstance(k,str)}
    df=pd.DataFrame(roots);df.to_csv(ROOT/f'work/pilot_{obj}_{angle}_{bits}.csv',index=False); print('roots',len(df),df.groupby(['dz','cross']).size().to_dict() if len(df) else {},flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(*([sys.argv[1],int(sys.argv[2]),int(sys.argv[3])] if len(sys.argv)>1 else []))
