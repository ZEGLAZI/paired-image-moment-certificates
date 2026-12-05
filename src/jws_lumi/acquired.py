"""Full and conditional decisions on original camera frames; group paired uncertainty by material."""
import sys
import numpy as np,pandas as pd,torch
from PIL import Image
from vision import ROOT,JWS,Lighting,Classifier
from acquire import recognize,cost

def run():
    cl=Classifier();raw=pd.read_csv(ROOT/'work/exposures.csv');dest=ROOT/'results'/'use';dest.mkdir(exist_ok=True)
    for obj in sorted(set(raw.object)-{'Bark'}):
        rec=[]
        for angle in (15,30,45,60,75,90):
            li=Lighting(raw[(raw.object==obj)&(raw.angle==angle)],ROOT/'work/sources')
            for lamp in li.names:
                image=li.render(lamp,lamp,0,8);f=cl.run(image)
                duplicate=np.array_equal(image,np.asarray(Image.open(JWS/f'work/views/Drexel/Drexel_{obj}_{angle:03}.png'))) if lamp=='main' else False
                row=dict(object=obj,angle=angle,lamp=lamp,duplicate_reference_query=int(duplicate),winner=cl.refs[f.w],correct=int(cl.refs[f.w]==obj))
                for meth in ('affine_tight','cone','cheap','gradient','witness'):
                    y,reads,_=recognize(cl.g,f.h,cl.g.F@f.f,float(f.f@f.f),lambda k:f.z[k],meth)
                    assert y==f.w
                    row[meth]=cost(reads)[0];row[meth+'_n']=len(reads)
                rec.append(row)
        pd.DataFrame(rec).to_csv(dest/f'{obj}.csv',index=False)
    obs=pd.concat([pd.read_csv(x) for x in sorted(dest.glob('*.csv'))]);x=obs[obs.lamp!='main'];rr=[]
    for base,meth in [('full','witness'),('affine_tight','cone'),('affine_tight','witness'),('cheap','witness'),('gradient','witness')]:
        u=x.assign(left=63 if base=='full' else x[base],right=x[meth]).groupby('object')[['left','right']].mean().to_numpy();rng=np.random.default_rng(4112026);sel=rng.integers(len(u),size=(10000,len(u)));d=u[sel].mean(1);bs=100*(1-d[:,1]/d[:,0]);rr.append(dict(base=base,method=meth,objects=len(u),exposures=len(x),mean_base=u[:,0].mean(),mean_method=u[:,1].mean(),saved_percent=100*(1-u[:,1].mean()/u[:,0].mean()),lower=np.quantile(bs,.025),upper=np.quantile(bs,.975)))
    pd.DataFrame(rr).to_csv(ROOT/'results'/'camera_cost.csv',index=False)
    print(len(obs),len(x),int(obs.duplicate_reference_query.sum()),x.correct.mean(),int((x.witness_n==0).sum()),pd.DataFrame(rr).round(2).to_string(index=False),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run()
