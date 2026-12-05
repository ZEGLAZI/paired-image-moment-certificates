"""Interleaved single-core timings on five original non-reference exposures per material."""
import hashlib,os,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from threadpoolctl import threadpool_limits
from vision import ROOT,JWS,Lighting,Classifier
from live import Engine

@torch.inference_mode()
def run():
    cl=Classifier();engine=Engine(cl.m);data=pd.read_csv(ROOT/'work/exposures.csv');man=[];w=ROOT/'work'/'clock_png';w.mkdir(exist_ok=True)
    for obj,grp in data[(data.object!='Bark')&(data.target!='main')].groupby('object'):
        fs=grp.assign(rank=grp.source.map(lambda q:hashlib.sha256(('JWS-clock-0412|'+q).encode()).hexdigest())).sort_values('rank').iloc[:5]
        for r in fs.itertuples():
            li=Lighting(data[(data.object==obj)&(data.angle==r.angle)],ROOT/'work/sources');img=li.render(r.target,r.target,0,8);key=Path(r.member).stem
            Image.fromarray(img).save(w/(key+'.png'));man.append(dict(key=key,object=obj,angle=r.angle,lamp=r.target,sha256=r.sha256))
    modes=['direct','all','affine_tight','cone','gradient','witness'];rng=np.random.default_rng(41123);records=[]
    for mode in modes:engine.decide(w/(man[0]['key']+'.png'),mode)
    for ix in rng.permutation(len(man)):
        q=man[ix];p=w/(q['key']+'.png');label=None
        for rep in range(5):
            for mode in rng.permutation(modes):
                pred,units,_,ms,_=engine.decide(p,mode)
                if label is None:label=pred
                assert label==pred
                records.append(dict(**q,rep=rep,method=mode,winner=cl.refs[pred],units=units,ms=ms))
    samples=pd.DataFrame(records);samples.to_csv(ROOT/'results'/'camera_clock.csv.gz',index=False)
    rr=[];obs=samples.pivot(index=['object','key','rep'],columns='method',values='ms');seeds=np.random.default_rng(41125);sel=seeds.integers(19,size=(10000,19))
    for base,meth in [('affine_tight','cone'),('gradient','witness'),('direct','witness'),('all','witness'),('direct','gradient'),('all','gradient')]:
        u=(obs[base]-obs[meth]).groupby(['object','key']).median().groupby('object').mean();assert len(u)==19
        bs=u.to_numpy()[sel].mean(axis=1)
        rr.append(dict(base=base,method=meth,objects=19,images=len(man),paired_repeats=5,saved_ms=u.mean(),lower_ms=np.quantile(bs,.025),upper_ms=np.quantile(bs,.975),median_base_ms=obs[base].median(),median_method_ms=obs[meth].median()))
    r=pd.DataFrame(rr);r.to_csv(ROOT/'results'/'camera_clock_summary.csv',index=False);print(r.round(3).to_string(index=False),flush=True)
if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(1):run()
