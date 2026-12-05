"""Paired CPU timing from real PNGs and a checked count of actually whitened RGB vectors."""
import hashlib,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from dataset import ROOT,R,W
from features import CKEYS,LKEYS,source,cells,ImageBlocks,build_transform,pixels,stage,transformed
from dev import load
from native import Native
from acquire import recognize,cost,FIXED as MODES
from shape_gate import SHAPE,FIXED
from model import unit
clock=time.perf_counter_ns

def scatter(im,scale,level):
    a=im.re[scale];b,c,o,h,w=a.shape
    x=cells(a.reshape(b,c*o,h,w),level).reshape(b*level**2,-1,c,o).permute(0,1,3,2).reshape(b*level**2,-1,3)
    x=x-x.mean(1,keepdim=True)
    cov=source.safe_spd(torch.einsum('bnd,bne->bde',x,x)/max(1,x.shape[1]-1))
    scale0=torch.linalg.det(cov).clamp_min(1e-12)**(1/6)
    normal=source.safe_spd(cov/(scale0[:,None,None]**2))
    arr=torch.cat([source.vech(source.spd_logm(normal)),torch.log(scale0)[:,None]],1)
    raw=transformed(arr.to(torch.float16).numpy(),3).mean(0)
    return raw,(x,cov)
def shape(pair):
    x,cov=pair
    inv=torch.linalg.inv(cov)
    q=torch.einsum('bnd,bde,bne->bn',x,inv,x).clamp_min(1e-8)
    ratio=q.square().mean(1)/q.mean(1).square().clamp_min(1e-8)
    j=(ratio[:,None]-source.MG_RATIO[None,:]).abs().argmin(1)
    return float(source.MG_BETA_GRID[j].log().to(torch.float16).numpy().astype(float).mean())
class Engine:
    def __init__(self,m):
        self.m=m;self.g=Native(m);self.tf=build_transform()
    def decide(self,path,mode):
        start=clock();im=ImageBlocks(pixels(path),self.tf)
        e,p=self.m.rings(*im.rings_grid());angular=self.m.angular(e[0],self.m.angles(p[0]))
        lum=[self.m.pooled(k,stage(im,k)[0]) for k in LKEYS]
        if mode=='direct':
            mapping=dict(zip(LKEYS,lum))
            for k in CKEYS:mapping[k]=self.m.pooled(k,stage(im,k)[0])
            who,_=self.m.classify(angular,mapping)
            return who,63,63,(clock()-start)/1e6,np.nan
        fixed=[];cache=[]
        for k in CKEYS:
            z,aux=scatter(im,int(k[1]),int(k[2]));mu,sd=self.m.stats[k]
            fixed.extend(np.clip((z-mu[:7])/sd[:7],-12,12));cache.append(aux)
        h,v,n2=self.g.inputs(angular,np.concatenate(lum),np.array(fixed))
        bstart=clock();reads=[];total_vectors=0
        def read(j):
            nonlocal total_vectors
            reads.append(j);x,_=cache[j];total_vectors+=x.shape[0]*x.shape[1]
            k=CKEYS[j];mu,sd=self.m.stats[k]
            return np.clip((shape(cache[j])-mu[7])/sd[7],-12,12)
        if mode=='all':
            who=int(self.g.full(h,v,n2,np.asarray([read(j) for j in range(9)])).argmax())
        else:
            who,trace,_=recognize(self.g,h,v,n2,read,mode);assert reads==trace
        end=clock();cw,cells_n=cost(reads)
        assert total_vectors==cw*6*im.re[2].shape[-1]*im.re[2].shape[-2]
        return who,cw,cells_n,(end-start)/1e6,(end-bstart)/1e6

def sample(d,scene):
    def rank(x):return hashlib.sha256(('JWS-CVIU-0412|'+str(x)).encode()).hexdigest()
    d=d[d.role=='query'].copy();objs=sorted(d.object.unique(),key=rank)[:40];d=d[d.object.isin(objs)].copy()
    if scene.startswith('Sed'):
        d['hash']=d.name.map(rank);d=d.sort_values('hash').groupby('object').head(1)
    return d.sort_values('name').reset_index(drop=True)
@torch.inference_mode()
def run(scene):
    while not (R/f'{scene}_paths.csv.gz').exists():time.sleep(2)
    d,n,raw,m=load(scene);g=Engine(m);qs=sample(d,scene);ids=d.object.iloc[:n].to_numpy()
    expected=pd.read_csv(R/f'{scene}_first.csv').set_index('query')
    trajectories=pd.read_csv(R/f'{scene}_paths.csv.gz').set_index(['query','method'])
    modes=['direct','all','tangent','affine_tight','cone','cheap','gradient','witness']
    thedir=W/f'timing_{scene}';thedir.mkdir(exist_ok=True)
    for k in modes:g.decide(ROOT/qs.iloc[0].file,k)
    rng=np.random.default_rng(41162026)
    for j in rng.permutation(len(qs)):
        q=qs.iloc[j];file=thedir/(q['name']+'.csv')
        if file.exists():continue
        obs=[];order=np.random.default_rng(837302+j)
        for rep in range(3):
            for mode in order.permutation(modes):
                pred,cw,cells_n,total,tail=g.decide(ROOT/q.file,mode)
                assert ids[pred]==expected.loc[q['name'],'full'],(scene,q['name'],mode,ids[pred],expected.loc[q['name'],'full'])
                if mode not in ('direct','all'):assert cw==trajectories.loc[(q['name'],mode),'cost'],(scene,q['name'],mode,cw)
                obs.append((q['name'],q.object,rep,mode,ids[pred],cw,cells_n,total,tail))
        tmp=file.with_suffix('.partial')
        pd.DataFrame(obs,columns=['query','object','rep','mode','winner','cost','cells','total_ms','tail_ms']).to_csv(tmp,index=False);tmp.replace(file)
    out=pd.concat([pd.read_csv(thedir/(key+'.csv')) for key in qs.name]);out.to_csv(R/f'{scene}_timing.csv.gz',index=False)
    print(scene,len(qs),out.groupby(['query','mode']).total_ms.median().groupby('mode').mean().round(2).to_dict(),flush=True)
if __name__=='__main__':
    cpu=int(os.environ.get('JWS_TIMING_CPU',max(os.sched_getaffinity(0))))
    os.sched_setaffinity(0,{cpu});torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        for s in sys.argv[1:]:run(s)
