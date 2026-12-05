"""Isolate the stopping certificate. Keep the same gradient ordering, measurements and gallery."""
import argparse
import os
import sys
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('jws',type=Path);parser.add_argument('scene',choices=['Igneous','Drexel','Meta','COIL']);parser.add_argument('--cpu',type=int,required=True);parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results');arg=parser.parse_args()
os.sched_setaffinity(0,{arg.cpu});sys.path.insert(0,str(arg.jws.resolve()))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from acquire import recognize,cost
from live import Engine,sample
from dev import load
from native import Native
from proof import contents

class FrozenOrderGate(Native):
    def check(self,h,v,norm2,lo,hi,mode):
        assert mode=='cone'
        return super().check(h,v,norm2,lo,hi,self.bound)

@torch.inference_mode()
def run():
    scene=arg.scene;src=arg.jws/'results';arg.out.mkdir(exist_ok=True,parents=True)
    images,nref,_,model=load(scene);engine=Engine(model);engine.g=FrozenOrderGate(model)
    numeric=contents(src/f'{scene}_numeric.npz');refs=numeric['ref'];modes=('affine_tight','cone');records=[];ids=numeric['query']
    original=pd.read_csv(src/f'{scene}_paths.csv.gz',dtype={'trace':str},keep_default_na=False).query("method=='gradient'").set_index('query')
    minima=pd.read_csv(src/f'{scene}_verified.csv').set_index('query');expected={}
    for i,name in enumerate(ids):
        paths=[]
        for mode in modes:
            engine.g.bound=mode;reads=[]
            def read(k):reads.append(k);return numeric['beta'][i,k]
            who,trace,_=recognize(engine.g,numeric['h'][i],numeric['v'][i],numeric['norm2'][i],read,'gradient');cw,_=cost(trace);query_truth=original.loc[name]
            assert trace==reads and refs[who]==query_truth.winner and cw>=minima.at[name,'lower']
            if mode=='cone':assert cw==query_truth.cost and '.'.join(map(str,trace))==query_truth.trace
            paths.append(trace);expected[name,mode]=cw;records.append(dict(query=name,object=query_truth.object,mode=mode,cost=cw,trace='.'.join(map(str,trace)),winner=refs[who],minimum=minima.at[name,'lower']))
        common=min(map(len,paths));assert paths[0][:common]==paths[1][:common]
    pathdf=pd.DataFrame(records);pathdf.to_csv(arg.out/f'{scene}_order.csv.gz',index=False); print(scene,'equal-order mean physical cost',pathdf.groupby('mode').cost.mean().round(4).to_dict(),flush=True)
    panels=sample(images,scene);rng=np.random.default_rng(20261204);rows=[]
    for mode in modes:
        engine.g.bound=mode;engine.decide(arg.jws/panels.iloc[0].file,'gradient')
    for j in rng.permutation(len(panels)):
        r=panels.iloc[j];name=r['name']
        for rep in range(3):
            for choice in rng.permutation(2):
                mode=modes[choice];engine.g.bound=mode;pred,cw,_,tt,tail=engine.decide(arg.jws/r.file,'gradient')
                assert refs[pred]==original.at[name,'winner'] and cw==expected[name,mode]
                rows.append(dict(query=name,object=r.object,rep=rep,mode=mode,cost=cw,winner=refs[pred],total_ms=tt,tail_ms=tail))
    t=pd.DataFrame(rows);t.to_csv(arg.out/f'{scene}_time.csv.gz',index=False);print(scene,'timed',len(panels),'queries;',t.groupby(['query','mode']).total_ms.median().groupby('mode').mean().round(3).to_dict(),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):run()
