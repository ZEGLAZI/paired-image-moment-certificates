"""Test photographed endpoints and boundary crossings along nonnegative lighting mixtures."""
import hashlib,itertools,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from vision import ROOT,JWS,Lighting,Classifier
from certificate import check

def cases(obj):
    raw=pd.read_csv(ROOT/'work/exposures.csv');cl=Classifier();summary=[];endpoint=[];boundary=[];saved=ROOT/'work/natural_pairs';saved.mkdir(exist_ok=True)
    for angle in (15,30,45,60,75,90):
        light=Lighting(raw[(raw.object==obj)&(raw.angle==angle)],ROOT/'work/sources');cache={k:cl.run(light.render(k,k,0)) for k in light.names}; pairs=list(itertools.combinations(light.names,2));starts=[]
        for a,b in pairs:
            fa,fb=cache[a],cache[b];r=check(fa,fb,cl);endpoint.append(dict(object=obj,angle=angle,a=a,b=b,labela=cl.refs[fa.w],labelb=cl.refs[fb.w],**r));
            if fa.w!=fb.w:starts.append((a,b))
        starts.sort(key=lambda q:hashlib.sha256(f'{obj}|{angle}|{q[0]}|{q[1]}'.encode()).digest())
        for j,(a,b) in enumerate(starts[:8]):
            l,u=0.,1.;left,right=cache[a],cache[b]
            for _ in range(22):
                t=(l+u)/2;mid=cl.run(light.render(a,b,t))
                if mid.w==left.w:l=t;left=mid
                else:u=t;right=mid
            r=check(left,right,cl);boundary.append(dict(object=obj,angle=angle,a=a,b=b,t0=l,t1=u,labela=cl.refs[left.w],labelb=cl.refs[right.w],**r))
            if r['exact'] or r['primary']:
                from PIL import Image
                for suffix,t in [('a',l),('b',u)]:Image.fromarray(light.render(a,b,t)).save(saved/f'{obj}_{angle}_{j}_{suffix}.png')
        summary.append(dict(object=obj,angle=angle,start_label=cl.refs[cache['main'].w],lights=len(cache),crossing_pairs=len(starts),searched=min(len(starts),8)))
    dest=ROOT/'results'/'natural';dest.mkdir(exist_ok=True)
    for nm,rec in [('endpoints',endpoint),('boundaries',boundary),('poses',summary)]:pd.DataFrame(rec).to_csv(dest/f'{obj}_{nm}.csv',index=False)
    print(obj,len(endpoint),len(boundary),'ext',sum(x['exact'] for x in endpoint),'paired',sum(x['primary'] for x in endpoint),'mix strict/primary',sum(x['exact'] for x in boundary),sum(x['primary'] for x in boundary),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);tab=pd.read_csv(ROOT/'work/exposures.csv');objs=sorted(set(tab.object)-{'Bark'});idx=int(sys.argv[1]);total=int(sys.argv[2]);
    for name in objs[idx::total]:cases(name)
