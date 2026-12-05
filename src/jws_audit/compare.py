"""Post-hoc reviewer control on the initial JWS decision, using the original compiled bounds."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

SCENES=('Igneous','Drexel','Meta','COIL')
BITS=((np.arange(512)[:,None]>>np.arange(9))&1).astype(float)
TOL=1e-8

def bind(root,out):
    src=root/'decision.cpp'; so=out/'decision.so'
    if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fPIC','-shared',str(src),'-Wl,-l:liblapack.so.3','-o',str(so)],check=True)
    arr=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'); flag=ctypes.POINTER(ctypes.c_int)
    cmp=ctypes.CDLL(str(so.resolve())).checkClass
    cmp.argtypes=[ctypes.c_int,arr,arr,ctypes.c_double,arr,arr,arr,arr,arr,ctypes.c_int,flag,flag,arr]; cmp.restype=ctypes.c_int
    return cmp

def run(scene,root,out,cmp):
    with np.load(root/'results'/f'{scene}_numeric.npz') as npz:d={k:npz[k] for k in npz.files}
    U,A,prior,lo,hi=[np.ascontiguousarray(d[k]) for k in ('U','A','prior','lo','hi')]
    dim=len(prior); assert U.shape==(dim,9); points=np.where(BITS,hi,lo)
    anchor=np.array([cs[np.argmin(abs(cs-mid))] for mid,cs in zip((lo+hi)/2,[d[f'codes{k}'] for k in range(9)])]);points=np.vstack((anchor,points)); pp=points@U.T;znorm=(points*points).sum(1)
    first=pd.read_csv(root/'results'/f'{scene}_first.csv').set_index('query');lp=pd.read_csv(root/'results'/f'{scene}_lifted.csv').set_index('query')
    aff=pd.read_csv(root/'results'/f'{scene}_paths.csv.gz').query("method=='affine_tight'").set_index('query'); records=[]
    for i,name in enumerate(d['query']):
        h,v,n2=d['h'][i],d['v'][i],d['norm2'][i];states={}; divisions={}
        def test(l,u,mode=2):
            state=ctypes.c_int();rival=ctypes.c_int(-1);z=np.empty(9); y=cmp(dim,h,v,n2,U,A,prior,l,u,mode,ctypes.byref(state),ctypes.byref(rival),z);return y,state.value
        target,rootstate=test(lo,hi); states[(0,0)]=(target,rootstate)
        qlabel,qs=test(lo,hi,3);assert qs==first.at[name,'status'] and ((rootstate==1)==(aff.at[name,'cost']==0)); assert d['ref'][qlabel]==first.at[name,'center']
        if qs==1:assert d['ref'][qlabel]==first.at[name,'full']
        w1=w2=-1
        if rootstate!=1:
            sims=h+(v+pp)/np.sqrt(n2+znorm[:,None]);scores=(sims*(8+sims)/39)@A+prior
            labels=scores.argmax(1);top=np.partition(scores,-2,axis=1)[:,-2:];strict=np.flatnonzero(top[:,1]-top[:,0]>TOL)
            if len(strict):
                j=int(strict[0]); rivals=strict[labels[strict]!=labels[j]]
                if len(rivals): w1,w2=j,int(rivals[0]);assert qs==2
        def prove(l,u,level,address,budget):
            key=level,address
            if key not in states:states[key]=test(l,u)
            y,state=states[key]
            if state==1:return y==target
            if level==budget or y!=target:return False
            if key not in divisions:
                m=(l+u)/2;r=np.sqrt(n2+m@m);p=v+U@m;s=h+p/r;f=(s*(8+s)/39)@A+prior;f[target]=-np.inf;rival=f.argmax();ds=(A[:,target]-A[:,rival])*(8+2*s);grad=U.T@ds/r-(p@ds)*m/r**3
                k=int(np.argmax((u-l)*np.abs(grad)));a=u.copy();b=l.copy();a[k]=b[k]=m[k];divisions[key]=(a,b)
            a,b=divisions[key]
            return prove(l,a,level+1,2*address,budget) and prove(b,u,level+1,2*address+1,budget)
        proofs=[]
        for depth in (0,1,2,3):
            positive=(w1<0 and prove(lo,hi,0,0,depth));assert not positive or qs==1;proofs.append(int(positive))
        assert proofs==sorted(proofs)
        records.append(dict(query=name,object=first.at[name,'object'],quadratic=qs,lp=int(lp.at[name,'lp_certified']),**{f'aff_depth{k}':q for k,q in enumerate(proofs)},witness_a=w1,witness_b=w2))
    outdf=pd.DataFrame(records);outdf.to_csv(out/f'{scene}.csv',index=False)
    print(scene,len(outdf),'quad',sum(outdf.quadratic==1), 'affine depths',outdf[[f'aff_depth{k}' for k in range(4)]].sum().tolist(),'unionLP+aff depths',[sum((outdf.lp+outdf[f'aff_depth{k}'])>0) for k in range(4)],'finite-coordinate flips',sum(outdf.witness_a>=0),'quadratic flips',sum(outdf.quadratic==2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jws',type=Path,help='directory holding decision.cpp and results/ in the JWS reproducibility archive');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results');args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True);fn=bind(args.jws,args.out)
    for scene in SCENES:run(scene,args.jws,args.out,fn)
