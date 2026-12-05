"""Stress-test theoretical counterexamples using values actually observed in gallery images."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from proof import contents,Problem,TOL
R=Path(__file__).resolve().parent/'results'

def run(scene):
    ds=contents(R/f'{scene}_numeric.npz');raw=contents(R/f'{scene}_blocks.npz');n=len(ds['ref']); observed=[]
    for scale in range(3):
        a=np.stack([raw[f'C{scale}{l}'][:n] for l in (4,2,1)],axis=1); mu=a.mean((0,1))[7];sd=max(a.std((0,1))[7],1e-4);observed.append(np.clip((a[:,:,7]-mu)/sd,-12,12))
    observed=np.column_stack(observed);cases=[];singles=[]
    for i,name in enumerate(ds['query']):
        P=Problem(ds,i);target=ds['ref'][P.target];m=P.margins(observed).min(1);j=int(m.argmin());switch=m[j]<-TOL
        cases.append(dict(query=name,winner=target,switch=int(switch),donor=ds['ref'][j],alternate=ds['ref'][P.scores(observed[j])[0].argmax()],margin=m[j]))
        for k in range(9):
            z=np.tile(P.z,(n,1));z[:,k]=observed[:,k];mar=P.margins(z).min(1);j=int(mar.argmin());flip=mar[j]<-TOL
            singles.append(dict(query=name,group=k,winner=target,switch=int(flip),donor=ds['ref'][j],alternate=ds['ref'][P.scores(z[j])[0].argmax()],parameter=observed[j,k],margin=mar[j]))
    t=pd.DataFrame(cases);f=pd.DataFrame(singles);t.to_csv(R/f'{scene}_donors.csv',index=False);f.to_csv(R/f'{scene}_donor_groups.csv.gz',index=False);print(scene,'full actual donor',t.switch.sum(),'single real value',f.groupby('query').switch.max().sum(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
