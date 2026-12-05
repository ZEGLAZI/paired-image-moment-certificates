"""A single-coordinate switch forces that image statistic into every sufficient set."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from proof import contents,Problem,TOL
R=Path(__file__).resolve().parent/'results'

def run(scene):
    ds=contents(R/f'{scene}_numeric.npz');verified=pd.read_csv(R/f'{scene}_verified.csv');records=[]
    for i,r in enumerate(verified.itertuples()):
        P=Problem(ds,i)
        for k in range(9):
            lo=P.z.copy();hi=P.z.copy();lo[k]=P.lo[k];hi[k]=P.hi[k];grid=ds[f'grid{k}']; code=-1; alt=''; margin=np.nan
            if r.upper==0 or P.proves(lo,hi):status='dispensable'
            else:
                z=np.broadcast_to(P.z,(len(grid),9)).copy();z[:,k]=grid
                scores=P.scores(z);diff=P.margins(z).min(1);j=int(diff.argmin());margin=diff[j]
                if margin < -TOL: code=j;alt=ds['ref'][scores[j].argmax()];status='necessary'
                elif k%3==2 and margin>TOL:status='dispensable'
                else:status='open'
            records.append(dict(query=r.query,object=r.object,winner=r.winner,group=k,status=status,code=code,alternate=alt,margin=margin))
    tb=pd.DataFrame(records);tb.to_csv(R/f'{scene}_necessary.csv.gz',index=False);ng=(tb.status=='necessary').groupby(tb['query']).sum();osc=(tb.status=='open').sum()
    print(scene,'images with a forced group',sum(ng>0),'forced groups',ng.sum(),'unresolved entries',osc,flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
