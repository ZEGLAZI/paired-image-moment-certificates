"""Post-hoc sensitivity: the single retained RGB pair per confirmed specimen, no re-search."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from kth import LAB, OUT, gallery
from smooth import Smooth
from certificate import EPS_H, EPS_F, TOL, robust_margin
from verify_kth import independently_replay, verify_bounds

@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    results=[]; rng=np.random.default_rng(411205)
    for name, cl, folder, n in [('Drexel',Smooth(),LAB/'results'/'continuous',19),('KTH',gallery(True),OUT,11)]:
        for path in sorted(folder.glob('*_projected.npz')):
            if path.name.startswith('Bark_'): continue
            row=pd.read_csv(path.with_suffix('.csv')).iloc[0]; k=int(row.target)
            with np.load(path) as arrays:
                a,b=[independently_replay(cl,arrays[c],rng) for c in ('a','b')]
            verify_bounds(cl,a,b,row,rng)
            h=(a.h+b.h)/2; f=(a.f+b.f)/2; z=(a.z+b.z)/2
            dh=np.max(np.abs(a.h-b.h)); dx=np.linalg.norm(np.r_[a.f-b.f,np.delete(a.z-b.z,k)])
            for scale in (.1,.5,1,2,10):
                lower=[]
                for frame in (a,b):
                    branch=z.copy(); branch[k]=frame.z[k]
                    lower.append(robust_margin(cl,h,f,branch,frame.w,scale*EPS_H,scale*EPS_F))
                common=dh<=2*scale*EPS_H and dx<=2*scale*EPS_F
                results.append(dict(collection=name,panel=n,specimen=row['object'],scale=scale,common=int(common),min_lower=min(lower),certified=int(common and min(lower)>TOL)))
    ans=pd.DataFrame(results);ans.to_csv(OUT/'retained_sensitivity.csv',index=False)
    print(ans.groupby(['collection','scale']).agg({'common':'sum','certified':'sum'}))

if __name__=='__main__':main()
