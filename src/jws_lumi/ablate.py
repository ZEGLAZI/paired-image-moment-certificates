"""Repeat the continuous search with only regional covariance and mean constraints."""
import sys
import numpy as np,pandas as pd,torch
from continuous import run_one,ROOT,Classifier,Smooth
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tab=pd.read_csv(ROOT/'work/exposures.csv');sm=Smooth();native=Classifier()
    out=ROOT/'results'/'covariance';out.mkdir(exist_ok=True)
    for obj in sorted(set(tab.object)-{'Bark'})[int(sys.argv[1])::int(sys.argv[2])]:
        rec,examples=run_one(obj,tab,sm,native,methods=('covariance',))
        pd.DataFrame(rec).to_csv(out/f'{obj}_trials.csv',index=False)
        for method,a,b,q in examples:
            np.savez_compressed(out/f'{obj}_{method}.npz',a=a,b=b);pd.DataFrame([q]).to_csv(out/f'{obj}_{method}.csv',index=False)
        print(obj,len(rec),len(examples),flush=True)
