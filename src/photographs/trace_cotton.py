"""Export both interval margin bounds on every accepted JWS subinterval."""
from fractions import Fraction
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from camera import JWS
from enclose import Real,vec,certify_segment


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);d=p.parse_args().study
    pos=pd.read_csv(d/'summary/positive_targets.csv').query("model=='JWS'");records=[]
    for r in pos.itertuples():
        tag=r.panel+'_'+r.specimen
        with np.load(d/'models/image_galleries.npz') as f:model=Real(JWS(f,r.panel))
        with np.load(d/'frames'/(tag+'.npz')) as f:
            h=[vec(f['h'][i]) for i in (r.a,r.b)];x=[vec(f['x'][i]) for i in (r.a,r.b)];wins=[int(f['w'][i]) for i in (r.a,r.b)]
        leaves=[];state,n,lb=certify_segment(model,*h,*x,63+r.target,wins,trace=leaves)
        assert state=='yes' and n==r.leaves and np.isclose(lb,r.segment_bound,rtol=1e-12,atol=0)
        intervals=sorted((Fraction(q['index'],2**q['depth']),Fraction(q['index']+1,2**q['depth'])) for q in leaves)
        assert intervals[0][0]==0 and intervals[-1][1]==1 and all(b==c for (_,b),(c,_) in zip(intervals,intervals[1:]))
        for q in leaves:records.append(dict(panel=r.panel,specimen=r.specimen,a=r.a,b=r.b,target=r.target,**q))
    pd.DataFrame(records).to_csv(d/'summary/interval_leaves.csv',index=False);print(len(records),'closed dyadic subintervals, no gaps')

if __name__=='__main__':main()
