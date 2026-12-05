"""Summarize paired coverage and equal-order benchmark. The specimen is the resampling unit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from compare import SCENES

def interval(a,seed):
    arr=np.asarray(a,dtype=float);rng=np.random.default_rng(seed);pairs=rng.integers(len(arr),size=(20000,len(arr)));return np.quantile(arr[pairs].mean(1),[.025,.975])

def run(root):
    rows=[]
    for i,sc in enumerate(SCENES):
        init=pd.read_csv(root/f'{sc}.csv');audit=pd.read_csv(root/f'{sc}_order.csv.gz');tim=pd.read_csv(root/f'{sc}_time.csv.gz');p=init.quadratic==1
        classical=(init.aff_depth3+init.lp)>0;flip=init.witness_a>=0
        assert np.all(~classical|p) and np.all(~flip|~p) and (classical&flip).sum()==0
        paths=audit.pivot(index=['query','object'],columns='mode',values='cost');g=paths.groupby('object').mean();assert len(audit)==2*len(init) and paths.groupby('object').size().nunique()==1
        med=tim.groupby(['query','object','mode']).total_ms.median().unstack('mode');obj=med.groupby('object').mean();assert med.groupby('object').size().nunique()==1
        dt=obj.affine_tight-obj.cone;lt,ht=interval(dt,20261204+i);dc=g.affine_tight-g.cone;lc,hc=interval(dc,20510102+i)
        rows.append(dict(scene=sc,images=len(init),quadratic_initial_stops=sum(p),affine_stops=init.aff_depth0.sum(),affine_or_lp_stops=sum((init.aff_depth0+init.lp)>0),affine_subdivision_stops=init.aff_depth3.sum(),affine_subdivision_or_lp_stops=sum(classical),quadratic_only_stops=sum(p&~classical),all_quadratic_flips=sum(~p),discrete_vertex_control_flips=sum(flip),initial_verdicts_quad_only=sum(~(classical|flip)),affine_mean_cost=g.affine_tight.mean(),quad_mean_cost=g.cone.mean(),saved_cost=dc.mean(),saved_cost_lower=lc,saved_cost_upper=hc,timed_images=len(med),timed_objects=len(obj),affine_ms=obj.affine_tight.mean(),quadratic_ms=obj.cone.mean(),saved_ms=dt.mean(),saved_ms_lower=lt,saved_ms_upper=ht))
    s=pd.DataFrame(rows);s.to_csv(root/'summary.csv',index=False); print(s[['scene','images','quadratic_initial_stops','affine_subdivision_or_lp_stops','saved_cost','saved_cost_lower','saved_cost_upper','timed_images','affine_ms','quadratic_ms','saved_ms','saved_ms_lower','saved_ms_upper']].round(3).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path,nargs='?',default=Path(__file__).resolve().parent/'results');arg=p.parse_args();run(arg.out)
