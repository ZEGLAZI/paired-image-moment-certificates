"""Per-gallery decisions, instancewise optimality and paired specimen-bootstrap intervals."""
from pathlib import Path
import numpy as np,pandas as pd
from verify import R,SCENES

def run():
    summaries=[];methods=[];timing=[];paired=[]
    for i,scene in enumerate(SCENES):
        f=pd.read_csv(R/f'{scene}_first.csv'); opt=pd.read_csv(R/f'{scene}_verified.csv').set_index('query'); p=pd.read_csv(R/f'{scene}_paths.csv.gz');t=pd.read_csv(R/f'{scene}_timing.csv.gz')
        med=t.groupby(['query','object','mode']).total_ms.median().unstack('mode');obj=med.groupby('object').mean();assert med.groupby('object').size().nunique()==1
        rng=np.random.default_rng(41162026+i); idx=rng.integers(len(obj),size=(20000,len(obj))); tests=[('direct','witness'),('all','witness'),('affine_tight','witness'),('gradient','witness'),('direct','gradient'),('affine_tight','gradient'),('direct','cone'),('affine_tight','cone')]
        for a,b in tests:
            diff=obj[a]-obj[b];samples=diff.to_numpy()[idx].mean(1);lo,hi=np.percentile(samples,[2.5,97.5]);paired.append(dict(scene=scene,base=a,method=b,specimens=len(obj),views=len(med),saved_ms=diff.mean(),lo=lo,hi=hi,saved_percent=100*(1-obj[b].mean()/obj[a].mean())))
        for k,series in med.items():timing.append(dict(scene=scene,method=k,n=len(series),objects=len(obj),ms=series.mean()))
        for k,g in p.groupby('method'):
            costs=opt.loc[g['query'],'upper'].to_numpy();assert np.all(costs==opt.loc[g['query'],'lower']);gap=g.cost.to_numpy()-costs;assert np.all(gap>=0)
            methods.append(dict(scene=scene,method=k,cost=g.cost.mean(),cells=g.cells.mean(),saved_pct=100*(1-g.cost.mean()/63),optimal=sum(gap==0),mean_excess=gap.mean(),immediate=sum(g.cost==0),n=len(g)))
        summaries.append(dict(scene=scene,objects=f.object.nunique(),n=len(f),correct=sum(f.full==f.object),neutral_changes=sum(f.full!=f.neutral),safe=(f.status==1).sum(),counter=(f.status==2).sum(),verified=len(opt),proved_min=opt.upper.mean(),proved_median=opt.upper.median(),witnesses=opt.witnesses.sum(),maxcost=opt.upper.max()))
    for name,x in [('summary',summaries),('method_comparison',methods),('timings',timing),('paired_time',paired)]:pd.DataFrame(x).to_csv(R/(name+'.csv'),index=False)
if __name__=='__main__':run()
