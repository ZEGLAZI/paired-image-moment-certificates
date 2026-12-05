"""Check the two reported acquisition orders on each saved native camera observation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from minima import ROOT, Gallery, Query, InconclusiveBound, BITS, COST, CELLS, load_np, require, min_lower, GUARD


def certify(q,mask,data):
    low=np.where(BITS[mask],q.z,data['lo'])
    high=np.where(BITS[mask],q.z,data['hi'])
    try:
        bounds=q.score_bounds(low,high)
        if all(v>GUARD for v in bounds):
            return min_lower(bounds),'box'
    except InconclusiveBound:
        pass
    left=np.flatnonzero(low!=high)
    require(len(left)==1 and CELLS[left[0]]==1,f"terminal mask unresolved at {q.i}, mask {mask}")
    k=int(left[0])
    fixed=low.copy()
    lower=float('inf')
    for value in np.unique(data[f'codes{k}']):
        fixed[k]=value
        m=[v for j,v in enumerate(q.full(fixed)) if j!=q.w]
        require(all(v>GUARD for v in m),"discrete terminal code unresolved")
        lower=min(lower,min_lower(m))
    return lower,'codes'


def run(scene,inputs,out):
    d=load_np(inputs/f'camera_{scene}.npz')
    require(((d['beta']>=d['lo'])&(d['beta']<=d['hi'])).all(),"camera shape outside frozen marginal support")
    g=Gallery.__new__(Gallery)
    g.data=d
    g.parameters(d)
    g.colour_inputs(d['F'],d['f'])
    if scene=='Drexel':
        tab=pd.concat([pd.read_csv(p) for p in (ROOT/'jws_lumi/results/use').glob('*.csv')])
        tab=tab[tab.lamp!='main'].copy()
        tab['key']=tab.object+'|'+tab.angle.astype(str)+'|'+tab.lamp
    else:
        tab=pd.concat([pd.read_csv(p) for p in (ROOT/'external/results').glob('*_observed.csv')])
        tab['key']=tab.specimen+'__'+tab.scale.astype(str)+'_'+tab.light.astype(str)
    tab=tab.set_index('key')
    require(len(tab)==len(set(d['query']))==len(d['query'])==(1113 if scene=='Drexel' else 1584),"camera frame counts")
    rows=[]
    for i,name in enumerate(d['query']):
        q=Query(g,i,int(d['winner'][i]))
        ref=tab.loc[name]
        require(d['ref'][q.w]==ref.winner,"archived winner mismatch")
        observed=q.observed_margins()
        cache={}
        for mask,mode in zip(d['mask'][i],('witness','gradient')):
            require(isinstance(mask,(int,np.integer)) and 0<=mask<512 and COST[mask]==ref[mode],"archived terminal cost mismatch")
            if mask not in cache:
                q.stats.clear()
                q.quadratic_identity_upper=0.
                lower,kind=certify(q,int(mask),d)
                cache[mask]=lower,kind,q.stats['quadratic_identity_checks'],q.quadratic_identity_upper
            lower,kind,checks,error=cache[mask]
            rows.append(dict(collection=scene,query=name,winner=ref.winner,method=mode,mask=mask,cost=COST[mask],
                             bound=kind,positive_lower=lower,observed_lower=min_lower(observed),
                             full_identity_upper=q.full_identity_upper,
                             quadratic_identity_checks=checks,quadratic_identity_upper=error))
    pd.DataFrame(rows).to_csv(out/f'camera_{scene}.csv',index=False)
    print(scene,len(d['query']),len(rows),'terminal masks checked',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes',nargs='*')
    parser.add_argument('--inputs',type=Path,default=Path(__file__).resolve().parent/'inputs')
    parser.add_argument('--out',type=Path,default=Path('reproduced'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for scene in args.scenes or ('Drexel','KTH'):
        require(scene in ('Drexel','KTH'),"unknown camera gallery")
        run(scene,args.inputs,args.out)
