"""Resolve rare open minimum-cost masks by splitting the feasible set; record replayable trees."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from proof import BITS,COST,CELLS,Problem,contents,TOL
R=Path(__file__).resolve().parent/'results'

def solve(prob,mask,data):
    lo,hi=prob.box(mask); grids=[data[f'grid{k}'] for k in range(9)]; stack=[(lo,hi,'')]; splits={}; nodes=0
    while stack and nodes<12000:
        l,u,address=stack.pop();nodes+=1
        mid=(u+l)/2
        # Midpoint comes from the current branch; snap each missing coordinate to an attainable marginal.
        indices=np.array([-1 if BITS[mask,k] else np.abs(grids[k]-mid[k]).argmin() for k in range(9)])
        candidate=np.array([prob.z[k] if idx<0 else grids[k][idx] for k,idx in enumerate(indices)])
        if prob.margins(candidate).min() < -TOL:return 'witness',indices.tolist(),nodes
        if prob.proves(l,u):continue
        active=np.flatnonzero(l<u)
        if not len(active):return 'open',None,nodes
        # Split the widest interval with high local sensitivity against the nearest rival.
        scores=prob.scores(mid)[0];scores[prob.target]=-np.inf; j=scores.argmax();D=prob.A[:,prob.target]-prob.A[:,j]
        rad=np.sqrt(prob.n2+mid@mid); numerator=prob.v+prob.U@mid
        slope=D*(8+2*(prob.h+numerator/rad)); sens=np.abs(prob.U.T@slope/rad-(numerator@slope)*mid/rad**3)
        k=int(active[np.argmax((sens[active]+1e-4)*(u-l)[active])]);v=mid[k]
        if CELLS[k]==1:
            vals=np.unique(data[f'codes{k}']); vals=vals[(vals>=l[k])&(vals<=u[k])]; n=len(vals)
            if n==1:
                left=l.copy(); right=u.copy();left[k]=right[k]=vals[0]; splits[address]=[k,float(vals[0]),None];stack.append((left,right,address+'0'));continue
            if n==0:raise ValueError('empty discrete branch')
            lt,rt=vals[n//2-1:n//2+1]
        else:lt=rt=v
        lft=u.copy();lft[k]=lt; rgt=l.copy();rgt[k]=rt
        splits[address]=[k,float(lt),float(rt)]
        stack.extend([(rgt,u,address+'1'),(l,lft,address+'0')])
    return ('sufficient',splits,nodes) if not stack else ('open',None,nodes)

def run(scene):
    d=contents(R/f'{scene}_numeric.npz'); evidence=contents(R/f'{scene}_lower_witnesses.npz'); tab=pd.read_csv(R/f'{scene}_minimum.csv'); extra={}
    for i,row in tab[tab.upper!=tab.lower].iterrows():
        prob=Problem(d,i); done=set(evidence['mask'][evidence['query']==i]); candidates=sorted((int(m) for m in np.flatnonzero(COST<row.upper) if m not in done),key=lambda m:(COST[m],m)); attempts={}; upper=int(row.upper)
        for m in candidates:
            if COST[m]>=upper:break
            status,item,n=solve(prob,m,d);print(scene,i,m,COST[m],status,n,flush=True)
            attempts[str(m)]={'status':status,'evidence':item};
            if status=='sufficient':upper=int(COST[m])
        extra[str(i)]=attempts
    (R/f'{scene}_refinement.json').write_text(json.dumps(extra,separators=(',',':')))
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
