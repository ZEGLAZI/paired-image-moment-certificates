import sys,time,json
import numpy as np,pandas as pd
from dataset import R
from dev import load,rows
from native import Native
from acquire import *
from shape_gate import SHAPE,FIXED as SCAT,CKEYS,LKEYS
from cone import oracle

def run(scene):
    while not (R/f'{scene}_blocks.npz').exists():time.sleep(2)
    d,n,raw,m=load(scene);g=Native(m);tab=[];first=[];ws=[];ids=d.object.iloc[:n].to_numpy()
    for j,(ang,blocks) in enumerate(rows(raw,m,n)):
        z=np.concatenate([blocks[k] for k in CKEYS]);beta=z[SHAPE]
        h,v,n2=g.inputs(ang,np.concatenate([blocks[k] for k in LKEYS]),z[SCAT])
        exact,score=m.classify(ang,blocks);q=d.iloc[n+j]
        i,ss,rv,ww=g.check(h,v,n2,g.low,g.high,'cone')
        if ss==2:
            a=g.full(h,v,n2,ww);assert a[rv]>a[i]+TOL and np.all(ww>=g.low-1e-9) and np.all(ww<=g.high+1e-9)
            ws.append(dict(query=q['name'],center=ids[i],rival=ids[rv],alternate=ids[a.argmax()],parameters=ww.tolist()))
        elif ss==1:assert i==exact
        first.append(dict(query=q['name'],object=q.object,full=ids[exact],center=ids[i],status=ss,
                          neutral=ids[g.full(h,v,n2,np.clip(np.zeros(9),g.low,g.high)).argmax()]))
        for mode in FIXED+ACTIVE:
            calls=[]
            def read(k):
                calls.append(k);return beta[k]
            pred,trace,states=recognize(g,h,v,n2,read,mode)
            assert trace==calls and len(set(trace))==len(trace) and pred==exact,(scene,q['name'],mode,trace)
            weight,cells=cost(trace)
            tab.append(dict(query=q['name'],object=q.object,method=mode,winner=ids[pred],trace='.'.join(map(str,trace)),
                            cost=weight,cells=cells,checks=len(states),witnesses=states.count(2),open=states.count(0)))
    res=pd.DataFrame(tab);seq=pd.DataFrame(first)
    res.to_csv(R/f'{scene}_paths.csv.gz',index=False);seq.to_csv(R/f'{scene}_first.csv',index=False)
    (R/f'{scene}_first_witness.json').write_text(json.dumps(ws,ensure_ascii=False,separators=(',',':')))
    print(scene,len(seq),sum(seq.object==seq.full),seq.status.value_counts().to_dict(),flush=True)
    print(res.groupby('method')[['cost','cells','checks']].mean().round(3).to_string(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
