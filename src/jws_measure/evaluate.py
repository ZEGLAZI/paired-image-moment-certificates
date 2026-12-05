"""Frozen offline test. Store full decisions, certificates, and explicit counterexample completions."""
import json,sys
import numpy as np,pandas as pd
from dev import load,rows
from model import TOL,kernel,unit
from shape_gate import ShapeGate,CKEYS,LKEYS,SHAPE,FIXED,BATCHES,linear_support
from cone import oracle
from dataset import R
def alternatives(g,h,v,n2,lo,hi,terms,i,method):
    if n2<1e-18:return -np.inf
    D,_,prior=g.contr[i];p,s0,sl,su=terms[-4:]
    # Exact per-reference linear extrema in the radial box (conservative polar bracket).
    sl=h+linear_support(v,g.U,n2,lo,hi)
    su=h-linear_support(-v,-g.U,n2,lo,hi)
    if method=='separate_tight':
        ans=kernel(sl)@np.maximum(D,0)+kernel(su)@np.minimum(D,0)+prior
    else:
        coeff=D*(8+2*s0[:,None]);affine=linear_support(v@coeff,coeff.T@g.U,n2,lo,hi)
        rem=np.maximum((sl-s0)**2,(su-s0)**2)@np.minimum(D,0)
        ans=kernel(s0)@D+prior+(affine-(s0-h)@coeff+rem)/39
    ans[i]=np.inf
    return float(ans.min())

def run(scene):
    d,n,raw,m=load(scene);g=ShapeGate(m);stages=[];records=[];certs=[]
    refobj=d.object.iloc[:n].to_numpy();mid_any=(g.low+g.high)/2
    betaref=np.stack([m.normal(k,raw[k][:n])[:,7] for k in CKEYS],axis=1)
    methods=('separate','tangent','separate_tight','affine_tight','cone1','cone')
    for nr,(ang,b) in enumerate(rows(raw,m,n)):
        row=d.iloc[n+nr];col=np.concatenate([b[k] for k in CKEYS]);beta=col[SHAPE]
        h,v,n2=g.inputs(ang,np.concatenate([b[k] for k in LKEYS]),col[FIXED]);correct,score=m.classify(ang,b)
        assert np.allclose(g.full(h,v,n2,beta),score,atol=2e-14)
        half=g.full(h,v,n2,mid_any).argmax();half0=g.full(h,v,n2,np.clip(np.zeros(9),g.low,g.high)).argmax()
        near=g.full(h,v,n2,betaref[half]).argmax()
        records.append(dict(query=row['name'],object=row.object,full=refobj[correct],mid=refobj[half],zero=refobj[half0],nearest=refobj[near]))
        lo,hi=g.low.copy(),g.high.copy()
        for s,batch in enumerate(BATCHES):
            terms=g.terms(h,v,n2,lo,hi);fixed_i=g.full(h,v,n2,(lo+hi)/2).argmax()
            for mode in methods:
                proof={};calls=0
                if mode.startswith('cone'):
                    i,why,calls=oracle(g,h,v,n2,lo,hi,1 if mode=='cone1' else 12,certificate=proof)
                    if 'witness' in proof:
                        alt=np.array(proof['witness'])
                        assert np.all(alt<=hi+1e-10) and np.all(alt>=lo-1e-10)
                        scor=g.full(h,v,n2,alt)
                        assert scor[proof['rival']]>scor[i]+TOL
                        if mode=='cone':certs.append(dict(query=row['name'],stage=s,center_winner=refobj[i],alternative_winner=refobj[scor.argmax()],**proof))
                else:
                    if mode.endswith('tight'):
                        i=fixed_i;lb=alternatives(g,h,v,n2,lo,hi,terms,i,mode)
                    else:i,lb=g.evaluate(h,v,n2,lo,hi,mode)
                    why='safe' if lb>TOL else 'open';proof['lower']=lb
                if why=='safe':
                    assert i==correct and proof['lower']<=np.min(score[i]-np.delete(score,i))+1e-9
                stages.append(dict(query=row['name'],object=row.object,stage=s,method=mode,candidate=refobj[i],status=why,
                                   reads_before=(0,42,58,62)[s],calls=calls,lower=proof.get('lower',np.nan)))
            lo[list(batch)]=hi[list(batch)]=beta[list(batch)]
        lo[g.low!=g.high]=beta[g.low!=g.high];lo[2]=g.low[2];hi[2]=g.high[2]
        i,lb=g.last(h,v,n2,lo,hi)
        if lb>TOL:assert i==correct
        stages.append(dict(query=row['name'],object=row.object,stage=3,method='discrete',candidate=refobj[i],status='safe' if lb>TOL else 'open',reads_before=62,calls=0,lower=lb))
    frame=pd.DataFrame(stages);out=pd.DataFrame(records)
    frame.to_csv(R/f'{scene}_stages.csv.gz',index=False);out.to_csv(R/f'{scene}_decisions.csv',index=False)
    (R/f'{scene}_witnesses.json').write_text(json.dumps(certs,ensure_ascii=False,separators=(',',':')))
    print(scene,'accuracy',sum(out.full==out.object),len(out),'heuristic disagreements',[(k,int((out[k]!=out.full).sum())) for k in ('mid','zero','nearest')],flush=True)
    print(frame[frame.stage==0].groupby(['method','status']).size().unstack(fill_value=0).to_string(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
