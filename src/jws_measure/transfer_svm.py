"""Transfer the radial certificate to color-only one-vs-rest SVMs with three images per class."""
from types import SimpleNamespace
import sys
import numpy as np,pandas as pd
from sklearn.svm import SVC
from dataset import R,CKEYS
from model import unit,kernel,TOL
from shape_gate import ShapeGate,SHAPE,FIXED
from cone import oracle
from acquire import recognize,cost
from proof import contents,Problem

class RectangularGate:
    terms=ShapeGate.terms
    tangent=ShapeGate.tangent
    full=ShapeGate.full
    def __init__(self,U,A,prior,codes):
        self.U=U;self.m=SimpleNamespace(A=A,prior=prior);self.codes=codes
        self.low=np.array([v[0] for v in codes]);self.high=np.array([v[-1] for v in codes])
        self.contr=[(A[:,[i]]-A,None,prior[i]-prior) for i in range(A.shape[1])]
    def check(self,h,v,norm2,lo,hi,mode):
        assert mode=='cone';cert={};i,state,_=oracle(self,h,v,norm2,lo,hi,certificate=cert)
        return i,{'open':0,'safe':1,'witness':2}[state],cert.get('rival',-1),cert.get('witness')

def run(scene):
    manifest=pd.read_csv(R/f'{scene}_manifest.csv');manifest=pd.concat([manifest[manifest.role=='ref'].sort_values('object'),manifest[manifest.role=='query'].sort_values('name')],ignore_index=True);raw=contents(R/f'{scene}_blocks.npz');code=np.loadtxt(R/'log_shape_grid.txt')
    train=manifest.angle.isin((0,120,240) if scene=='COIL' else (0,45,90)).to_numpy();assert all(manifest[train].groupby('object').size()==3)
    groups=[];codes=[]
    for scale in range(3):
        x=np.stack([raw[k] for k in CKEYS[scale*3:scale*3+3]],axis=1);mu=x[train].mean((0,1));sd=x[train].std((0,1)).clip(1e-4);groups.append(np.clip((x-mu)/sd,-12,12).reshape(len(x),-1));codes.extend([np.clip((code-mu[7])/sd[7],-12,12)]*3)
    vec=np.concatenate(groups,axis=1);ref=unit(vec[train]);t=.5*(ref@ref.T);K=t*(8+t)/4.25;labels=manifest.object.to_numpy();classes=np.unique(labels[train]);A=np.zeros((len(ref),len(classes)));bias=[];checked=[];q=.5*unit(vec[~train])@ref.T;qk=q*(8+q)/4.25
    for col,name in enumerate(classes):
        model=SVC(C=1.,kernel='precomputed',class_weight='balanced',tol=1e-8);model.fit(K,(labels[train]==name).astype(int));A[model.support_,col]=model.dual_coef_[0]*39/4.25;bias.append(model.intercept_[0]);checked.append(model.decision_function(qk))
    ref_scores=np.stack(checked,axis=1);bias=np.array(bias);g=RectangularGate(.5*ref[:,SHAPE],A,bias,codes); rows=[];ws=[];nq=(~train).sum();fixed=vec[~train][:,FIXED];z=vec[~train][:,SHAPE];v=fixed@(.5*ref[:,FIXED]).T;n2=np.sum(fixed**2,axis=1);h=np.zeros_like(v);queries=manifest.name.to_numpy()[~train]
    d=dict(h=h,v=v,norm2=n2,beta=z,U=g.U,A=A,prior=bias,ref=classes,query=queries.astype('U'),lo=g.low,hi=g.high)
    np.savez_compressed(R/f'{scene}_svm_numeric.npz',**{k:(np.asarray(value,dtype='U') if k=='ref' else value) for k,value in d.items()},labels=labels[~train].astype('U'),train_query=manifest.name.to_numpy()[train].astype('U'),full_scores=ref_scores,**{f'codes{k}':a for k,a in enumerate(codes)})
    for i,name in enumerate(queries):
        P=Problem(d,i);truth=int(ref_scores[i].argmax());np.testing.assert_allclose(P.scores(P.z)[0],ref_scores[i],rtol=1e-8,atol=1e-11);assert truth==P.target
        a,state,rival,other=g.check(h[i],v[i],n2[i],g.low,g.high,'cone')
        if state==1:assert a==truth and P.proves(g.low,g.high)
        elif state==2:
            zs=np.asarray(other);sc=P.scores(zs)[0];assert np.all((g.low-1e-10<=zs)&(zs<=g.high+1e-10)) and sc[rival]>sc[a]+TOL;ws.append(dict(query=name,center=classes[a],alternate=classes[sc.argmax()],z=zs.tolist()))
        for mode in ('witness','gradient'):
            reads=[]
            def read(k):reads.append(k);return z[i,k]
            who,trace,ss=recognize(g,h[i],v[i],n2[i],read,mode);assert who==truth and reads==trace
            mask=sum(1<<j for j in trace);l,u=P.box(mask)
            if mask!=511 and not P.proves(l,u):
                [k]=np.flatnonzero(l<u);assert k%3==2;tail=np.tile(l,(len(codes[k]),1));tail[:,k]=codes[k];assert P.margins(tail).min()>TOL
            rows.append(dict(query=name,object=labels[~train][i],full=classes[truth],winner=classes[who],method=mode,cost=cost(trace)[0],mask=mask,initial=state))
    import json
    out=pd.DataFrame(rows);out.to_csv(R/f'{scene}_svm.csv.gz',index=False);(R/f'{scene}_svm_witness.json').write_text(json.dumps(ws,separators=(',',':')));a=out[out.method=='witness'];print(scene,len(ref),len(classes),len(a),sum(a.full==a.object),a.initial.value_counts().to_dict(),out.groupby('method').cost.mean().round(3).to_dict(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
