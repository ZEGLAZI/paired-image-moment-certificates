"""Replay certificates, counterexamples, predictions, and acquisition costs using only NumPy/pandas."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from proof import Problem,contents,BITS,COST,WEIGHT,CELLS,TOL
from dataset import LKEYS,CKEYS
from model import Model,unit
R=Path(__file__).resolve().parent/'results'
SCENES=('SedTight','SedWide','Igneous','Drexel','Meta','COIL')

def check_tree(P,mask,nodes,data):
    seen=set(); l,u=P.box(mask); stack=[(l,u,'')]
    while stack:
        l,u,address=stack.pop()
        if address not in nodes:
            assert P.proves(l,u),address
            continue
        seen.add(address); k,v,w=nodes[address]; assert l[k]<=v<=u[k]
        if w is None:
            assert CELLS[k]==1
            vals=np.unique(data[f'codes{k}']); vals=vals[(vals>=l[k])&(vals<=u[k])];assert len(vals)==1 and vals[0]==v
            l=l.copy();u=u.copy(); l[k]=u[k]=v;stack.append((l,u,address+'0'));continue
        assert l[k]<=v<=w<=u[k]
        if w>v:
            assert CELLS[k]==1
            vals=data[f'codes{k}'];assert not np.any((vals>v)&(vals<w))
        u0=u.copy();u0[k]=v;l1=l.copy();l1[k]=w
        stack.extend([(l,u0,address+'0'),(l1,u,address+'1')])
    assert set(nodes)==seen

def run(scene):
    data=contents(R/f'{scene}_numeric.npz'); e=contents(R/f'{scene}_lower_witnesses.npz'); raw=contents(R/f'{scene}_blocks.npz'); n=len(data['ref'])
    reg=pd.read_csv(R/f'{scene}_manifest.csv'); reg=pd.concat([reg[reg.role=='ref'].sort_values('object'),reg[reg.role=='query'].sort_values('name')],ignore_index=True)
    codebook=np.loadtxt(R/'log_shape_grid.txt');assert len(codebook)==160
    grids=[]
    for k in range(9):
        keys=[f'C{k//3}{s}' for s in (4,2,1)];t=np.stack([raw[name][:n] for name in keys],axis=1);mu=t.mean((0,1))[7];sd=max(t.std((0,1))[7],1e-4)
        codes=np.clip((codebook-mu)/sd,-12,12);np.testing.assert_allclose(codes,data[f'codes{k}'],rtol=0,atol=2e-12)
        cell=CELLS[k]; mixtures=codebook[:-1,None]+np.diff(codebook)[:,None]*np.arange(cell+1)[None,:]/cell
        grid=np.unique(np.clip((mixtures.ravel()-mu)/sd,-12,12));np.testing.assert_allclose(grid,data[f'grid{k}'],rtol=0,atol=2e-12);grids.append(grid)
        np.testing.assert_allclose(np.clip((raw[keys[k%3]][n:,7]-mu)/sd,-12,12),data['beta'][:,k],rtol=0,atol=2e-12)
    # Refit the original full classifier from the reference photographs' blocks, independently of the radial formulation.
    full=Model(raw,n); np.testing.assert_allclose(full.A,data['A'],atol=2e-12,rtol=0);np.testing.assert_allclose(full.prior,data['prior'],atol=2e-12,rtol=0)
    ee,pp=full.rings(*(raw[k][n:] for k in ('E7','E8','P')));full_scores=[]
    hidden=np.arange(7,72,8); known=np.setdiff1d(np.arange(72),hidden);np.testing.assert_allclose(full.refs[1][:,hidden]/2,data['U'],atol=2e-12,rtol=0)
    for i,(energy,pilot) in enumerate(zip(ee,pp)):
        a=full.angular(energy,full.angles(pilot));b={k:full.pooled(k,raw[k][n+i]) for k in LKEYS+CKEYS};color=np.concatenate([b[k] for k in CKEYS]); scatter=color[known]
        np.testing.assert_allclose(a+.5*full.refs[0]@unit(np.concatenate([b[k] for k in LKEYS])),data['h'][i],atol=2e-12,rtol=0)
        np.testing.assert_allclose((full.refs[1][:,known]/2)@scatter,data['v'][i],atol=2e-12,rtol=0); np.testing.assert_allclose(scatter@scatter,data['norm2'][i],atol=2e-10,rtol=0)
        full_scores.append(full.classify(a,b)[1])
    first=pd.read_csv(R/f'{scene}_first.csv'); opt=pd.read_csv(R/f'{scene}_minimum.csv');paths=pd.read_csv(R/f'{scene}_paths.csv.gz',dtype={'trace':str},keep_default_na=False)
    witnesses={r['query']:r for r in json.loads((R/f'{scene}_first_witness.json').read_text())}; fp=R/f'{scene}_refinement.json'; extras=json.loads(fp.read_text()) if fp.exists() else {}
    assert np.array_equal(data['query'],first['query']) and np.array_equal(data['query'],opt['query']) and np.array_equal(data['query'],reg.name.iloc[n:]) and np.array_equal(reg.object.iloc[:n],data['ref'])
    paths=paths.set_index('query'); out=[]; count=0
    for i,(r,o) in enumerate(zip(first.itertuples(),opt.itertuples())):
        P=Problem(data,i);np.testing.assert_allclose(P.scores(P.z)[0],full_scores[i],rtol=1e-10,atol=2e-12);target=P.target;ref=data['ref'];assert ref[target]==r.full==o.winner;assert r.object==reg.object.iloc[n+i]; assert np.all((P.lo-1e-10<=P.z)&(P.z<=P.hi+1e-10))
        if r.status==1:assert P.proves(P.lo,P.hi)
        elif r.status==2:
            w=witnesses[r.query];z=np.array(w['parameters']);assert np.all((P.lo-1e-9<=z)&(z<=P.hi+1e-9));ss=P.scores(z)[0];sc=P.scores((P.lo+P.hi)/2)[0];assert ref[sc.argmax()]==w['center'] and ref[ss.argmax()]==w['alternate']!=w['center'] and ss[ref==w['rival']][0]>ss[ref==w['center']][0]+TOL
        else:raise AssertionError((scene,r.query,r.status))
        assert len(paths.loc[[r.query]])==7
        masks_to_check=set()
        for row in paths.loc[[r.query]].itertuples():
            idx=[int(k) for k in row.trace.split('.') if k];assert len(idx)==len(set(idx)) and sum(WEIGHT[idx])==row.cost and sum(CELLS[idx])==row.cells and row.winner==r.full
            if row.method in ('cone','cheap','gradient','witness'):masks_to_check.add(sum(1<<k for k in idx))
        for stopped in masks_to_check:
            l,u=P.box(stopped)
            if stopped==511 or P.proves(l,u):continue
            ks=np.flatnonzero(l<u); assert len(ks)==1 and CELLS[ks[0]]==1,(scene,i,stopped)
            k=int(ks[0]);z=np.tile(l,(len(data[f'codes{k}']),1));z[:,k]=data[f'codes{k}'];assert P.margins(z).min()>TOL
        mask=int(o.mask);l,u=P.box(mask)
        if o.positive=='continuous':assert P.proves(l,u),(scene,i,mask)
        else:
            [k]=np.flatnonzero(l<u); assert CELLS[k]==1
            z=np.tile(l,(len(data[f'codes{k}']),1));z[:,k]=data[f'codes{k}']; assert P.margins(z).min()>TOL
        ix=e['query']==i; m=e['mask'][ix]; cc=e['code'][ix]; ext=extras.get(str(i),{})
        for sm,extra in ext.items():
            nm=int(sm)
            if extra['status']=='sufficient':
                check_tree(P,nm,extra['evidence'],data)
                if COST[nm]<COST[mask]:mask=nm
            if extra['status']=='witness':m=np.append(m,nm);cc=np.vstack([cc,np.array(extra['evidence'])])
        assert len(np.unique(m))==len(m);assert np.array_equal(cc==-1,BITS[m]); z=np.tile(P.z,(len(m),1))
        for k,grid in enumerate(grids):
            indices=cc[:,k]; active=indices>=0;assert np.all(indices[active]<len(grid));z[active,k]=grid[indices[active]]
        if len(m):assert np.all(P.margins(z).min(1)<-TOL),(scene,i)
        count+=len(m);missing=np.setdiff1d(np.flatnonzero(COST<COST[mask]),m);lower=min(COST[mask],COST[missing].min() if len(missing) else 64);upper=COST[mask];assert lower>=o.lower and upper<=o.upper
        assert paths.loc[[r.query]].cost.min()>=lower
        out.append(dict(query=r.query,object=r.object,winner=r.full,mask=mask,lower=lower,upper=upper,witnesses=len(m)))
    tab=pd.DataFrame(out);tab.to_csv(R/f'{scene}_verified.csv',index=False); print(scene,len(tab),'minimum exact',sum(tab.lower==tab.upper),'counterexamples verified',count,'mean minimum',tab.lower.mean(),flush=True)
def verify_transfer(scene):
    p=R/f'{scene}_svm_numeric.npz'
    if not p.exists():return
    d=contents(p); tab=pd.read_csv(R/f'{scene}_svm.csv.gz').set_index('query'); ws={w['query']:w for w in json.loads((R/f'{scene}_svm_witness.json').read_text())}
    assert not set(d['query']) & set(d['train_query']);assert len(d['train_query'])==3*len(d['ref'])
    for i,name in enumerate(d['query']):
        P=Problem(d,i);np.testing.assert_allclose(P.scores(P.z)[0],d['full_scores'][i],atol=2e-10,rtol=1e-8)
        cand=P.scores((P.lo+P.hi)/2)[0].argmax()
        for r in tab.loc[[name]].itertuples():
            assert r.object==d['labels'][i] and r.winner==r.full==d['ref'][P.target] and COST[r.mask]==r.cost
            if r.initial==1:assert P.proves(P.lo,P.hi)
            elif r.initial==2:
                w=ws[name];z=np.array(w['z']);v=P.scores(z)[0];assert np.all((z>=P.lo-1e-9)&(z<=P.hi+1e-9));assert d['ref'][cand]==w['center'] and d['ref'][v.argmax()]==w['alternate'] and v.max()>v[cand]+TOL
            l,u=P.box(r.mask)
            if r.mask==511 or P.proves(l,u):continue
            unknown=np.flatnonzero(l<u); assert len(unknown)==1 and CELLS[unknown[0]]==1
            k=unknown[0];z=np.tile(l,(len(d[f'codes{k}']),1));z[:,k]=d[f'codes{k}'];assert P.margins(z).min()>TOL
    print(scene,'rectangular SVM',len(d['train_query']), 'x',len(d['ref']),':',len(d['query']),'full decisions and stopping certificates verified',flush=True)

if __name__=='__main__':
    for scene in sys.argv[1:] or SCENES:
        run(scene);verify_transfer(scene)
