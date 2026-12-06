"""Verify stored polynomial witnesses and the sharp fidelity bound with integer arithmetic.

Verification needs only numpy and the Python standard library. No LP solver, classifier,
training data or network access is needed to check the decision evidence.
"""
import csv
import itertools
import json
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

T=np.array(sorted(set(itertools.permutations((-5,0,0,5))))+
           sorted(set(itertools.permutations((-4,-3,3,4)))),dtype=np.int64)
WEIGHT=np.array([2]*12+[1]*24,dtype=np.int64)
SIG=np.array([1]*12+[-1]*24,dtype=np.int64)


def full(s,k):
    monos=[idx for p in range(k+1) for idx in itertools.combinations_with_replacement(range(4),p)]
    return np.column_stack([s[:,idx].astype(np.int64).prod(axis=1) for idx in monos]),monos


@lru_cache(maxsize=None)
def kept(k):
    matrix,_=full(T,k)
    pivots={}
    ret=[]
    for j in range(matrix.shape[1]):
        v=list(map(Fraction,map(int,matrix[:,j])))
        for i,col in pivots.items():
            if v[i]:
                a=v[i]
                v=[x-a*y for x,y in zip(v,col)]
        if any(v):
            i=next(i for i,x in enumerate(v) if x)
            pivots[i]=[x/v[i] for x in v]
            ret.append(j)
    return ret


def check_sharp_fidelity(file):
    ab=(WEIGHT*SIG)
    full3,_=full(T,3)
    assert full3.shape==(36,35) and np.all(ab @ full3==0)
    sign=full3*SIG[:,None]
    packed=json.loads(file.read_text())
    proofs=packed["dual_systems"]
    ix={tuple(row):j for j,row in enumerate(T)}
    perms=[[ix[tuple(row[list(action)])] for row in T] for action in itertools.permutations(range(4))]
    def canon(indices):
        return min(tuple(sorted(p[i] for i in indices)) for p in perms)
    @lru_cache(maxsize=None)
    def descend(exc):
        remaining=5-sum(int(WEIGHT[i]) for i in exc)
        assert remaining>=0
        w=proofs[",".join(map(str,exc))]
        idx,v=w["support"],w["weights"]
        assert idx and len(set(idx))==len(idx)==len(v) and not set(exc)&set(idx)
        assert min(v)>0 and np.all(sign[idx].T.astype(object) @ v==0)
        for j in idx:
            if WEIGHT[j]<=remaining:
                descend(canon((*exc,j)))
    descend(())
    t=T[:,0]
    cubic=(4-t**2)*(9-2*t)
    errors=(cubic*SIG<=0)
    assert np.all(cubic!=0) and errors.sum()==3 and sum(WEIGHT[errors])==6
    assert np.all((np.sum(T**4,axis=1)-962)*SIG>0)
    return descend.cache_info().currsize


def multiclass_rows(M,win):
    labs=sorted(set(win))
    rows=[]
    for v,w in zip(M,win):
        wi=labs.index(w)
        for j in range(len(labs)):
            if j==wi: continue
            row=np.zeros((len(labs),len(v)),np.int64)
            row[wi]=v
            row[j]=-v
            rows.append(row[:-1].reshape(-1))
    return np.asarray(rows)


def verify_witnesses(s,winners,certs,status,reduced):
    win=np.array(winners,dtype=int)
    if status=="constant":
        assert len(set(win))==1
        return
    if certs[0]["types"]=="uniform":
        assert reduced and np.array_equal(s,T) and np.all(win[:12]==win[0]) and np.all(win[12:]==win[12])
        assert win[0]!=win[12] and status=="exactly_four"
        return
    for cert in certs:
        k=cert["degree"]
        M,_=full(s,k)
        if cert["types"]=="dual":
            # Use every monomial, even when the generating solver used only independent columns.
            rows=multiclass_rows(M,win)
            v=cert["weights"]; ix=cert["rows"]
            assert min(v)>0 and len(set(ix))==len(ix)==len(v)
            assert all(sum(int(g)*w for g,w in zip(col,v))==0 for col in rows[ix].T)
        else:
            assert cert["types"]=="primal"
            if reduced: M=M[:,kept(k)]
            rows=multiclass_rows(M,win)
            assert min(rows.astype(object) @ np.asarray(cert["coefficients"],dtype=object))>0
    pattern=[(c["degree"],c["types"]) for c in certs]
    assert pattern=={"cubic_fits":[(3,"primal")],
                     "exactly_four":[(3,"dual"),(4,"primal")],
                     "above_four":[(3,"dual"),(4,"dual")]}[status]


def read_csv(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def main(root):
    contracted=check_sharp_fidelity(root/"cubic_fidelity_proof.json")
    print("Sharp balanced fidelity: 42/48; pooled fidelity: 33/36;",contracted,"verified decision-tree nodes.")
    total=0
    for fn in sorted(root.glob("*_scores.npz")):
        name=fn.name.removesuffix("_scores.npz")
        proofs=json.loads((root/(name+"_witness.json")).read_text())
        rows=read_csv(root/(name+".csv"))
        with np.load(fn) as raw:
            for row in rows:
                if row["status"]=="ineligible": continue
                i=row["source"]
                logit=raw[i][1:]
                assert np.all(np.diff(np.sort(logit,axis=1)[:,-2:],axis=1)>0)
                verify_witnesses(T,logit.argmax(1),proofs.get(i,[]),row["status"],True)
            total+=len(rows)
    nex=0
    members={}
    for fn in sorted((root/"dense").glob("*/*/summary.csv")):
        panel,model=fn.parent.parent.name,fn.parent.name
        rows=read_csv(fn)
        assert len(rows)==len(set(r["source"] for r in rows))==({"confirmation":200,"discovery":400,"external":200}[panel])
        m={r["source"] for r in rows}
        if panel in members: assert members[panel]==m
        members[panel]=m
        for row in rows:
            if row["screen"]=="0":
                assert row["status"] in ("unscreened","ineligible")
                continue
            i=row["source"]
            evidence=json.loads((fn.parent/(i+".json")).read_text())
            higher=row["status"] in ("exactly_four","above_four")
            with np.load(fn.parent/(i+("_higher.npz" if higher else "_fit.npz"))) as raw:
                if higher:
                    win=raw["fp64"].argmax(1)
                    assert np.array_equal(win,raw["fp32"].argmax(1))
                    assert np.min(np.diff(np.sort(raw["fp64"],axis=1)[:,-2:],axis=1))>0
                else:
                    win=raw["winners"]
                assert len(raw["s"])==int(row["grid"])
                verify_witnesses(raw["s"],win,evidence["witness"],row["status"],False)
            nex+=1
    if "discovery" in members and "confirmation" in members: assert not (members["discovery"]&members["confirmation"])
    print("Source/model records on 36 images:",total,"; dense checked families:",nex)


if __name__=="__main__":
    main(Path(sys.argv[1]))
