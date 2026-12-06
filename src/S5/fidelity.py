"""Sharp, class-balanced fidelity of cubic decision scores on the two unanimous orbits.

An infeasible sign system returns a nonnegative rational dependence. Every strict classifier
must sacrifice at least one row of its support. The finite proof tree branches on this fact.
"""
import csv
import itertools
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import linprog

from orbits import basis, T

P,_=basis(3)
sign=np.array([1]*12+[-1]*24,dtype=np.int64)
G=P*sign[:,None]
cost=np.array([2]*12+[1]*24,dtype=np.int64)
rows={tuple(x):i for i,x in enumerate(T)}
maps=np.array([[rows[tuple(x[list(s)])] for x in T] for s in itertools.permutations(range(4))])
memo={}
certs={}


def canonical(exc):
    if not exc:
        return ()
    return min(tuple(sorted(p[list(exc)])) for p in maps)


@lru_cache(maxsize=None)
def constraint_check(exc):
    good=np.array([i for i in range(36) if i not in exc],dtype=int)
    H=G[good]
    ans=linprog(np.zeros(H.shape[1]),A_ub=-H,b_ub=-np.ones(len(good)),bounds=(None,None))
    if ans.success:
        for den in (1024,2**20,2**30):
            coef=[int(round(x*den)) for x in ans.x]
            prod=H.astype(object) @ coef
            if min(prod)>0:
                return ("feasible",coef)
        raise ArithmeticError("primal")
    assert ans.status==2
    eq=np.vstack((H.T,np.ones(len(H))))
    rhs=np.r_[np.zeros(H.shape[1]),1]
    dual=linprog(np.zeros(len(H)),A_eq=eq,b_eq=rhs,bounds=(0,None))
    assert dual.success
    sel=np.flatnonzero(dual.x>1e-10)
    k=sp.Matrix(H[sel].T.tolist()).nullspace()
    assert len(k)==1
    v=k[0]
    if v[0]<0:
        v=-v
    assert min(v)>0
    lcm=math.lcm(*(int(x.q) for x in v))
    weights=[int(x*lcm) for x in v]
    supp=good[sel]
    assert np.all(H[sel].T.astype(object) @ weights==0)
    return ("infeasible",(supp.tolist(),weights))


def try_budget(exc,limit):
    exc=tuple(map(int,canonical(exc)))
    key=(exc,limit)
    if key in memo:
        return memo[key]
    left=limit-sum(int(cost[i]) for i in exc)
    if left<0:
        return False
    status,w=constraint_check(exc)
    if status=="feasible":
        certs["upper"]={"exclude":exc,"coef":w,"budget":limit}
        return True
    supp,weights=w
    certs.setdefault(",".join(map(str,exc)),{"support":supp,"weights":weights})
    for i in sorted(supp,key=lambda k:(int(cost[k]),k)):
        if cost[i]<=left and try_budget(tuple(sorted((*exc,i))),limit):
            memo[key]=True
            return True
    memo[key]=False
    return False


def main(out):
    for k in range(1,13):
        ans=try_budget((),k)
        print("budget",k,"feasible",ans,"systems",len(certs),flush=True)
        if ans:
            break
    assert ans
    upper=certs.pop("upper")
    full=G.astype(object) @ upper["coef"]
    assert sum(int(cost[i]) for i in range(36) if full[i]<=0)==k
    proof={"best_error_units":k,"equal_prior_denominator":48,"upper":upper,"dual_systems":certs,
           "cubic_columns":basis(3)[1]}
    (out/"cubic_fidelity_proof.json").write_text(json.dumps(proof,separators=(",",":")),encoding="utf-8")
    print("best balanced strict fidelity",(48-k)/48,k,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
