"""Rebuild nominated lower bounds directly on each completed donor, including failures."""
import csv
import sys
from pathlib import Path

import numpy as np


def main(folder,out):
    with (out/"norb_nominations.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    cache={}
    checked=0
    for r in rows:
        name=r["model"]
        if name not in cache:
            with np.load(folder/"models"/(name+".npz")) as w:
                weights,bias=w["l"].astype(np.int64),w["b"].astype(np.int64)
            d={}
            for cam in (0,1):
                with np.load(folder/"models"/f"{name}_c{cam}.npz") as pack:
                    for y,meta,n,score in zip(pack["label"],pack["info"],pack["n"],pack["scores"]):
                        d[cam,int(y),*map(int,meta)]=(n.astype(np.int64),int(np.argmax(score)))
            cache[name]=(weights,bias,d)
        weights,bias,d=cache[name]
        obj,instance,el,az,a,b,wa,wb=map(int,[r[v] for v in ("category","instance","elevation","azimuth","a","b","wa","wb")])
        subs=[int(x) for x in r["subset"].split(",")]
        cols=np.array(subs)+(weights.shape[1]-8 if r["family"]=="fourth" else 0)
        mask=np.ones(weights.shape[1],dtype=bool)
        mask[cols]=False
        near=min((4,12,20,28),key=lambda q:(min(abs(q-az),36-abs(q-az)),q))
        for cam,pose,prefix in ((0,az,"left"),(1,az,"same"),(1,near,"held")):
            obs=[d[cam,obj,instance,el,pose,x] for x in range(6)]
            same=(obs[a][1],obs[b][1])==(wa,wb)
            if cam:
                assert int(same)==int(r[prefix+"_opportunity"])
            if not same: continue
            lower=None
            for t,w in ((a,wa),(b,wb)):
                for donor,_ in obs:
                    fixed=donor.copy()
                    fixed[cols]=obs[t][0][cols]
                    raw=weights @ fixed + bias * 16384
                    for j in range(len(bias)):
                        if j==w: continue
                        loss=16384*sum(map(int,abs(weights[w]-weights[j])[mask]))
                        val=1000*(int(raw[w])-int(raw[j]))-loss
                        lower=val if lower is None else min(lower,val)
            field="left_six_num" if not cam else prefix+"_num"
            assert lower==int(r[field])
            checked+=1
    print(len(rows),"nominations;",checked,"observed lower bounds exactly reproduced")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
