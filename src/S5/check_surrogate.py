"""Recount source-level agreement on previously unused native controls."""
import csv
import math
import sys
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))


def main(root):
    totals=[]
    for fn in sorted((root/"surrogate").glob("*_net*.csv")):
        panel,model=fn.stem.split("_")
        if panel not in ("confirmation","external"):continue
        dense=root/"dense"/panel/model
        rows=read(fn)
        expected={r["source"] for r in read(dense/"summary.csv") if r["screen"]=="1"}
        assert {r["source"] for r in rows}==expected
        with np.load(fn.with_name(fn.stem+"_held.npz")) as pack:
            for r in rows:
                i=r["source"];v=pack[i]
                assert v.shape==(128,7) and len(set(map(tuple,v[:,:4])))==128
                hard=bool(int(r["cubic_excluded"]))
                with np.load(dense/(i+("_higher.npz" if hard else "_fit.npz"))) as f:
                    assert not set(map(tuple,f["s"])).intersection(map(tuple,v[:,:4]))
                assert not any((v[:,:4]==0).all(1))
                for d in (3,4):
                    assert sum(v[:,4]==v[:,d+2])==int(r[f"correct_{d}"])
        for flag in ("0","1"):
            group=[r for r in rows if r["cubic_excluded"]==flag]
            if not group:continue
            three=sum(int(r["correct_3"]) for r in group)
            four=sum(int(r["correct_4"]) for r in group)
            diff=[int(r["correct_4"])-int(r["correct_3"]) for r in group]
            wins=sum(d>0 for d in diff);loss=sum(d<0 for d in diff)
            signs=wins+loss
            p=min(1.,2*sum(math.comb(signs,i) for i in range(min(wins,loss)+1))/2**signs) if signs else 1.
            totals.append(dict(panel=panel,model=model,cubic_excluded=flag,sources=len(group),
                total=128*len(group),cubic_correct=three,quartic_correct=four,
                gain_pp=100*(four-three)/(128*len(group)),wins=wins,ties=len(diff)-signs,losses=loss,sign_p=p))
    with (root/"surrogate"/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(totals[0]),lineterminator="\n");wr.writeheader();wr.writerows(totals)
    print(*[r for r in totals if r["model"]=="net20" and r["cubic_excluded"]=="1"],sep="\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
