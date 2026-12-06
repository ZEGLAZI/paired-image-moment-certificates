"""Quantify the score approximation error implied by each exact cubic decision obstruction."""
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


def main(root):
    rows=[]
    for path in sorted((root/"dense").glob("*/*/*_higher.npz")):
        i=path.name.split("_")[0]
        case=json.loads((path.parent/(i+".json")).read_text())
        dual=case["witness"][0]
        assert dual["types"]=="dual" and dual["degree"]==3
        with np.load(path) as r:
            z=r["fp64"]
            s=r["s"]
        win=z.argmax(1)
        labs=sorted(set(win))
        linear=[(j,k) for j,w in enumerate(win) for k in labs if w!=k]
        avg=Fraction()
        ix=[]
        for rid,value in zip(dual["rows"],dual["weights"]):
            j,k=linear[rid]
            ix.append(j)
            avg+=int(value)*(Fraction(float(z[j,win[j]]))-Fraction(float(z[j,k])))
        mean_margin=avg/sum(dual["weights"])
        bound=mean_margin/2
        assert bound>0
        rows.append(dict(panel=path.parent.parent.name,model=path.parent.name,source=i,
                         truth=case["summary"]["truth"],status=case["summary"]["status"],grid=len(s),
                         samples_in_witness=len(set(ix)),constraints_in_witness=len(ix),
                         smallest_observed_topgap=case["summary"]["proof_min_gap"],
                         logit_lower_n=str(bound.numerator),logit_lower_d=str(bound.denominator),
                         logit_lower=float(bound)))
    assert rows
    with (root/"score_error_bounds.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader();wr.writerows(rows)
    print(len(rows),"dual score-error bounds verified")


if __name__=="__main__":
    main(Path(sys.argv[1]))
