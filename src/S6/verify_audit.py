"""Verify classifications, source counts, and held-out prediction totals from stored records."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def verify(s5, folder):
    sys.path.insert(0,str(s5.resolve()))
    from verify_degree import T, verify_witnesses
    counts = {}
    for panel, total in (("external",400),("confirmation",200)):
        base = folder/panel
        with (base/"summary.csv").open(newline="",encoding="utf-8") as file:
            rows=list(csv.DictReader(file))
        assert len(rows)==len({r["source"] for r in rows})==total
        assert all(sum(int(r["label"])==y for r in rows)==total//10 for y in range(10))
        obs=[0,0,0,0]
        for r in rows:
            f=base/r["source"]
            original=json.loads(f.with_suffix(".json").read_text())
            for key, value in original["record"].items():
                assert r[key]==str(value)
            if r["status"]=="ineligible":
                assert not f.with_suffix(".npz").exists()
                continue
            with np.load(f.with_suffix(".npz")) as z:
                train,held,logits=z["train"],z["held"],z["logits"]
                winners=logits.argmax(1)
                assert np.array_equal(T,train[:36])
                assert len(train)==len(set(map(tuple,train)))==int(r["grid"])
                assert len(held)==len(set(map(tuple,held)))==128
                assert not set(map(tuple,train)).intersection(map(tuple,held))
                assert (0,0,0,0) not in set(map(tuple,held))
                original_class=int(r["certificate"])
                assert original_class==int(r["status"] in ("exactly_four","above_four"))
                if original_class:
                    assert np.array_equal(z["double"].argmax(1),winners)
                    assert np.all(np.diff(np.sort(z["double"])[:,-2:])>0)
                assert np.all(np.diff(np.sort(logits)[:,-2:])>0)
                verify_witnesses(train,winners,original["witness"],r["status"],False)
                assert int(r["flip"])==int(len(set(winners[:36]))>1)
                for names, subset in (("orbit_fraction",winners[:36]),("grid_fraction",winners)):
                    assert abs(float(r[names])-(1.-np.bincount(subset).max()/len(subset)))<1e-14
                idx=np.flatnonzero(np.all(train==0,axis=1))
                assert len(idx)==1
                source=np.sort(logits[idx[0]])
                assert abs(float(r["negative_margin"])+float(source[-1]-source[-2]))<1e-12
                assert float(r["cv_error"])==np.mean(winners!=z["label_cv_prediction"])
                assert int(r["errors"])==sum(z["actual"]!=z["label_prediction"])
                assert int(r["errors_logits"])==sum(z["actual"]!=z["logit_prediction"])
                obs[0]+=1
                obs[1]+=original_class
                obs[2]+=int(r["errors"])
                obs[3]+=len(held)
        counts[panel]=obs
    print("Eligible sources, exact exclusions, label-only surrogate errors, held-out variants:",counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("s5",type=Path)
    cli.add_argument("results",type=Path)
    a=cli.parse_args()
    verify(a.s5,a.results)
