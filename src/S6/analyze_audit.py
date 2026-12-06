"""Reproduce the fixed audit rankings, paired uncertainty and all source-level denominators."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


RULES = ("certificate_cv","flip","orbit_fraction","negative_margin","grid_fraction","cv_error")


def rankings(rows):
    orders = {}
    for rule in RULES:
        def rank(i):
            r = rows[i]
            if rule == "certificate_cv":
                return (-int(r["certificate"]), -float(r["cv_error"]), r["tie"])
            return (-float(r[rule]), r["tie"])
        orders[rule] = np.asarray(sorted(range(len(rows)), key=rank))
    return orders


def analyze(panel, folder):
    with (folder/panel/"summary.csv").open(newline="", encoding="utf-8") as file:
        all_rows = list(csv.DictReader(file))
    rows = [r for r in all_rows if r["status"] != "ineligible"]
    labels = np.array([int(r["label"]) for r in rows])
    n = len(rows)
    budget = math.ceil(n*0.1)
    order = rankings(rows)
    values = np.array([[int(r["errors"]),int(r["errors_logits"])] for r in rows])
    grids = np.array([int(r["grid"]) for r in rows])
    flags = np.array([int(r["certificate"]) for r in rows]).astype(bool)
    flips = np.array([int(r["flip"]) for r in rows]).astype(bool)
    names = {state:sum(r["status"]==state for r in all_rows) for state in sorted({r["status"] for r in all_rows})}
    seed = 20261206 if panel=="external" else 20261207
    rng = np.random.default_rng(seed)
    counts = np.zeros((5000,n), dtype=np.int16)
    for y in range(10):
        indexes = np.flatnonzero(labels==y)
        counts[:,indexes] = rng.multinomial(len(indexes), np.ones(len(indexes))/len(indexes), size=5000)
    boot = {}
    rates = {}
    for rule, ranks in order.items():
        draws = counts[:,ranks]
        used = np.minimum(draws, np.maximum(budget - (np.cumsum(draws,axis=1)-draws), 0))
        assert np.all(used.sum(1)==budget)
        boot[rule] = (used @ values[ranks]) / (budget*128)
        rates[rule] = values[ranks[:budget]].sum(0)
    comparisons = {}
    chosen = set(order["certificate_cv"][:budget])
    for rule, ranks in order.items():
        diffs = boot["certificate_cv"]-boot[rule]
        interval = 100*np.percentile(diffs,[2.5,97.5],axis=0).T
        comparisons[rule] = {
            "errors": rates[rule].tolist(),
            "diff_pp": (100*(rates["certificate_cv"]-rates[rule])/(budget*128)).tolist(),
            "ci_pp": interval.tolist(),
            "overlap":len(chosen & set(ranks[:budget])),
            "sources":[int(rows[i]["source"]) for i in ranks[:budget]]}
    def group(mask):
        return {"sources":int(mask.sum()),"held":int(128*mask.sum()),"errors":values[mask].sum(0).tolist()}
    return {"panel":panel,"sources":len(all_rows),"eligible":n,"audit":budget,"states":names,
            "n_flips":int(sum(flips)),"cert_no_flip":int(sum(flags & ~flips)),
            "measured_grid_queries":int(grids.sum()),"held_queries":int(128*n),
            "grid_range":[int(grids.min()),int(grids.max())],"input_queries_in_grid":int(n),
            "audit_trials":budget*128,"groups":{"all":group(np.ones(n,bool)),"certificate":group(flags),
               "no_certificate":group(~flags),"flip_only":group(flips & ~flags)},
            "comparisons":comparisons,
            "primary_gate":all(comparisons[k]["ci_pp"][0][0]>0 for k in ("flip","cv_error"))}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args=cli.parse_args()
    report=[analyze(p,args.folder) for p in ("external","confirmation")]
    (args.folder/"audit_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    for p in report:
        print(p["panel"],p["states"],"budget",p["audit"],"added-utility gate",p["primary_gate"])
        for key,r in p["comparisons"].items():
            print(key,r["errors"],r["diff_pp"],r["ci_pp"])
