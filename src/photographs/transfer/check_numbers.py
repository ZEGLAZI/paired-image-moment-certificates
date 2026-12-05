"""Recompute the evidence in all three tests using exact integer arithmetic, NumPy and pandas."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from verify import exact_rows


def check_rows(prototypes,labels,numeric,table):
    checked=exact_rows(prototypes,labels,numeric,table.target.to_numpy())
    claimed=table[["winner_a","winner_b","common","certified"]].itertuples(index=False,name=None)
    for i,(a,b) in enumerate(zip(checked,claimed,strict=True)):
        if a!=b:
            raise AssertionError((i,a,b))
    return len(checked)


def verify(result):
    existing=pd.read_csv(result/"existing_pairs.csv")
    fixed=0
    for dataset,g in existing.groupby("panel",sort=False):
        with np.load(result/(dataset+"_model.npz")) as model, np.load(result/(dataset+"_fixed_features.npz")) as features:
            fixed+=check_rows(model["prototypes"],model["labels"],features,g)
    assert fixed==26
    with np.load(result/"KTH_model.npz") as model:
        p,labels=model["prototypes"],model["labels"]
    counts={}
    for cohort,pattern in (("sample c","specimens/*/features.npz"),("samples a/b","correct_paths/*/path_*/features.npz")):
        n=0
        for path in sorted(result.glob(pattern)):
            table=pd.read_csv(path.with_name("candidates.csv"),float_precision="round_trip")
            with np.load(path) as arrays:
                n+=check_rows(p,labels,arrays,table)
        counts[cohort]=n
    assert counts["sample c"]==pd.read_csv(result/"summary/by_method.csv").candidates.sum()
    assert counts["samples a/b"]==pd.read_csv(result/"summary_correct/audit.csv").iloc[0].unique_candidates
    print("Fixed pairs checked:",fixed)
    print("New integer RGB candidates checked:",counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",nargs="?",type=Path,default=Path(__file__).with_name("results"))
    verify(parser.parse_args().results)
