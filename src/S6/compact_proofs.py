"""Export decision-only proofs from the S5 and S6 grids."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def collect(s5, results, inputs):
    sys.path.insert(0,str(s5.resolve()))
    from orbits import official_test
    cifar = official_test(inputs)[0]
    ext = np.load(inputs/"cifar10.1_v6_data.npy")
    models = [(p,p.parent.name,p.parents[1].name) for p in (s5/"results/dense").glob("*/*/summary.csv")]
    models += [(p,"cifarnet",p.parent.name) for p in results.glob("*/summary.csv")]
    proofs = []
    for path, model, panel in sorted(models, key=lambda a:a[1:]):
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        for r in rows:
            if r["status"] not in ("exactly_four","above_four"):
                continue
            i = int(r["source"])
            single = model=="cifarnet"
            npz = path.parent/(str(i)+(".npz" if single else "_higher.npz"))
            with np.load(npz) as data:
                logits = data["logits" if single else "fp32"]
                winners = logits.argmax(1)
                grid = data["train" if single else "s"]
            original = json.loads((path.parent/(str(i)+".json")).read_text())["witness"][0]
            assert original["degree"]==3 and original["types"]=="dual"
            labs = sorted(set(map(int,winners)))
            support = sorted({j//(len(labs)-1) for j in original["rows"]})
            comparisons = []
            for idx, weight in zip(original["rows"], original["weights"]):
                q, j = divmod(idx,len(labs)-1)
                y = int(winners[q])
                rival = [a for a in labs if a!=y][j]
                comparisons.append([support.index(q),rival,weight])
            base = (ext if panel=="external" else cifar)[i]
            proofs.append(dict(model=model,panel=panel,source=i,source_sha256=hashlib.sha256(base.tobytes()).hexdigest(),
                               full_grid=len(grid), controls=grid[support].tolist(),
                               winners=winners[support].tolist(), comparisons=comparisons))
    return proofs


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("s5","results","inputs","out"): cli.add_argument(name,type=Path)
    a=cli.parse_args()
    a.out.write_text(json.dumps(collect(a.s5,a.results,a.inputs),separators=(",",":")),encoding="utf-8")
