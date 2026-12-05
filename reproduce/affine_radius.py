"""Recompute radius sensitivity on the same selected affine CIFAR-10 pairs."""

import argparse
import csv
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

INPUT_SCALE = 2**14
COEFFICIENT_SCALE = 2**16
GUARD = Fraction(1, 10**8)
RADII = (Fraction(1, 2000), Fraction(1, 1000), Fraction(1, 500))


def radius_limit(x, model, target, recorded_winner):
    coefficients, bias = model["l"], model["b"]
    scores = [Fraction(INPUT_SCALE * int(bias[k]) + sum(value * int(coef)
                       for value, coef in zip(x, coefficients[:, k])),
                       INPUT_SCALE * COEFFICIENT_SCALE) for k in range(len(bias))]
    winner = max(range(len(bias)), key=scores.__getitem__)
    if winner != recorded_winner or scores.count(scores[winner]) != 1:
        raise ValueError("The reconstructed winner differs from the archived strict winner")
    limit = math.inf
    for rival, score in enumerate(scores):
        if rival == winner:
            continue
        intercept = scores[winner] - score - GUARD
        if intercept <= 0:
            return Fraction(0)
        slope = Fraction(sum(abs(int(a)-int(b)) for j,(a,b) in enumerate(
                         zip(coefficients[:, winner],coefficients[:, rival])) if j != target),
                         COEFFICIENT_SCALE)
        if slope:
            limit = min(limit, intercept / slope)
    return limit


def evaluate(s4):
    sys.path.insert(0,str(s4 / "source"))
    from audit_native import cells, make_input, stats
    from audit_sliding import direct

    data = s4 / "results/native"
    print("bank,retained,radius_0.0005,radius_0.001,radius_0.002")
    for bank, responses in (("native",cells),("sliding",direct)):
        with (data/f"{bank}_selected.csv").open(newline="",encoding="utf-8") as file:
            records = [r for r in csv.DictReader(file) if r["cohort"]=="blind" and r["head"]=="affine"]
        counts = [0 for _ in RADII]
        with (np.load(data/f"{bank}_preprocess.npz",allow_pickle=False) as preprocessing,
              np.load(data/f"{bank}_affine_fourth.npz",allow_pickle=False) as model,
              np.load(data/f"{bank}_witness_pixels.npz",allow_pickle=False) as pairs):
            weights = preprocessing["W"].astype("int64")
            for record in records:
                target = 176 + int(record["cell"])
                _, first, second = pairs["affine_"+record["source"]]
                limits = []
                for image, side in ((first,"a"),(second,"b")):
                    blocks = [stats(cell) for cell in responses(image,weights)]
                    raw = [v for block in blocks for v in block[1]] + [block[2] for block in blocks]
                    inputs = make_input(raw,preprocessing)
                    limits.append(radius_limit(inputs,model,target,int(record["winner_"+side])))
                limit = min(limits)
                if (RADII[1] < limit) != bool(int(record["robust"])):
                    raise ValueError(f"{bank} source {record['source']} disagrees at the published radius")
                for j, radius in enumerate(RADII):
                    counts[j] += int(radius < limit)
                if bank=="sliding" and record["source"]=="6109":
                    print(f"Figure 1 radius supremum = {float(limit):.10f}",file=sys.stderr)
        print(",".join(map(str,[bank,len(records),*counts])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s4",type=Path,help="Extracted S4 directory containing source/ and results/.")
    evaluate(parser.parse_args().s4.resolve())
