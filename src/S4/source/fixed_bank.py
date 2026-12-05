"""Cross-representation replay on frozen sliding witnesses using independent colour-opponent filters."""

from fractions import Fraction as F
from pathlib import Path
import itertools, sys
import numpy as np
import pandas as pd
import native_model as m
from sliding import descriptor
from audit_sliding import direct
from audit_native import stats, make_input, decision


def filters():
    l = np.array([1, 1, 1])
    rg = np.array([1, -1, 0])
    yb = np.array([1, 1, -2])
    dc = np.ones(4)
    h = np.array([1, -1, 1, -1])
    v = np.array([1, 1, -1, -1])
    d = h * v
    rows = np.array(
        [
            np.kron(a, b)
            for a, b in [(dc, l), (dc, rg), (dc, yb), (h, l), (v, l), (d, l), (h, rg), (v, rg)]
        ]
    )
    return np.rint(128 * rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype("i4")


def main():
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--train-on", type=Path)
    args = cli.parse_args()
    out = args.out
    W = filters()
    if args.train_on is not None:
        (im, yy), (te, yt) = m.raw(args.train_on)
        f = descriptor(im, W)
        t = descriptor(te, W)
        pre = dict(mu=f.mean(0), sigma=np.maximum(f.std(0), 1e-9), W=W)
        np.savez_compressed(out / "fixed_preprocess.npz", **pre)
        x = m.input_int(f, pre)
        xt = m.input_int(t, pre)
        acc = []
        for n, method in [("affine", m.ridge), ("forest", m.votes)]:
            mod, ref = method(x, yy)
            s = m.scores(xt, mod)
            refpred = (
                (xt / m.D @ ref[1] + ref[0]).argmax(1)
                if n == "affine"
                else ref.predict(xt.astype("f4") / m.D)
            )
            np.savez_compressed(out / f"fixed_{n}_fourth.npz", **mod)
            acc.append(
                dict(
                    head=n,
                    n=len(yt),
                    correct=int(sum(s.argmax(1) == yt)),
                    float_differences=int(sum(refpred != s.argmax(1))),
                )
            )
        pd.DataFrame(acc).to_csv(out / "fixed_accuracy.csv", index=False, lineterminator="\n")
    pre = m.load(out / "fixed_preprocess.npz")
    models = {n: m.load(out / f"fixed_{n}_fourth.npz") for n in ("affine", "forest")}
    rr = pd.read_csv(out / "sliding_selected.csv")
    pixels = m.load(out / "sliding_witness_pixels.npz")
    outcomes = []
    for r in rr.itertuples():
        _, a, b = pixels[f"{r.head}_{r.source}"]
        k = r.cell
        ap, bp = (direct(x, np.eye(12, dtype="i8")) for x in (a, b))
        for x, y in zip(ap, bp):
            assert np.array_equal(x.sum(0), y.sum(0)) and np.array_equal(x.T @ x, y.T @ y)
            assert all(
                np.array_equal((x[:, [i]] * x).T @ x, (y[:, [i]] * y).T @ y) for i in range(12)
            )
        s1, s2 = ([stats(z @ W.T) for z in v] for v in (ap, bp))
        for g in range(4):
            assert all(np.array_equal(x, y) for x, y in zip(s1[g][0], s2[g][0])) and (
                k == g or s1[g][2] == s2[g][2]
            )
        qualifies = s1[k][2] > s2[k][2]
        x = [make_input(sum([q[1] for q in t], []) + [q[2] for q in t], pre) for t in (s1, s2)]
        for n, mod in models.items():
            raw = m.scores(np.array(x, dtype="i4"), mod)
            match = bool(
                qualifies
                and (raw.argmax(1) == [r.winner_a, r.winner_b]).all()
                and all((z == max(z)).sum() == 1 for z in raw)
            )
            robust = 0
            val = ""
            if match:
                w, lb = zip(*[decision(v, mod, 176 + k) for v in x])
                val = str(min(lb))
                robust = int(min(lb) > F(1, 10**8))
            outcomes.append(
                dict(
                    source=r.source,
                    source_head=r.head,
                    destination_head=n,
                    source_robust=int(r.robust),
                    native_tensors_checked=1,
                    target_increased=int(qualifies),
                    same_winners=int(match),
                    destination_robust=robust,
                    both_robust=int(r.robust) * robust,
                    destination_minimum=val,
                )
            )
    df = pd.DataFrame(outcomes)
    df.to_csv(out / "fixed_bank_cases.csv", index=False, lineterminator="\n")
    agg = (
        df.groupby(["source_head", "destination_head"])
        .agg(
            n=("source", "count"),
            source_robust=("source_robust", "sum"),
            tensors=("native_tensors_checked", "sum"),
            target_increased=("target_increased", "sum"),
            same_winners=("same_winners", "sum"),
            destination_robust=("destination_robust", "sum"),
            both_robust=("both_robust", "sum"),
        )
        .reset_index()
    )
    agg.to_csv(out / "fixed_bank_summary.csv", index=False, lineterminator="\n")
    print(agg.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
