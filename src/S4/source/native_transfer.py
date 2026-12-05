"""Frozen, post hoc cross-head and cross-stride test on unchanged chosen image pairs."""

from pathlib import Path
import itertools, sys
from fractions import Fraction as F
import numpy as np
import pandas as pd
from audit_native import stats, make_input, decision, cells
from audit_sliding import direct

root = Path(sys.argv[1])


def load(p):
    with np.load(root / p) as f:
        return dict(f)


variants = list(itertools.product(("native", "sliding"), ("affine", "forest")))
pre = {v: load(f"{v}_preprocess.npz") for v in ("native", "sliding")}
models = {v: load(f"{v[0]}_{v[1]}_fourth.npz") for v in variants}


def main():
    rows = []
    for src, head in variants:
        sel = pd.read_csv(root / f"{src}_selected.csv")
        ss = sel[(sel.cohort == "blind") & (sel["head"] == head)]
        pix = load(f"{src}_witness_pixels.npz")
        for r in ss.itertuples():
            _, a, b = pix[f"{head}_{r.source}"]
            k = r.cell
            for dst in ("native", "sliding"):
                get = cells if dst == "native" else direct
                W = pre[dst]["W"].astype("i8")
                aa, bb = ([stats(z) for z in get(x, W)] for x in (a, b))
                match = (
                    all(
                        all(np.array_equal(u, v) for u, v in zip(aa[i][0], bb[i][0]))
                        and (i == k or aa[i][2] == bb[i][2])
                        for i in range(4)
                    )
                    and aa[k][2] > bb[k][2]
                )
                if match:
                    xx = [
                        make_input(sum([q[1] for q in t], []) + [q[2] for q in t], pre[dst])
                        for t in (aa, bb)
                    ]
                    assert all(i == 176 + k or e == f for i, (e, f) in enumerate(zip(*xx)))
                for other in ("affine", "forest"):
                    if (src, head) == (dst, other):
                        continue
                    rec = dict(
                        source_bank=src,
                        source_head=head,
                        destination_bank=dst,
                        destination_head=other,
                        source=r.source,
                        target=k,
                        true_class=r.label,
                        source_robust=int(r.robust),
                        matching=int(match),
                        same_winners=0,
                        destination_robust=0,
                        both_robust=0,
                    )
                    if match:
                        # Verify strict winners first because exact centre ties can occur in a transferred model.
                        from native_model import scores

                        centre = scores(np.asarray(xx, dtype="i4"), models[(dst, other)])
                        strict = all(sum(x == max(x)) == 1 for x in centre)
                        wins = tuple(centre.argmax(1))
                        if strict and wins == (r.winner_a, r.winner_b):
                            ww, bd = zip(
                                *[decision(x, models[(dst, other)], 176 + k) for x in xx]
                            )
                            assert ww == wins
                            robust = int(min(bd) > F(1, 10**8))
                            rec.update(
                                same_winners=1,
                                destination_robust=robust,
                                both_robust=robust * int(r.robust),
                                destination_minimum=str(min(bd)),
                            )
                    rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(root / "frozen_transfer_cases.csv", index=False, lineterminator="\n")
    rr = (
        df.groupby(["source_bank", "source_head", "destination_bank", "destination_head"])
        .agg(
            source_cases=("source", "count"),
            source_robust=("source_robust", "sum"),
            matched=("matching", "sum"),
            same_winners=("same_winners", "sum"),
            destination_robust=("destination_robust", "sum"),
            both_robust=("both_robust", "sum"),
        )
        .reset_index()
    )
    rr.to_csv(root / "frozen_transfer_summary.csv", index=False, lineterminator="\n")
    print(rr.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
