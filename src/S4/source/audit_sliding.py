"""Independent native integer replay of dense overlapping filters and class decisions."""

from pathlib import Path
from fractions import Fraction as F
import itertools, sys
import numpy as np
import pandas as pd
from audit_native import stats, make_input, decision

ROOT = Path(sys.argv[1])


def load(fn):
    with np.load(ROOT / fn) as f:
        return dict(f)


def direct(img, W):
    out = []
    for r, c in itertools.product((0, 16), repeat=2):
        ps = [
            img[i : i + 2, j : j + 2].flatten()
            for i in range(r, r + 15)
            for j in range(c, c + 15)
        ]
        out.append(np.asarray(ps, dtype="i8") @ W.T)
    return out


def moment_test(pix, rec, W):
    o, a, b = pix
    k = int(rec.cell)
    v1 = direct(a, W)
    v2 = direct(b, W)
    n = 225
    s1 = [stats(y) for y in v1]
    s2 = [stats(y) for y in v2]
    for j in range(4):
        assert all(np.array_equal(x, y) for x, y in zip(s1[j][0], s2[j][0]))
        if j != k:
            assert s1[j][2] == s2[j][2]
    delta = (a.astype("i8") - b.astype("i8")).reshape(-1, 3)
    nonzero = delta[np.any(delta != 0, axis=1)]
    assert len(nonzero) == 4
    dd = nonzero[np.argmin((nonzero**2).sum(1))]
    total = 0
    for i in range(4):
        h = W[:, 3 * i : 3 * i + 3] @ dd
        total += 576 * n**4 * sum(int(t) ** 2 for t in h) ** 2
    assert total > 0 and total == s1[k][3] - s2[k][3] and s1[k][2] > s2[k][2]
    err = lambda u, v: int(((u.astype("i8") - v.astype("i8")) ** 2).sum())
    assert (rec.sse_a, rec.sse_b, rec.sse_pair) == (err(o, a), err(o, b), err(a, b))
    assert (
        max(rec.sse_a, rec.sse_b) * 1000 <= 3072 * 255**2
        and rec.sse_pair * 10000 <= 3072 * 255**2
    )
    return s1, s2, total


def main():
    pre = load("sliding_preprocess.npz")
    W = pre["W"].astype("i8")
    mods = {n: load(f"sliding_{n}_fourth.npz") for n in ("affine", "forest")}
    log = []
    for mode, csv, npz in [
        ("blind_control", "sliding_blind_controls.csv", "sliding_blind_control_pixels.npz"),
        ("decision", "sliding_selected.csv", "sliding_witness_pixels.npz"),
    ]:
        packs = load(npz)
        for rec in pd.read_csv(ROOT / csv).itertuples():
            key = str(rec.source) if mode == "blind_control" else f"{rec.head}_{rec.source}"
            a, b, total = moment_test(packs[key], rec, W)
            row = dict(
                mode=mode,
                source=rec.source,
                head="" if mode == "blind_control" else rec.head,
                cell=rec.cell,
                third_tensor_entries_checked=2048,
                ratio_a=str(a[rec.cell][2]),
                ratio_b=str(b[rec.cell][2]),
                radial_fourth_gain=str(total),
                psnr_source_worst=10 * np.log10(3072 * 255**2 / max(rec.sse_a, rec.sse_b)),
                psnr_twins=10 * np.log10(3072 * 255**2 / rec.sse_pair),
            )
            if mode == "decision":
                xx = [
                    make_input(sum([q[1] for q in t], []) + [q[2] for q in t], pre)
                    for t in (a, b)
                ]
                assert all(i == 176 + rec.cell or e == f for i, (e, f) in enumerate(zip(*xx)))
                w, bounds = zip(*[decision(x, mods[rec.head], 176 + rec.cell) for x in xx])
                assert w == (rec.winner_a, rec.winner_b) and min(bounds) == F(
                    min(rec.margin_a_n, rec.margin_b_n), rec.margin_den
                )
                assert bool(rec.robust) == (min(bounds) > F(1, 10**8))
                row.update(robust=rec.robust, margin=str(min(bounds)))
            log.append(row)
    pd.DataFrame(log).to_csv(ROOT / "sliding_independent_replay.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(log).groupby("mode").size(), flush=True)


if __name__ == "__main__":
    main()
