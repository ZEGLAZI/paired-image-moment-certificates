"""Recount physical units and independently replay all reported six-illumination positives."""

import itertools
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from flint import fmpq_mat

ROOT = Path(sys.argv[1])
D = 16384
C = 65536
KEY = ["category", "instance", "elevation", "azimuth", "a", "b"]
DISC = {0, 8, 16, 24, 32}
HELD = {4, 12, 20, 28}


def vertices_min(mat):
    best = min(mat[i][i] for i in range(len(mat)))
    if min(map(min, mat)) == best:
        return best
    for size in range(2, len(mat) + 1):
        for face in itertools.combinations(range(len(mat)), size):
            arr = [[mat[i][j] for j in face] + [-1] for i in face] + [[1] * size + [0]]
            mm = fmpq_mat(len(arr), len(arr), [str(t) for r in arr for t in r])
            if not mm.det():
                continue
            sol = mm.inv() * fmpq_mat(size + 1, 1, [0] * size + [1])
            val = F(str(sol[size, 0]))
            if all(sol[i, 0] >= 0 for i in range(size)):
                best = min(best, val)
    return best


def replay(n, weights, target, cases, info):
    b = weights["b"]
    l = weights["l"]
    q = weights["q"]
    loc = n.shape[1] - 8 + target
    records = []
    for row, w in cases:
        donors = n.copy()
        donors[:, loc] = n[row, loc]
        d = donors.shape[1]
        free = [i for i in range(d) if i != loc]
        for j in range(len(b)):
            if j == w:
                continue
            g = l[w] - l[j]
            h = q[w] - q[j] if q.size else None
            bb = int(b[w] - b[j])

            def evaluate(t, den):
                return F(
                    bb * den**2 + int(g @ t) * den + (int(t @ (h @ t)) if h is not None else 0),
                    C * den**2,
                )

            v = [evaluate(t, D) for t in donors]
            if h is None:
                bound = min(v) - F(sum(abs(int(g[k])) for k in free), 1000 * C)
            else:
                M = [
                    [
                        2 * evaluate(x + y, 2 * D) - (v[i] + v[jj]) / 2
                        for jj, y in enumerate(donors)
                    ]
                    for i, x in enumerate(donors)
                ]
                e = F(
                    max(sum(abs(int(z)) for z in (D * g + 2 * h @ t)[free]) for t in donors),
                    1000 * C * D,
                )
                e += F(sum(abs(int(h[t, s])) for t in free for s in free), 1000000 * C)
                bound = min(map(min, M)) - e
                if bound <= F(1, 10**8):
                    bound = vertices_min(M) - e
            assert bound > F(1, 10**8), (info, w, j, bound)
            records.append(bound)
    return min(records)


def main():
    out = ROOT / "audit"
    summ = []
    locked = []
    verification = []
    for model in ("affine_fourth", "polynomial_fourth", "full_affine_fourth"):
        ds = []
        withparams = np.load(ROOT / "models" / (model + ".npz"))
        for cam in (0, 1):
            pairs = pd.read_csv(out / f"{model}_c{cam}_pairs.csv.gz")
            tar = pd.read_csv(out / f"{model}_c{cam}_targets.csv.gz")
            ts = tar.merge(pairs[KEY + ["wa", "wb"]], on=KEY, validate="many_to_one")
            ds.append(ts)
            p = ts[ts.six == "yes"]
            two = ts[ts.two == "yes"]
            sw = ts[ts.swap > 1e-8]
            summ.append(
                dict(
                    model=model,
                    camera=cam,
                    total_light_pairs=16875,
                    correct_error=len(pairs),
                    swap_pairs=len(sw[KEY].drop_duplicates()),
                    two_pairs=len(two[KEY].drop_duplicates()),
                    six_pairs=len(p[KEY].drop_duplicates()),
                    six_tests=len(p),
                    six_objects=len(p[["category", "instance"]].drop_duplicates()),
                    six_box_certified=len(ts[ts.box6][KEY].drop_duplicates()),
                    two_box_certified=len(ts[ts.box2][KEY].drop_duplicates()),
                    overlap_total=int(ts.overlap.sum()),
                    face_checks_in_positive=int(p.face_checks.sum()),
                )
            )
            with np.load(ROOT / "models" / f"{model}_c{cam}.npz") as ff:
                info = ff["info"]
                cat = ff["label"]
                feat = ff["n"].astype("i8")
                sc = ff["scores"]
                for i in range(len(withparams["b"])):
                    line = withparams["b"][i] * D**2 + feat @ withparams["l"][i] * D
                    if withparams["q"].size:
                        line += np.einsum("ij,ij->i", feat @ withparams["q"][i], feat)
                    assert np.array_equal(line, sc[:, i])
                for row in p.itertuples():
                    ids = np.flatnonzero(
                        (cat == row.category)
                        & (info[:, 0] == row.instance)
                        & (info[:, 1] == row.elevation)
                        & (info[:, 2] == row.azimuth)
                    )
                    ids = ids[np.argsort(info[ids, 3])]
                    assert (
                        len(ids) == 6
                        and sc[ids[row.a]].argmax() == row.wa
                        and sc[ids[row.b]].argmax() == row.wb
                    )
                    frac = replay(
                        feat[ids],
                        withparams,
                        row.target,
                        [(row.a, row.wa), (row.b, row.wb)],
                        row.Index,
                    )
                    verification.append(
                        dict(
                            model=model,
                            camera=cam,
                            **{k: getattr(row, k) for k in KEY},
                            target=row.target,
                            lower_numerator=str(frac.numerator),
                            lower_denominator=str(frac.denominator),
                            lower=float(frac),
                        )
                    )
        L, R = ds
        for c, i in itertools.product(range(5), (0, 1, 2, 3, 5)):
            rec = dict(
                model=model,
                category=c,
                instance=i,
                nominated=0,
                stereo=0,
                held_nearest=0,
                held_any=0,
                swap_stereo=0,
                ig_stereo=0,
            )
            choices = L[
                (L.category == c) & (L.instance == i) & (L.azimuth.isin(DISC)) & (L.six == "yes")
            ].sort_values(KEY + ["target"])
            if len(choices):
                r = choices.iloc[0]
                rec.update(
                    nominated=1,
                    **{
                        k: int(r[k])
                        for k in ["a", "b", "wa", "wb", "elevation", "azimuth", "target"]
                    },
                )
                z = L
                for key in KEY:
                    z = z[z[key] == r[key]]

                def top(name):
                    return int(
                        z.sort_values([name, "target"], ascending=[False, True]).iloc[0].target
                    )

                mask = (
                    (R.category == c)
                    & (R.instance == i)
                    & (R.a == r.a)
                    & (R.b == r.b)
                    & (R.wa == r.wa)
                    & (R.wb == r.wb)
                    & (R.six == "yes")
                )
                same = R[mask & (R.elevation == r.elevation) & (R.azimuth == r.azimuth)]
                nearest = min(
                    HELD, key=lambda az: (min(abs(az - r.azimuth), 36 - abs(az - r.azimuth)), az)
                )
                H = R[mask & R.azimuth.isin(HELD) & (R.target == r.target)]
                rec.update(
                    stereo=int(any(same.target == r.target)),
                    held_nearest=int(any((H.elevation == r.elevation) & (H.azimuth == nearest))),
                    held_any=int(len(H) > 0),
                    swap_target=top("swap"),
                    ig_target=top("gradient"),
                    swap_stereo=int(any(same.target == top("swap"))),
                    ig_stereo=int(any(same.target == top("gradient"))),
                )
            locked.append(rec)
    for name, rows in [
        ("norb_summary", summ),
        ("norb_locked_stereo", locked),
        ("norb_independent_replay", verification),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
    print(pd.DataFrame(summ).to_string(index=False))
    print(
        pd.DataFrame(locked)
        .groupby("model")[
            ["nominated", "stereo", "held_nearest", "held_any", "swap_stereo", "ig_stereo"]
        ]
        .sum()
    )


if __name__ == "__main__":
    main()
