"""Fit the predeclared category heads exclusively on the official training objects."""

from pathlib import Path
import argparse, json, math
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.utils.extmath import randomized_svd

D = 16384
C = 65536
PENALTIES = np.array([0.0001, 0.001, 0.01, 0.1, 1.0])
KINDS = ("affine", "polynomial", "full_affine")


def standard(x):
    return x.mean(0), np.maximum(x.std(0), 1e-6)


def fit_pre(low, tail):
    ml, sl = standard(low)
    mt, st = standard(tail)
    a = (low - ml) / sl
    u, s, v = randomized_svd(a, n_components=24, n_iter=5, random_state=20261204, flip_sign=True)
    return dict(ml=ml, sl=sl, mt=mt, st=st, v=v, sv=np.maximum(s / np.sqrt(len(low)), 1e-6))


def transform(pre, low, tail):
    low = (low - pre["ml"]) / pre["sl"]
    reduced = np.clip((low @ pre["v"].T) / pre["sv"], -6, 6) / np.sqrt(24)
    full = np.clip(low, -6, 6) / math.sqrt(low.shape[1])
    z = np.clip((tail - pre["mt"]) / pre["st"], -6, 6) / np.sqrt(tail.shape[1])
    return {"affine": reduced, "polynomial": reduced, "full_affine": full}, z


def design(x, kind):
    if kind != "polynomial":
        return x
    i, j = np.triu_indices(x.shape[1], 1)
    return np.column_stack((np.sqrt(2) * x, x * x, np.sqrt(2) * x[:, i] * x[:, j]))


def solve(des, y, penalties):
    m = des.mean(0)
    ym = y.mean(0)
    s = des - m
    e, V = eigh(s.T @ s / len(s), check_finite=False, driver="evd")
    rhs = V.T @ (s.T @ (y - ym) / len(y))
    models = []
    for lam in penalties:
        w = V @ (rhs / (np.maximum(e, 0)[:, None] + lam))
        models.append((w, ym - m @ w))
    return models


def expand(w, b, kind, d):
    if kind != "polynomial":
        return b, w.T.copy(), np.zeros((0, 0, 0))
    i, j = np.triu_indices(d, 1)
    q = np.zeros((len(b), d, d))
    ds = np.arange(d)
    q[:, ds, ds] = w[d : 2 * d].T
    q[:, i, j] = w[2 * d :].T / np.sqrt(2)
    q[:, j, i] = q[:, i, j]
    return b, (np.sqrt(2) * w[:d]).T, q


def quantize(b, l, q):
    return (
        np.rint(b * C).astype("i8"),
        (2 * np.rint(l * C / 2)).astype("i8"),
        np.rint(q * C).astype("i8"),
    )


def scores(n, b, l, q):
    out = b[None, :] * (D * D) + (n @ l.T) * D
    if q.size:
        for c in range(len(b)):
            out[:, c] += ((n @ q[c]) * n).sum(1)
    return out


def load(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    data = load(a.features / "train_c0.npz")
    low = data["low"].astype(float)
    tail = data["tail"].astype(float)
    y = data["label"]
    oh = np.eye(5)[y]
    ids = data["info"][:, 0]
    test = [load(a.features / f"test_c{cam}.npz") for cam in (0, 1)]
    cv = {
        (kind, use): np.zeros(len(PENALTIES), dtype=int)
        for kind in KINDS
        for use in (False, True)
    }
    foldrows = []
    for held in sorted(set(ids)):
        tr = ids != held
        va = ~tr
        pre = fit_pre(low[tr], tail[tr])
        xx, zz = transform(pre, low, tail)
        for (kind, use), counts in cv.items():
            mat = design(np.column_stack((xx[kind], zz)) if use else xx[kind], kind)
            for i, (w, b) in enumerate(solve(mat[tr], oh[tr], PENALTIES)):
                correct = int(((mat[va] @ w + b).argmax(1) == y[va]).sum())
                counts[i] += correct
                foldrows.append(
                    dict(
                        held_instance=int(held),
                        kind=kind,
                        tails=int(use),
                        penalty=PENALTIES[i],
                        n=int(va.sum()),
                        correct=correct,
                    )
                )
        print("training fold", held, flush=True)
    pd.DataFrame(foldrows).to_csv(a.out / "cv.csv", index=False)
    pre = fit_pre(low, tail)
    np.savez_compressed(a.out / "preprocess.npz", **pre)
    xt, zt = transform(pre, low, tail)
    testx = [transform(pre, t["low"].astype(float), t["tail"].astype(float)) for t in test]
    rows = []
    preds = []
    for (kind, use), counts in cv.items():
        alpha = PENALTIES[np.flatnonzero(counts == counts.max())[-1]]
        x = np.column_stack((xt[kind], zt)) if use else xt[kind]
        d = x.shape[1]
        wt, bt = solve(design(x, kind), oh, [alpha])[0]
        b, l, q = expand(wt, bt, kind, d)
        bi, li, qi = quantize(b, l, q)
        name = kind + ("_fourth" if use else "_lower")
        np.savez_compressed(a.out / (name + ".npz"), b=bi, l=li, q=qi, D=D, C=C, alpha=alpha)
        for cam, (tx, tz) in enumerate(testx):
            z = np.column_stack((tx[kind], tz)) if use else tx[kind]
            n = np.rint(z * D).astype("i8")
            sc = scores(n, bi, li, qi)
            f = design(z, kind) @ wt + bt
            direct = np.rint(f.argmax(1))
            deploy = sc.argmax(1)
            gt = test[cam]["label"]
            info = test[cam]["info"]
            maxn = int(abs(n).max())
            upper = (
                int(abs(bi).max()) * D**2
                + int(abs(li).sum(1).max()) * D * maxn
                + (int(abs(qi).sum((1, 2)).max()) * maxn * maxn if qi.size else 0)
            )
            assert upper < 2**62
            rows.append(
                dict(
                    model=name,
                    cam=cam,
                    penalty=float(alpha),
                    cv_correct=int(counts.max()),
                    cv_total=len(low),
                    correct=int(sum(deploy == gt)),
                    n=len(gt),
                    float_disagrees=int(sum(direct != deploy)),
                    ties=int(((sc == sc.max(1, keepdims=True)).sum(1) > 1).sum()),
                    max_abs_score_bound=upper,
                )
            )
            if use:
                np.savez_compressed(
                    a.out / (name + f"_c{cam}.npz"),
                    n=n.astype("i4"),
                    scores=sc,
                    info=info,
                    frame=test[cam]["frame"],
                    label=gt,
                )
            for yy, ii in sorted(set(zip(gt, info[:, 0]))):
                unit = (gt == yy) & (info[:, 0] == ii)
                preds.append(
                    dict(
                        model=name,
                        cam=cam,
                        category=int(yy),
                        instance=int(ii),
                        correct=int(sum(deploy[unit] == gt[unit])),
                        n=int(unit.sum()),
                    )
                )
    rr = pd.DataFrame(rows)
    rr.to_csv(a.out / "accuracy.csv", index=False)
    pd.DataFrame(preds).to_csv(a.out / "accuracy_objects.csv", index=False)
    print(rr.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
