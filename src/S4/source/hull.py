"""Certified paired scalar attribution on observed multi-illumination feature hulls."""

from pathlib import Path
import argparse, itertools
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from flint import fmpq, fmpq_mat

D = 16384
C = 65536
DEN = C * D**2
GUARD = fmpq(DEN, 10**8)
MINSCORE = DEN // 10**8 + 1
NAMES = ("affine_fourth", "polynomial_fourth", "full_affine_fourth")


def load(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def simplexmin(B):
    """Global minimum and one minimizing point, using exact rational face systems."""
    m = len(B)
    best = fmpq(int(B[0, 0]))
    point = [fmpq(int(i == 0)) for i in range(m)]
    for i in range(1, m):
        val = fmpq(int(B[i, i]))
        if val < best:
            best = val
            point = [fmpq(int(k == i)) for k in range(m)]
    for n in range(2, m + 1):
        for face in itertools.combinations(range(m), n):
            mat = B[np.ix_(face, face)]
            if int(mat.min()) >= best:
                continue
            M = fmpq_mat(
                n + 1,
                n + 1,
                [v for i in range(n) for v in [*map(int, mat[i]), -1]] + [1] * n + [0],
            )
            rhs = fmpq_mat(n + 1, 1, [0] * n + [1])
            try:
                res = M.solve(rhs)
            except ZeroDivisionError:
                continue
            if res[n, 0] >= best or any(res[i, 0] < 0 for i in range(n)):
                continue
            best = res[n, 0]
            point = [fmpq(0) for i in range(m)]
            for i, j in enumerate(face):
                point[j] = res[i, 0]
    return best, point


def box_margin(v, w, j, b, l, q, k):
    """Independent interval baseline on the same donors. Affine case is exact."""
    dl = l[w] - l[j]
    db = int(b[w] - b[j])
    lo = v.min(0)
    hi = v.max(0)
    if q is None:
        val = db * D**2 + D * int(np.where(dl >= 0, lo, hi) @ dl)
        loss = fmpq(D * D * (int(abs(dl).sum()) - abs(int(dl[k]))), 1000)
        return fmpq(val) - loss
    Q = q[w] - q[j]
    low = [int(a) * 1000 - D for a in lo]
    high = [int(a) * 1000 + D for a in hi]
    low[k] = high[k] = int(v[0, k]) * 1000
    val = db * (1000 * D) ** 2 + 1000 * D * sum(
        int(d) * (u if d >= 0 else v) for d, u, v in zip(dl, low, high)
    )
    for i in range(len(low)):
        a, aa = low[i], high[i]
        ends = (a * a, aa * aa)
        floor = 0 if a <= 0 <= aa else min(ends)
        diag = int(Q[i, i])
        val += diag * (floor if diag >= 0 else max(ends))
        for j in range(i):
            d = 2 * int(Q[i, j])
            p = (a * low[j], a * high[j], aa * low[j], aa * high[j])
            val += d * (min(p) if d >= 0 else max(p))
    return fmpq(val, 10**6)


def one_margin(v, w, j, b, l, q, k):
    dl = l[w] - l[j]
    db = int(b[w] - b[j])
    lin = v @ (dl // 2)
    B = db * D**2 + D * (lin[:, None] + lin[None, :])
    Q = None if q is None else q[w] - q[j]
    if Q is None:
        g = int(abs(dl).sum()) - abs(int(dl[k]))
        vmin = fmpq(int(np.diag(B).min()))
        pen = fmpq(D**2 * g, 1000)
        return vmin - pen, "affine", vmin
    qv = v @ Q
    B = B + qv @ v.T
    assert np.array_equal(B, B.T)
    grad = abs(D * dl + 2 * qv)
    g = int((grad.sum(1) - grad[:, k]).max())
    qa = abs(Q)
    h = int(qa.sum() - 2 * qa[k].sum() + qa[k, k])
    pen = fmpq(D * g, 1000) + fmpq(D**2 * h, 10**6)
    bern = fmpq(int(B.min()))
    if bern - pen > GUARD:
        return bern - pen, "bernstein", bern
    exact, _ = simplexmin(B)
    return exact - pen, "faces", exact


def projection_box(b, l, q, n, a, ds, k, w):
    vals = n[list(ds)].copy()
    vals[:, k] = n[a, k]
    return min(box_margin(vals, w, j, b, l, q, k) for j in range(len(b)) if j != w)


def run_job(arg):
    root, name, cam = arg
    root = Path(root)
    params = load(root / "models" / (name + ".npz"))
    b, l, q = params["b"], params["l"], params["q"]
    q = q if q.size else None
    dat = load(root / "models" / (name + f"_c{cam}.npz"))
    ns = dat["n"].astype("i8")
    sc = dat["scores"]
    ww = sc.argmax(1)
    actual = dat["label"]
    info = dat["info"]
    frame = dat["frame"]
    out = root / "audit"
    out.mkdir(exist_ok=True, parents=True)
    groups = {}
    for i, (label, meta) in enumerate(zip(actual, info)):
        key = (int(label), *map(int, meta[:3]))
        groups.setdefault(key, {})[int(meta[3])] = i
    assert len(groups) == 1125 and all(len(g) == 6 for g in groups.values())
    cases = []
    candidates = []
    lights = tuple(range(6))
    for ids, g in sorted(groups.items()):
        cat, who, el, az = ids
        idx = [g[x] for x in lights]
        n = ns[idx]
        scores = sc[idx]
        wins = ww[idx]
        d = n.shape[1]
        if len(set(wins)) < 2 or cat not in wins:
            continue
        base = dict(model=name, cam=cam, category=cat, instance=who, elevation=el, azimuth=az)
        eligible = []
        for a, bp in itertools.combinations(lights, 2):
            if wins[a] == wins[bp] or cat not in (wins[a], wins[bp]):
                continue
            assert (scores[a] == scores[a].max()).sum() == 1 and (
                scores[bp] == scores[bp].max()
            ).sum() == 1
            eligible.append((a, bp))
            cases.append(
                dict(
                    **base,
                    a=a,
                    b=bp,
                    wa=wins[a],
                    wb=wins[bp],
                    row_a=idx[a],
                    row_b=idx[bp],
                    frame_a=frame[idx[a]],
                    frame_b=frame[idx[bp]],
                )
            )
        for i in range(8):
            k = d - 8 + i
            dd = n[:, k, None] - n[None, :, k]
            der = np.broadcast_to(D * l[:, k], (6, len(b))) + (
                2 * n @ q[:, :, k].T if q is not None else 0
            )
            cs = scores[None, :, :] + dd[:, :, None] * der[None, :, :]
            if q is not None:
                cs += dd[:, :, None] ** 2 * q[:, k, k][None, None, :]
            mm = []
            for a, w in enumerate(wins):
                delta = cs[a, :, [w]].ravel()[:, None] - cs[a]
                delta[:, w] = np.iinfo(np.int64).max
                mm.append(delta.min(1))
            mm = np.array(mm)

            @lru_cache(maxsize=None)
            def branch(a, ds):
                w = wins[a]
                v = n[list(ds)].copy()
                v[:, k] = n[a, k]
                if min(mm[a, list(ds)]) < MINSCORE:
                    return "vertex", float(min(mm[a, list(ds)]) / DEN), 0
                lower = None
                nc = 0
                bad = False
                ambig = False
                for j in range(len(b)):
                    if j == w:
                        continue
                    lo, method, ctr = one_margin(v, w, j, b, l, q, k)
                    nc += int(method == "faces")
                    lower = lo if lower is None else min(lower, lo)
                    if ctr <= GUARD:
                        bad = True
                    if lo <= GUARD:
                        ambig = True
                return (
                    ("centre_failure" if bad else ("bound_open" if ambig else "yes")),
                    float(lower / DEN),
                    nc,
                )

            @lru_cache(maxsize=None)
            def box(a, ds):
                return bool(projection_box(b, l, q, n, a, ds, k, wins[a]) > GUARD)

            for a, bp in eligible:
                ds = (a, bp)
                wa = wins[a]
                wb = wins[bp]
                cross = int(min(mm[a, bp], mm[bp, a]))
                overlap = bool(np.max(np.delete(abs(n[a] - n[bp]), k)) * 1000 <= 2 * D)
                dz = int(n[a, k] - n[bp, k])
                grad = abs(dz * int(der[a, wa] - der[a, wb] + der[bp, wa] - der[bp, wb]))
                row = dict(
                    **base,
                    a=a,
                    b=bp,
                    target=i,
                    swap=cross / DEN,
                    gradient=grad / (2 * DEN),
                    overlap=int(overlap),
                    two="vertex",
                    six="vertex",
                    lower=np.nan,
                    box2=False,
                    box6=False,
                    face_checks=0,
                )
                if cross >= MINSCORE:
                    for tag, donors in [("two", ds), ("six", lights)]:
                        aa, ab = branch(a, donors), branch(bp, donors)
                        sts = (aa[0], ab[0])
                        state = next(
                            (x for x in ("vertex", "centre_failure", "bound_open") if x in sts),
                            "yes",
                        )
                        row[tag] = state
                        if tag == "six":
                            row["lower"] = min(aa[1], ab[1])
                            row["face_checks"] = aa[2] + ab[2]
                        if state == "yes" or (
                            name == "polynomial_fourth" and state == "bound_open"
                        ):
                            row["box2" if tag == "two" else "box6"] = box(a, donors) and box(
                                bp, donors
                            )
                candidates.append(row)
    pd.DataFrame(cases).to_csv(out / (name + f"_c{cam}_pairs.csv.gz"), index=False)
    results = pd.DataFrame(candidates)
    results.to_csv(out / (name + f"_c{cam}_targets.csv.gz"), index=False)
    return (
        name,
        cam,
        len(cases),
        int((results.six == "yes").sum()),
        int(results.box2.sum()),
        int(results.box6.sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--workers", type=int, default=3)
    o = p.parse_args()
    with ProcessPoolExecutor(o.workers) as pool:
        for r in pool.map(
            run_job, [(str(o.results), name, cam) for name in NAMES for cam in (0, 1)]
        ):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
