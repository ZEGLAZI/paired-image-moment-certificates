"""Recompute all selected CIFAR-10 evidence from native pixels using rational arithmetic."""

from fractions import Fraction as F
import itertools, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
D = 2**14
C = 2**16


def data(name):
    with np.load(ROOT / name) as f:
        return dict(f)


def cells(img, W):
    out = []
    for r, c in itertools.product((0, 16), repeat=2):
        p = [
            img[u : u + 2, v : v + 2, :].flatten().astype("i8")
            for u in range(r, r + 16, 2)
            for v in range(c, c + 16, 2)
        ]
        out.append(np.array(p) @ W.T)
    return out


def stats(y):
    """Compute full first, second, and third tensor and normalized radial fourth."""
    n = len(y)
    m = y.sum(0)
    uv = y.T @ y
    if n * int(abs(y).max()) ** 3 < 2**61:
        third = np.einsum("pi,pj,pk->ijk", y, y, y, dtype="i8")
    else:
        z = y.astype(object)
        third = np.stack([(z[:, [i]] * z).T @ z for i in range(8)])
    v = n * y - m
    rad = [sum(int(t) ** 2 for t in a) for a in v]
    q1 = sum(rad)
    q2 = sum(e**2 for e in rad)
    ratio = F(n * q2, q1**2) if q1 else F(1)
    cov = n * uv - np.outer(m, m)
    feat = [F(int(z), n) for z in m] + [
        F(int(cov[i, j]), n * n) for i in range(8) for j in range(i, 8)
    ]
    return (m, uv, third), feat, ratio, q2


def make_input(f, pre):
    def one(j, a):
        z = (a - F(float(pre["mu"][j]))) / F(float(pre["sigma"][j]))
        z = min(max(z, -6), 6)
        scale = F(float(176**-0.5) if j < 176 else 0.5)
        return round(z * scale * D)

    return [one(j, a) for j, a in enumerate(f)]


def decision(x, mod, target):
    if "l" in mod:
        totals = [
            D * int(mod["b"][k]) + sum(int(a) * int(v) for a, v in zip(x, mod["l"][:, k]))
            for k in range(10)
        ]
        w = totals.index(max(totals))
        assert totals.count(totals[w]) == 1
        bounds = [
            F(totals[w] - totals[k], D * C)
            - F(
                sum(
                    abs(int(a) - int(b))
                    for j, (a, b) in enumerate(zip(mod["l"][:, w], mod["l"][:, k]))
                    if j != target
                ),
                1000 * C,
            )
            for k in range(10)
            if k != w
        ]
        return w, min(bounds)
    left, right, axis, thr, v = map(mod.get, ["left", "right", "axis", "thr", "vote"])
    chosen = []
    for i in mod["roots"]:
        while axis[i] >= 0:
            i = left[i] if 2 * x[axis[i]] <= int(thr[i]) else right[i]
        chosen.append(int(i))
    votes = v[chosen].sum(0)
    w = int(votes.argmax())
    assert sum(votes == votes[w]) == 1
    low = [1000 * int(a) - D for a in x]
    hi = [1000 * int(a) + D for a in x]
    low[target] = hi[target] = 1000 * x[target]

    def leaves(i, limits):
        f = int(axis[i])
        if f < 0:
            return [i]
        l, r = limits.get(f, (2 * low[f], 2 * hi[f]))
        t = int(thr[i]) * 1000
        # Split thresholds and initial closed endpoints are integers in this scale.
        # Moving a strict lower face up by half a unit preserves every reachable leaf.
        vs = []
        if l <= t:
            new = limits.copy()
            new[f] = (l, min(r, t))
            vs += leaves(int(left[i]), new)
        if r > t:
            new = limits.copy()
            new[f] = (max(l, t + F(1, 2)), r)
            vs += leaves(int(right[i]), new)
        return vs

    lower = np.zeros(10, dtype="i8")
    for root in mod["roots"]:
        ix = leaves(int(root), {})
        vv = v[ix]
        lower += (vv[:, [w]] - vv).min(axis=0)
    return w, F(int(min(np.delete(lower, w))), 64 * C)


def fourth_identity(pix, W, k):
    blocks = []
    r0, c0 = 16 * (k // 2), 16 * (k % 2)
    for r, c in itertools.product(range(0, 16, 4), repeat=2):
        blocks.append(
            [
                pix[r0 + r + i : r0 + r + i + 2, c0 + c + j : c0 + c + j + 2]
                .flatten()
                .astype("i8")
                for i, j in itertools.product((0, 2), repeat=2)
            ]
        )
    return np.array(blocks)


def main():
    pre = data("native_preprocess.npz")
    W = pre["W"].astype("i8")
    pix = data("native_witness_pixels.npz")
    models = {n: data(f"native_{n}_fourth.npz") for n in ("affine", "forest")}
    rows = pd.read_csv(ROOT / "native_selected.csv")
    logs = []
    for r in rows.itertuples():
        orig, a, b = pix[f"{r.head}_{r.source}"]
        cs = [cells(x, W) for x in (a, b)]
        st = [[stats(y) for y in u] for u in cs]
        k = r.cell
        for j in range(4):
            assert all(np.array_equal(aa, bb) for aa, bb in zip(st[0][j][0], st[1][j][0]))
            if j != k:
                assert st[0][j][2] == st[1][j][2]
        assert st[0][k][2] > st[1][k][2]
        sum_gain = 0
        for u, v in zip(fourth_identity(a, W, k), fourth_identity(b, W, k)):
            if np.array_equal(u, v):
                continue
            ds = (u - v) @ W.T
            norms = sorted(sum(int(q) ** 2 for q in z) for z in ds)
            assert norms[0] == norms[1] and norms[2] == norms[3] == 9 * norms[0]
            sum_gain += 576 * (64**4) * norms[0] ** 2
        assert sum_gain == st[0][k][3] - st[1][k][3]
        f = [sum([s[1] for s in u], []) + [s[2] for s in u] for u in st]
        z1, z2 = [make_input(x, pre) for x in f]
        assert all(i == 176 + k or u == v for i, (u, v) in enumerate(zip(z1, z2)))
        states = [decision(z, models[r.head], 176 + k) for z in (z1, z2)]
        assert states[0][0] == r.winner_a and states[1][0] == r.winner_b
        assert min(u[1] for u in states) == F(min(r.margin_a_n, r.margin_b_n), r.margin_den)
        assert bool(r.robust) == (min(u[1] for u in states) > F(1, 10**8))
        err = lambda x, y: int(((x.astype("i8") - y.astype("i8")) ** 2).sum())
        assert (r.sse_a, r.sse_b, r.sse_pair) == (err(orig, a), err(orig, b), err(a, b))
        assert (
            max(r.sse_a, r.sse_b) * 1000 <= 3072 * 255**2 and r.sse_pair * 10000 <= 3072 * 255**2
        )
        logs.append(
            dict(
                source=r.source,
                head=r.head,
                cohort=r.cohort,
                cell=k,
                third_tensor_entries_checked=4 * 8**3,
                radial_fourth_gain=str(sum_gain),
                ratio_a=str(st[0][k][2]),
                ratio_b=str(st[1][k][2]),
                robust=r.robust,
                margin=str(min(u[1] for u in states)),
                psnr_source_worst=10 * np.log10(3072 * 255**2 / max(r.sse_a, r.sse_b)),
                psnr_twins=10 * np.log10(3072 * 255**2 / r.sse_pair),
            )
        )
    pd.DataFrame(logs).to_csv(ROOT / "native_independent_replay.csv", index=False, lineterminator="\n")
    print(
        "Native pairs replayed:", len(logs), "robust:", sum(r["robust"] for r in logs), flush=True
    )


if __name__ == "__main__":
    main()
