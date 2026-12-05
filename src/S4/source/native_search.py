"""Finite catalogue of native image pairs, stratified source selection, and decision certificates."""

import argparse, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from native_model import D, C, raw, patches, restore, groups, scores, input_int, load

A = np.array([-5, 0, 0, 5])
B = np.array([-4, -3, 3, 4])
HEADS = ("affine", "forest")
IJ = np.array(list(itertools.combinations(range(4), 2)))


def recipes(cell, W):
    cell = cell.astype("i4")
    p = np.rint(cell.mean(1)).astype("i4")
    cap = np.minimum(p, 255 - p) // 5
    dif = cell[:, IJ[:, 1]] - cell[:, IJ[:, 0]]
    dire = dif[np.arange(16), np.argmax((dif * dif).sum(2), axis=1)]
    for orient, d in enumerate((dire, np.tile(W[-1], (16, 1)))):
        orient_sign = np.sign(d[np.arange(16), np.argmax(abs(d), axis=1)])
        d = d * orient_sign[:, None]
        proj = (cell * d[:, None, :]).sum(2)
        order = np.argsort(np.argsort(proj, axis=1, kind="stable"), axis=1, kind="stable")
        for amp in (1, 2, 4, 6):
            delta = np.rint(amp * d / np.maximum(abs(d).max(1), 1)[:, None]).astype("i4")
            delta = np.clip(delta, -cap, cap)
            u = p[:, None, :] + A[order][:, :, None] * delta[:, None, :]
            v = p[:, None, :] + B[order][:, :, None] * delta[:, None, :]
            ea = ((u - cell) ** 2).sum((1, 2))
            eb = ((v - cell) ** 2).sum((1, 2))
            ep = ((u - v) ** 2).sum((1, 2))
            rank = np.argsort(ea + eb, kind="stable")
            for size in (1, 4, 8, 16):
                ix = rank[:size]
                s1 = int(ea[ix].sum())
                s2 = int(eb[ix].sum())
                sp = int(ep[ix].sum())
                if max(s1, s2) * 1000 > 3072 * 255**2 or sp * 10000 > 3072 * 255**2 or sp == 0:
                    continue
                xx = cell.copy()
                vv = cell.copy()
                xx[ix] = u[ix]
                vv[ix] = v[ix]
                yield (orient, amp, size, s1, s2, sp), xx.astype("u1"), vv.astype("u1"), delta[ix]


def bound(x, k, model, w):
    if "l" in model:
        L = model["l"][:, w, None] - model["l"]
        sc = scores(x[None, :], model)[0]
        penalty = abs(L).sum(0) - abs(L[k])
        # Integer numerator; common denominator 1000*D*C.
        margins = 1000 * (sc[w] - sc) - D * penalty
        val = int(np.min(np.delete(margins, w)))
        return val, 1000 * D * C
    elo = 1000 * x.astype("i8") - D
    ehi = 1000 * x.astype("i8") + D
    elo[k] = ehi[k] = 1000 * int(x[k])
    left, right, axis, thr, v = (
        model["left"],
        model["right"],
        model["axis"],
        model["thr"],
        model["vote"],
    )
    margins = np.zeros(10, "i8")
    for root in model["roots"]:
        stack = [int(root)]
        leaves = []
        while stack:
            t = stack.pop()
            j = axis[t]
            if j < 0:
                leaves.append(t)
                continue
            if 2 * elo[j] <= 1000 * int(thr[t]):
                stack.append(int(left[t]))
            if 2 * ehi[j] > 1000 * int(thr[t]):
                stack.append(int(right[t]))
        z = v[leaves]
        margins += (z[:, [w]] - z).min(axis=0)
    return int(np.delete(margins, w).min()), len(model["roots"]) * C


def strict_heads(sc, y):
    wins = sc.argmax(-1)
    strict = (sc == sc.max(-1, keepdims=True)).sum(-1) == 1
    return (wins[:, 0] != wins[:, 1]) & ((wins[:, 0] == y) | (wins[:, 1] == y)) & strict.all(
        1
    ), wins


def cohorts(yt, out):
    base = {
        s
        for yy in range(10)
        for s in sorted(
            np.flatnonzero(yt == yy),
            key=lambda i: hashlib.sha256(f"JWS-CIFAR-{i}".encode()).digest(),
        )[:20]
    }
    r = {n: {s: "blind" for s in base} for n in HEADS}
    for name in HEADS:
        sc = load(out / f"native_{name}_fourth_test_scores.npz")["scores"]
        other = sc.copy()
        other[np.arange(len(yt)), yt] = np.iinfo(other.dtype).min
        dist = abs(sc[np.arange(len(yt)), yt] - other.max(1))
        for yy in range(10):
            candidates = [s for s in np.flatnonzero(yt == yy) if s not in base]
            for s in sorted(candidates, key=lambda s: (int(dist[s]), s))[:20]:
                r[name][s] = "boundary"
    return r


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    out = a.out
    (_, _), (test, y) = raw(a.archive)
    pre = load(out / "native_preprocess.npz")
    W = pre["W"]
    models = {k: load(out / f"native_{k}_fourth.npz") for k in HEADS}
    units = cohorts(y, out)
    rows = []
    ends = []
    images = {}
    cohortrows = []
    idx = 0
    for s in sorted(set(units["affine"]) | set(units["forest"])):
        idx += 1
        pix = patches(test[s : s + 1])[0]
        base, ratio = groups(pix.reshape(4, 64, 12).astype(float) @ W.T)
        records = []
        samples = []
        storage = []
        for k in range(4):
            for meta, aa, bb, dv in recipes(pix[k], W):
                records.append((k, *meta))
                storage.append((aa, bb))
                samples.append(np.stack((aa, bb)))
        if not records:
            raise RuntimeError("No valid recipe; keep source in denominator")
        mats = np.array(samples).reshape(-1, 2, 64, 12)
        loc = np.array([r[0] for r in records])
        xx, zz = groups(mats.astype(float) @ W.T)
        assert np.array_equal(xx[:, 0], xx[:, 1]), "lower moments unexpectedly differ"
        low = np.tile(base, (len(mats), 2, 1, 1))
        hi = np.tile(ratio, (len(mats), 2, 1))
        rng = np.arange(len(mats))
        for side in range(2):
            low[rng, side, loc] = xx[:, side]
            hi[rng, side, loc] = zz[:, side]
        feat = input_int(np.concatenate((low.reshape(len(mats), 2, 176), hi), axis=-1), pre)
        for name in HEADS:
            if s not in units[name]:
                continue
            tag = units[name][s]
            model = models[name]
            sc = scores(feat.reshape(-1, 180), model).reshape(-1, 2, 10)
            valid, winners = strict_heads(sc, int(y[s]))
            chosen = None
            for j in np.flatnonzero(valid):
                k, ori, amp, num, s1, s2, sp = records[j]
                w = winners[j]
                lo1, den = bound(feat[j, 0], 176 + k, model, int(w[0]))
                lo2, _ = bound(feat[j, 1], 176 + k, model, int(w[1]))
                robust = min(lo1, lo2) * 10**8 > den
                rec = dict(
                    source=int(s),
                    head=name,
                    cohort=tag,
                    label=int(y[s]),
                    cell=k,
                    direction=ori,
                    amplitude=amp,
                    blocks=num,
                    sse_a=s1,
                    sse_b=s2,
                    sse_pair=sp,
                    winner_a=int(w[0]),
                    winner_b=int(w[1]),
                    robust=int(robust),
                    margin_a_n=lo1,
                    margin_b_n=lo2,
                    margin_den=den,
                )
                rows.append(rec)
                order = (not robust, max(s1, s2), sp, int(j))
                if chosen is None or order < chosen[0]:
                    chosen = (order, rec, j)
            recunit = dict(
                source=int(s),
                head=name,
                cohort=tag,
                label=int(y[s]),
                admissible_recipes=len(records),
                positive_recipes=int(sum(valid)),
                positive=int(chosen is not None),
                robust=0,
            )
            if chosen is not None:
                _, rr, j = chosen
                recunit["robust"] = rr["robust"]
                ends.append(rr)
                saved = []
                for cell in storage[j]:
                    pp = pix.copy()
                    pp[rr["cell"]] = cell
                    saved.append(restore(pp[None])[0])
                images[f"{name}_{s}"] = np.stack([test[s], *saved])
            cohortrows.append(recunit)
        if idx % 100 == 0:
            print("sources", idx, "selected cases", len(ends), flush=True)
    for filename, records in [
        ("native_cohorts", cohortrows),
        ("native_positive_recipes", rows),
        ("native_selected", ends),
    ]:
        pd.DataFrame(records).to_csv(out / (filename + ".csv"), index=False)
    np.savez_compressed(out / "native_witness_pixels.npz", **images)
    print(
        pd.DataFrame(cohortrows)
        .groupby(["head", "cohort"])[
            ["positive", "robust", "admissible_recipes", "positive_recipes"]
        ]
        .sum()
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    main()
