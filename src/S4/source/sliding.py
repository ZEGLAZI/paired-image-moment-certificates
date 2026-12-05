"""Dense stride-one version of the native-moment experiment."""

import argparse, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import native_model as m
from native_search import HEADS, IJ, A, B, bound, strict_heads


def cell_pixels(im):
    return im.reshape(-1, 2, 16, 2, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 4, 16, 16, 3)


def responses(cell, W):
    sh = cell.shape[:-3]
    x = np.concatenate(
        [
            cell[..., dy : dy + 15, dx : dx + 15, :]
            for dy, dx in itertools.product((0, 1), repeat=2)
        ],
        axis=-1,
    )
    return x.reshape(*sh, 225, 12).astype("f8") @ W.T


def describe(y):
    n = y.shape[-2]
    mu = y.mean(-2)
    second = (y.swapaxes(-1, -2) @ y) / n - mu[..., None, :] * mu[..., None]
    p = n * y - y.sum(-2, keepdims=True)
    en = (p * p).sum(-1)
    den = en.sum(-1)
    ratio = np.ones_like(den)
    np.divide(n * (en * en).sum(-1), den * den, out=ratio, where=den > 0)
    return np.concatenate([mu, second[..., m.TRI[0], m.TRI[1]]], -1), ratio


def descriptor(images, W, step=96):
    rows = []
    for off in range(0, len(images), step):
        low, tail = describe(responses(cell_pixels(images[off : off + step]), W))
        rows.append(np.column_stack((low.reshape(len(low), 176), tail)))
    return np.concatenate(rows)


def train(archive, out):
    (im, y), (test, yt) = m.raw(archive)
    W = m.load(out / "native_preprocess.npz")["W"]
    ft = descriptor(im, W)
    xt = descriptor(test, W)
    pre = dict(mu=ft.mean(0), sigma=np.maximum(ft.std(0), 1e-9), W=W)
    np.savez_compressed(out / "sliding_preprocess.npz", **pre)
    x = m.input_int(ft, pre)
    xt = m.input_int(xt, pre)
    rows = []
    for dim, tag in [(176, "lower"), (180, "fourth")]:
        for name, build in [("affine", m.ridge), ("forest", m.votes)]:
            model, ref = build(x[:, :dim], y)
            scores = m.scores(xt[:, :dim], model)
            pred = scores.argmax(1)
            baseline = (
                (xt[:, :dim] / m.D @ ref[1] + ref[0]).argmax(1)
                if name == "affine"
                else ref.predict(xt[:, :dim].astype("f4") / m.D)
            )
            np.savez_compressed(out / f"sliding_{name}_{tag}.npz", **model)
            rows.append(
                dict(
                    head=name,
                    family=tag,
                    n=len(yt),
                    correct=int(sum(pred == yt)),
                    float_differences=int(sum(pred != baseline)),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "sliding_accuracy.csv", index=False)


def candidates(cell):
    cell = cell.astype("i4")
    for ry, cx in itertools.product((2, 4, 6), repeat=2):
        ctr = list(itertools.product((ry, ry + 6), (cx, cx + 6)))
        h = np.stack([cell[r - 1 : r + 2, c - 1 : c + 2] for r, c in ctr])
        p = np.rint(h.mean(0)).astype("i4")
        v = h[:, 1, 1]
        delta = v[IJ[:, 1]] - v[IJ[:, 0]]
        d0 = delta[np.argmax((delta**2).sum(1))]
        for ori, d in enumerate((d0, np.array([1, -1, 0]))):
            d = d * np.sign(d[np.argmax(abs(d))])
            order = np.argsort(np.argsort(v @ d, kind="stable"), kind="stable")
            for amp in (2, 4, 8, 12, 16, 24):
                cap = np.minimum(p[1, 1], 255 - p[1, 1]) // 5
                dx = np.clip(np.rint(amp * d / max(max(abs(d)), 1)).astype("i4"), -cap, cap)
                if not dx.any():
                    continue
                h1 = np.tile(p, (4, 1, 1, 1))
                h2 = h1.copy()
                h1[:, 1, 1] += A[order][:, None] * dx
                h2[:, 1, 1] += B[order][:, None] * dx
                ea = int(((h - h1) ** 2).sum())
                eb = int(((h - h2) ** 2).sum())
                ep = int(((h1 - h2) ** 2).sum())
                if max(ea, eb) * 1000 > 3072 * 255**2 or ep * 10000 > 3072 * 255**2:
                    continue
                pa = cell.copy()
                pb = cell.copy()
                for i, (r, c) in enumerate(ctr):
                    pa[r - 1 : r + 2, c - 1 : c + 2] = h1[i]
                    pb[r - 1 : r + 2, c - 1 : c + 2] = h2[i]
                yield (ry, cx, ori, amp, ea, eb, ep), pa.astype("u1"), pb.astype("u1")


def search(archive, out):
    (_, _), (test, y) = m.raw(archive)
    pre = m.load(out / "sliding_preprocess.npz")
    W = pre["W"]
    units = sorted(
        s
        for yy in range(10)
        for s in sorted(
            np.flatnonzero(y == yy),
            key=lambda s: hashlib.sha256(f"JWS-CIFAR-{s}".encode()).digest(),
        )[:20]
    )
    models = {n: m.load(out / f"sliding_{n}_fourth.npz") for n in HEADS}
    allunits = []
    selected = []
    positive = []
    pics = {}
    control = []
    controls = {}

    def twin(k, j):
        r, c = 16 * (k // 2), 16 * (k % 2)
        pp = np.stack([test[s]] * 3)
        pp[1:, r : r + 16, c : c + 16] = np.stack(cells[j])
        return pp

    for s in units:
        src = cell_pixels(test[s : s + 1])[0]
        low, z = describe(responses(src, W))
        xx = []
        records = []
        cells = []
        for k in range(4):
            ts = list(candidates(src[k]))
            if not ts:
                continue
            imgs = np.array([[a, b] for _, a, b in ts])
            lower, tail = describe(responses(imgs, W))
            assert np.array_equal(lower[:, 0], lower[:, 1])
            l = np.tile(low, (len(ts), 2, 1, 1))
            t = np.tile(z, (len(ts), 2, 1))
            l[:, :, k, :] = lower
            t[:, :, k] = tail
            xx.append(m.input_int(np.concatenate((l.reshape(len(ts), 2, 176), t), -1), pre))
            records.extend((k, *item[0]) for item in ts)
            cells.extend((a, b) for _, a, b in ts)
        if records:
            block, ry, cx, ori, amp, e1, e2, ep = records[0]
            control.append(
                dict(
                    source=int(s),
                    cell=block,
                    ry=ry,
                    cx=cx,
                    direction=ori,
                    amplitude=amp,
                    sse_a=e1,
                    sse_b=e2,
                    sse_pair=ep,
                )
            )
            controls[str(s)] = twin(block, 0)
        for head in HEADS:
            model = models[head]
            best = None
            count = 0
            if records:
                x = np.concatenate(xx)
                scores = m.scores(x.reshape(-1, 180), model).reshape(-1, 2, 10)
                valid, win = strict_heads(scores, int(y[s]))
                for j in np.flatnonzero(valid):
                    k, ry, cx, ori, amp, ea, eb, ep = records[j]
                    w = win[j]
                    la, den = bound(x[j, 0], 176 + k, model, int(w[0]))
                    lb, _ = bound(x[j, 1], 176 + k, model, int(w[1]))
                    strong = int(min(la, lb) * 10**8 > den)
                    rr = dict(
                        source=int(s),
                        head=head,
                        cohort="blind",
                        label=int(y[s]),
                        cell=k,
                        ry=ry,
                        cx=cx,
                        direction=ori,
                        amplitude=amp,
                        sse_a=ea,
                        sse_b=eb,
                        sse_pair=ep,
                        winner_a=int(w[0]),
                        winner_b=int(w[1]),
                        robust=strong,
                        margin_a_n=la,
                        margin_b_n=lb,
                        margin_den=den,
                    )
                    positive.append(rr)
                    count += 1
                    order = (not strong, max(ea, eb), ep, int(j))
                    if best is None or order < best[0]:
                        best = (order, rr, j)
            allunits.append(
                dict(
                    source=int(s),
                    head=head,
                    cohort="blind",
                    label=int(y[s]),
                    admissible_recipes=len(records),
                    positive_recipes=count,
                    positive=int(best is not None),
                    robust=best[1]["robust"] if best else 0,
                )
            )
            if best:
                _, rr, j = best
                selected.append(rr)
                pics[f"{head}_{s}"] = twin(rr["cell"], j)
        if len(allunits) % 100 == 0:
            print(
                "sliding sources", len(allunits) // 2, "selected cases", len(selected), flush=True
            )
    for name, records in [
        ("cohorts", allunits),
        ("selected", selected),
        ("positive_recipes", positive),
        ("blind_controls", control),
    ]:
        pd.DataFrame(records).to_csv(out / f"sliding_{name}.csv", index=False)
    np.savez_compressed(out / "sliding_witness_pixels.npz", **pics)
    np.savez_compressed(out / "sliding_blind_control_pixels.npz", **controls)
    print(
        pd.DataFrame(allunits)
        .groupby("head")[["positive", "robust", "admissible_recipes", "positive_recipes"]]
        .sum()
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "search"])
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    {"train": train, "search": search}[a.stage](a.archive, a.out)
