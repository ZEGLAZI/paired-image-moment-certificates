"""Public CIFAR-10 images, integer affine patch bank and independently trained classifiers."""

import argparse, hashlib, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

D = 2**14
C = 2**16
TRI = np.triu_indices(8)
DIAG = np.arange(8)
CLASS = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"


def raw(path):
    if hashlib.file_digest(open(path, "rb"), "md5").hexdigest() != MD5:
        raise ValueError("CIFAR-10 archive checksum")
    with tarfile.open(path, "r:gz") as f:
        # Gzip is sequential; reading members in file order avoids re-inflating for every batch.
        arr = {
            m.name.split("/")[-1]: np.frombuffer(f.extractfile(m).read(), np.uint8).reshape(
                -1, 3073
            )
            for m in f
            if m.name.endswith(".bin")
        }

    def unpack(parts):
        t = np.concatenate([arr[n] for n in parts])
        return t[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), t[:, 0]

    return unpack([f"data_batch_{k}.bin" for k in range(1, 6)]), unpack(["test_batch.bin"])


def patches(im):
    x = np.ascontiguousarray(im)
    return (
        x.reshape(-1, 2, 4, 2, 2, 2, 4, 2, 2, 3)
        .transpose(0, 1, 5, 2, 6, 3, 7, 4, 8, 9)
        .reshape(len(x), 4, 16, 4, 12)
    )


def restore(v):
    x = v.reshape(-1, 2, 2, 4, 4, 2, 2, 2, 2, 3)
    return x.transpose(0, 1, 3, 5, 7, 2, 4, 6, 8, 9).reshape(-1, 32, 32, 3)


def bank(x):
    pp = patches(x[::10]).reshape(-1, 12).astype(float)
    co = np.cov(pp.T, bias=True)
    eig, e = np.linalg.eigh(co)
    f = e[:, -1:-9:-1].T.copy()
    eigs = eig[-1:-9:-1]
    f *= np.sign(f[np.arange(8), np.argmax(abs(f), axis=1)])[:, None]
    return np.rint(512 * f / np.sqrt(np.maximum(eigs[:, None], 1))).astype("i4")


def groups(y):
    # (..., 64 samples, 8 responses). All moment inputs are native integer responses.
    y = np.asarray(y, dtype="f8")
    m = y.mean(axis=-2)
    u = y - m[..., None, :]
    cov = (u.swapaxes(-1, -2) @ u) / u.shape[-2]
    en = (u * u).sum(-1)
    en0 = en.mean(-1)
    ratio = np.ones_like(en0)
    np.divide((en * en).mean(-1), en0**2, out=ratio, where=en0 > 0)
    return np.concatenate([m, cov[..., TRI[0], TRI[1]]], axis=-1), ratio


def descriptor(images, W, step=160):
    low = []
    tail = []
    for off in range(0, len(images), step):
        pp = patches(images[off : off + step]).reshape(-1, 4, 64, 12).astype("f8")
        l, r = groups(pp @ W.T)
        low.append(l.reshape(-1, 176))
        tail.append(r)
    return np.column_stack((np.concatenate(low), np.concatenate(tail)))


def input_int(rawfeat, pre):
    scale = np.array([176**-0.5] * 176 + [0.5] * 4)
    return np.rint(np.clip((rawfeat - pre["mu"]) / pre["sigma"], -6, 6) * scale * D).astype("i4")


def ridge(x, y):
    xx = x.astype("f8") / D
    m = xx.mean(0)
    xx -= m
    eye = np.eye(10)[y]
    ym = eye.mean(0)
    beta = np.linalg.solve(
        xx.T @ xx / len(x) + 0.001 * np.eye(x.shape[1]), xx.T @ (eye - ym) / len(x)
    )
    b = ym - m @ beta
    return dict(b=np.rint(b * C).astype("i8"), l=np.rint(beta * C).astype("i8")), (b, beta)


def votes(x, y):
    rf = RandomForestClassifier(
        n_estimators=64,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=20261204,
        n_jobs=4,
    ).fit(x.astype("f4") / D, y)
    offsets = np.cumsum([0] + [t.tree_.node_count for t in rf.estimators_])
    merged = {k: [] for k in ("left", "right", "axis", "thr", "vote")}
    for k, t in enumerate(rf.estimators_):
        tree = t.tree_
        left = tree.children_left
        right = tree.children_right
        axis = tree.feature
        # Every split between dyadic training coordinates is integral in twice-tick units.
        th = tree.threshold * D * 2
        assert np.max(np.abs(th[left >= 0] - np.rint(th[left >= 0]))) < 1e-8
        prob = tree.value[:, 0, :]
        prob = prob / prob.sum(1, keepdims=True)
        for key, val in zip(
            merged,
            (
                np.where(left < 0, -1, left + offsets[k]),
                np.where(right < 0, -1, right + offsets[k]),
                axis,
                np.rint(th),
                np.rint(prob * C),
            ),
        ):
            merged[key].append(val.astype("i4"))
    return {
        **{k: np.concatenate(v) for k, v in merged.items()},
        "roots": offsets[:-1].astype("i4"),
    }, rf


def scores(x, model):
    if "l" in model:
        return x.astype("i8") @ model["l"] + D * model["b"]
    samples = np.arange(len(x))[:, None]
    nodes = np.broadcast_to(model["roots"], (len(x), len(model["roots"]))).copy()
    while True:
        axis = model["axis"][nodes]
        active = axis >= 0
        if not active.any():
            break
        go = x[samples, np.maximum(0, axis)] * 2 <= model["thr"][nodes]
        nodes = np.where(active, np.where(go, model["left"][nodes], model["right"][nodes]), nodes)
    return model["vote"][nodes].sum(axis=1, dtype="i8")


def load(path):
    with np.load(path) as a:
        return dict(a)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (im, yy), (te, yt) = raw(args.archive)
    assert np.array_equal(restore(patches(te[:10])), te[:10])
    W = bank(im)
    feat = descriptor(im, W)
    ft = descriptor(te, W)
    pre = dict(mu=feat.mean(0), sigma=np.maximum(feat.std(0), 1e-9), W=W)
    np.savez_compressed(out / "native_preprocess.npz", **pre)
    x = input_int(feat, pre)
    xt = input_int(ft, pre)
    np.savez_compressed(out / "native_test.npz", features=xt, label=yt)
    acc = []
    for dim, tag in [(176, "lower"), (180, "fourth")]:
        for name, build in [("affine", ridge), ("forest", votes)]:
            model, ref = build(x[:, :dim], yy)
            deployed = scores(xt[:, :dim], model)
            pred = deployed.argmax(1)
            refpred = (
                (xt[:, :dim] / D @ ref[1] + ref[0]).argmax(1)
                if name == "affine"
                else ref.predict(xt[:, :dim].astype("f4") / D)
            )
            np.savez_compressed(out / f"native_{name}_{tag}.npz", **model)
            np.savez_compressed(out / f"native_{name}_{tag}_test_scores.npz", scores=deployed)
            acc.append(
                dict(
                    head=name,
                    family=tag,
                    n=len(yt),
                    correct=int(sum(pred == yt)),
                    float_differences=int(sum(pred != refpred)),
                    ties=int(sum((deployed == deployed.max(1, keepdims=True)).sum(1) > 1)),
                )
            )
            print(acc[-1], flush=True)
    pd.DataFrame(acc).to_csv(out / "native_accuracy.csv", index=False)


if __name__ == "__main__":
    main()
