"""Reproduce the two independent source panels and their local prediction audits."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from audit_model import CifarNet, model_file


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest(image):
    return hashlib.sha256(image.tobytes()).digest()


def choose_panels(s4, s5, inputs):
    from orbits import official_test, read_csv
    cifar = official_test(inputs)
    external = (np.load(inputs / "cifar10.1_v6_data.npy"), np.load(inputs / "cifar10.1_v6_labels.npy"))
    old = set()
    for kind in ("discovery", "confirmation", "external"):
        x = external[0] if kind == "external" else cifar[0]
        for row in read_csv(s5 / "results/dense" / kind / "net20/summary.csv"):
            old.add(digest(x[int(row["source"])]))
    for name in ("sliding", "native"):
        for row in read_csv(s4 / "results/native" / (name + "_cohorts.csv")):
            old.add(digest(cifar[0][int(row["source"])]))
    panels = {}
    for panel, (images, labels), size in (("external", external, 40), ("confirmation", cifar, 20)):
        sources = []
        for label in range(10):
            candidates = sorted(map(int, np.flatnonzero(labels == label)),
                                key=lambda i: hashed(f"JWS-risk15-{panel}-{i}"))
            n = 0
            for i in candidates:
                key = digest(images[i])
                if key in old:
                    continue
                old.add(key)
                sources.append(i)
                n += 1
                if n == size:
                    break
            assert n == size
        panels[panel] = (images, labels, sorted(sources))
    return panels


def held_grid(train, dirs):
    from surrogate import ordered
    power = np.sum(dirs.astype(np.int64)**2, axis=(1, 2, 3))
    candidates = ordered()
    allowed = candidates[((candidates.astype(np.int64)**2 @ power)*1000) <= 32*32*3*255**2]
    taken = set(map(tuple, train)) | {(0, 0, 0, 0)}
    held = np.asarray(list(itertools.islice((x for x in allowed if tuple(x) not in taken), 128)),
                      dtype=np.int16)
    assert len(held) == 128 and not set(map(tuple, held)).intersection(taken)
    return held


def render(base, dirs, controls):
    x = base.astype(np.int16)[None] + (controls @ dirs.reshape(4, -1)).reshape(-1, *base.shape)
    assert x.min() >= 0 and x.max() <= 255
    return x.astype(np.uint8)


def ridge_predictions(train, held, logits):
    from surrogate import basis, key
    x, z = basis(train, 3), basis(held, 3)
    winners = logits.argmax(1)
    classes, pos = np.unique(winners, return_inverse=True)
    targets = np.column_stack((np.eye(len(classes))[pos], logits.astype(np.float64)))
    folds = np.empty(len(train), dtype=int)
    order = sorted(range(len(train)), key=lambda j: key(train[j], "JWS-degree6-fold-"))
    folds[order] = np.arange(len(train)) % 4
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    k = len(classes)
    best = [-1, -1]
    saved = [None, None]
    for lam in (0.1, 0.001, 0.00001):
        val = np.empty((len(x), 2), dtype=np.int16)
        for j in range(4):
            use = folds != j
            xx = x[use]
            coef = np.linalg.solve(xx.T @ xx + use.sum()*lam*penalty, xx.T @ targets[use])
            scores = x[~use] @ coef
            val[~use, 0] = classes[scores[:, :k].argmax(1)]
            val[~use, 1] = scores[:, k:].argmax(1)
        count = (val == winners[:, None]).sum(0)
        if np.any(count > best):
            coef = np.linalg.solve(x.T @ x + len(x)*lam*penalty, x.T @ targets)
            test = z @ coef
            predictions = (classes[test[:, :k].argmax(1)], test[:, k:].argmax(1))
            for j in range(2):
                if count[j] > best[j]:
                    best[j] = int(count[j])
                    saved[j] = (predictions[j], lam, val[:, j].copy())
    return saved


def nonmodal(winners):
    return 1.0 - np.bincount(winners).max() / len(winners)


def process(i, label, base, panel, single, double, folder):
    from dense import get_images, result
    from orbits import contrast_dirs
    root = folder / str(i)
    json_file = root.with_suffix(".json")
    if json_file.exists():
        return json.loads(json_file.read_text())["record"]
    row = dict(source=i, label=int(label), panel=panel, status="ineligible", tie=hashed(f"JWS-risk15-tie-{panel}-{i}"))
    train, images = get_images(base)
    proof = []
    if train is not None:
        grid_logits = single.scores(images)
        winners = grid_logits.argmax(1)
        assert np.all(np.diff(np.sort(grid_logits, axis=1)[:, -2:], axis=1) > 0)
        state, proof = result(train, grid_logits)
        cert = state in ("exactly_four", "above_four")
        extra = {}
        if cert:
            ref = double.scores(images)
            if not np.array_equal(ref.argmax(1), winners) or np.any(np.diff(np.sort(ref)[:, -2:]) <= 0):
                state = "precision_disagreement"
            extra["double"] = ref
        dirs = contrast_dirs(base)
        held = held_grid(train, dirs)
        actual = single.scores(render(base, dirs, held)).argmax(1)
        pred, sensitivity = ridge_predictions(train, held, grid_logits)
        native_idx = np.flatnonzero((train == 0).all(1))
        assert len(native_idx) == 1
        sorted_source = np.sort(grid_logits[native_idx[0]])
        row.update(status=state, certificate=int(cert and state != "precision_disagreement"), grid=len(train),
                   flip=int(len(set(winners[:36])) > 1), orbit_fraction=float(nonmodal(winners[:36])),
                   grid_fraction=float(nonmodal(winners)), negative_margin=-float(sorted_source[-1]-sorted_source[-2]),
                   cv_error=float(np.mean(pred[2] != winners)), errors=int(np.sum(pred[0] != actual)),
                   errors_logits=int(np.sum(sensitivity[0] != actual)), penalty=pred[1], penalty_logits=sensitivity[1])
        target = root.with_suffix(".npz")
        np.savez_compressed(target, train=train, logits=grid_logits, held=held, actual=actual.astype(np.int16),
                            label_prediction=pred[0].astype(np.int16), logit_prediction=sensitivity[0].astype(np.int16),
                            label_cv_prediction=pred[2], logit_cv_prediction=sensitivity[2], **extra)
    temporary = json_file.with_suffix(".tmp")
    temporary.write_text(json.dumps({"record":row, "witness":proof}, separators=(",", ":")), encoding="utf-8")
    temporary.replace(json_file)
    return row


def main(args):
    sys.path.insert(0, str(args.s5.resolve()))
    from orbits import official_test
    torch.set_num_threads(args.threads)
    path = model_file(args.model_dir)
    single = CifarNet(path, torch.float32)
    if args.panel == "validation":
        x, y = official_test(args.inputs)
        n = int(np.sum(single.scores(x).argmax(1) == y))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/"checkpoint_validation.json").write_text(json.dumps({"correct":n, "total":len(y)}))
        print("Released checkpoint",n,"/",len(y),flush=True)
        return
    double = CifarNet(path, torch.float64)
    x, y, ids = choose_panels(args.s4, args.s5, args.inputs)[args.panel]
    folder = args.output / args.panel
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for i in ids:
        rows.append(process(i, y[i], x[i], args.panel, single, double, folder))
        if len(rows) % 25 == 0:
            print(args.panel, len(rows), "/", len(ids), flush=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (folder/"summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("s4", "s5", "inputs", "model_dir", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("panel", choices=("validation", "external", "confirmation"))
    cli.add_argument("--threads", type=int, default=3)
    main(cli.parse_args())
