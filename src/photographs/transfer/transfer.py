"""Cross-score test of archived RGB witnesses. Requires CVIU evidence v1.3."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

TARGETS = (5, 8, 4, 7, 3, 6)
METHODS = ("projected", "gradient", "covariance")
AMPLITUDES = (.012, .025, .04, .12)
OFFSETS = (0., -(2.**-16), 2.**-16, -(2.**-12), 2.**-12, -(2.**-9), 2.**-9)


def configure(root):
    root = Path(root).resolve()
    for module in ("verification", "external", "jws_lumi", "jws_measure"):
        sys.path.insert(0, str(root / module))
    os.environ["JWS_EVIDENCE"] = str(root)
    os.environ["JWS_LUMI"] = str(root / "jws_lumi")
    os.environ["JWS_ROOT"] = str(root / "jws_measure")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return root


def features(frame):
    return np.concatenate((frame.f, frame.z)).astype(np.float64)


def make_gallery(root, panel):
    from PIL import Image
    if panel == "KTH":
        import kth
        from shape_gate import FIXED, SHAPE
        cl = kth.gallery(True)
        with np.load(root / "external/results/smooth.npz") as file:
            assert np.array_equal(file["names"], cl.refs)
            raw = np.concatenate([cl.m.normal(k, file[k]) for k in kth.CKEYS], axis=1)
        prototypes = np.column_stack((raw[:, FIXED], raw[:, SHAPE])).astype(np.float64)
    else:
        import smooth
        cl = smooth.Smooth()
        manifest, n, _, _ = smooth.load("Drexel")
        rows = manifest.iloc[:n]
        assert list(rows.object) == list(cl.refs)
        prototypes = np.stack([features(cl.run(np.asarray(Image.open(smooth.JWS / name))))
                               for name in rows.file])
    assert prototypes.shape == ((44 if panel == "KTH" else 20), 72)
    classifier = PrototypeScore(prototypes, cl.refs)
    assert all(classifier.winner(p) == i for i, p in enumerate(prototypes))
    return cl, classifier


class PrototypeScore:
    def __init__(self, prototypes, labels):
        self.p = prototypes
        self.labels = np.array(labels, dtype=str)
        self.cert_geometry = {}

    def scores(self, x):
        return -np.sum((self.p - x)**2, axis=1)

    def winner(self, x):
        return int(self.scores(x).argmax())

    def float_branch(self, center, observed, target):
        sd = self.scores(observed)
        w = int(sd.argmax())
        directions = self.p[w] - self.p
        slopes = 2 * np.linalg.norm(np.delete(directions, target, axis=1), axis=1)
        sc = self.scores(center)
        mar = sc[w] - sc - .001*slopes
        obs = sd[w] - sd
        mar[w] = obs[w] = np.inf
        return float(mar.min()), float(obs.min())

    def interval_branch(self, w, center, observed, target):
        from balls import vec, norm, dot, arb, EX
        key = (w, target)
        if key not in self.cert_geometry:
            proto = [vec(v) for v in self.p]
            data = []
            for j, p in enumerate(proto):
                if j == w:
                    continue
                diff = [u-v for u,v in zip(proto[w],p)]
                bias = dot(p,p)-dot(proto[w],proto[w])
                loss = 2*EX*norm(diff[:target]+diff[target+1:])
                data.append((diff,bias,loss))
            self.cert_geometry[key] = data
        lbs, ob = [], []
        for diff,bias,loss in self.cert_geometry[key]:
            lbs.append(2*dot(diff, center)+bias-loss)
            ob.append(2*dot(diff, observed)+bias)
        return min(x.lower() for x in lbs), min(x.lower() for x in ob)

    def check(self, a, b, k):
        from balls import vec, norm, EH, EX, GUARD, floor64
        xa,xb = features(a),features(b)
        ha,hb = np.asarray(a.h).astype(float),np.asarray(b.h).astype(float)
        idx = 63+k
        i,j = self.winner(xa),self.winner(xb)
        hc = np.max(np.abs(ha-hb))
        sep = np.linalg.norm(np.delete(xa-xb,idx))
        center = (xa+xb)/2
        lowers, obs = [], []
        for w,z in ((i,xa),(j,xb)):
            side = center.copy()
            side[idx] = z[idx]
            lo,seen = self.float_branch(side,z,idx)
            lowers.append(lo)
            obs.append(seen)
        common = bool(hc <= 2e-5 and sep <= .002)
        lb,ob = min(lowers),min(obs)
        passed = False
        # The fast screen is deliberately loose. Thresholds for certification use exact
        # constants and outward-rounded Arb bounds on the published binary features.
        if i!=j and xa[idx]!=xb[idx] and hc<=2e-5+1e-12 and sep<=.002+1e-12 and lb>=-1e-7:
            av,bv = vec(xa),vec(xb)
            hx = [abs(u-v) for u,v in zip(vec(ha),vec(hb))]
            dx = norm([u-v for s,(u,v) in enumerate(zip(av,bv)) if s!=idx])
            common = all(x<=2*EH for x in hx) and dx<=2*EX
            mid = [(u+v)/2 for u,v in zip(av,bv)]
            bounds=[]
            for w, actual in ((i,av),(j,bv)):
                side=mid.copy()
                side[idx]=actual[idx]
                bounds.append(self.interval_branch(w,side,actual,idx))
            lo = min(bo[0] for bo in bounds)
            observed = min(bo[1] for bo in bounds)
            passed = bool(common and lo>GUARD and observed>GUARD)
            lb,ob = floor64(lo),floor64(observed)
        return dict(winner_a=self.labels[i],winner_b=self.labels[j],switch=int(i!=j),
                    common=int(common),certified=int(passed),dh=hc,dx=sep,
                    dz=abs(xa[idx]-xb[idx]),ball_margin=lb,observed_margin=ob)


def fixed(root, out):
    rows = []
    for panel, count in (("Drexel",17),("KTH",9)):
        cl, model = make_gallery(root,panel)
        folder = root / ("jws_lumi/results/continuous" if panel=="Drexel" else "external/results")
        cases = sorted(p for p in folder.glob("*_projected.npz") if not p.name.startswith("Bark_"))
        assert len(cases)==count
        numeric_rows = []
        for path in cases:
            row = pd.read_csv(path.with_suffix(".csv")).iloc[0]
            with np.load(path) as arrays:
                a,b = [cl.run(arrays[side]) for side in "ab"]
            assert (cl.refs[a.w],cl.refs[b.w])==(row.smooth_a,row.smooth_b)
            result=model.check(a,b,int(row.target))
            assert result["common"]
            numeric_rows.append((features(a),features(b),a.h.astype(float),b.h.astype(float)))
            rows.append(dict(panel=panel,specimen=row["object"],target=int(row.target),**result))
        keys = ("xa","xb","ha","hb")
        np.savez_compressed(out/(panel+"_fixed_features.npz"),**{key:np.stack(vals) for key,vals in zip(keys,zip(*numeric_rows))})
        np.savez_compressed(out/(panel+"_model.npz"),prototypes=model.p,labels=model.labels)
    data = pd.DataFrame(rows)
    data.to_csv(out/"existing_pairs.csv",index=False)
    print(data.groupby("panel")[["switch","common","certified"]].sum().to_string(),flush=True)


def cli():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    fixed(configure(args.evidence),args.out)


if __name__=="__main__":
    cli()
