"""Rebuild the external tables and independently check the positive image pairs."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
import pandas as pd
import torch
from kth import BASE, LAB, OUT, gallery
from certificate import EPS_F, EPS_H, TOL
from vision import CKEYS, LKEYS, Frame, ImageBlocks, stage
from chroma import moments, smooth_logs


def join(pattern):
    paths = sorted(OUT.glob(pattern))
    return pd.concat([pd.read_csv(p) for p in paths if p.stat().st_size > 5], ignore_index=True)


def native_reference_check():
    with np.load(OUT / 'native.npz') as native, np.load(OUT / 'smooth.npz') as smooth:
        for name in native.files:
            if name in CKEYS:
                assert np.array_equal(native[name][:, :-1], smooth[name][:, :-1])
            else:
                assert np.array_equal(native[name], smooth[name])


def independently_replay(cl, pixels, rng):
    tensor = torch.tensor(pixels.copy()).permute(2, 0, 1).contiguous().float()[None]
    image = ImageBlocks(tensor, cl.tf)
    ener, pilot = cl.m.rings(*image.rings_grid())
    angular = cl.m.angular(ener[0], cl.m.angles(pilot[0]))
    blocks = {k: cl.m.pooled(k, stage(image, k)[0]) for k in LKEYS}
    for k in CKEYS:
        scale, level = int(k[1]), int(k[2]); data = stage(image, k)[0].copy()
        data[-1] = smooth_logs(moments(image.re[scale][0], level).numpy()).mean()
        blocks[k] = cl.m.pooled(k, data)
    winner, scores = cl.m.classify(angular, blocks)
    frame = cl.run(pixels)
    assert winner == frame.w and np.max(np.abs(scores - frame.s)) < 1e-10
    return frame


def verify_bounds(cl, a, b, row, rng):
    k = int(row.target)
    h = (a.h + b.h) / 2
    f = (a.f + b.f) / 2
    z = (a.z + b.z) / 2
    dx = np.linalg.norm(np.r_[a.f - b.f, np.delete(a.z - b.z, k)])
    assert np.abs(a.h - b.h).max() <= 2 * EPS_H and dx <= 2 * EPS_F
    assert a.w != b.w and cl.refs[a.w] == row.smooth_a and cl.refs[b.w] == row.smooth_b
    mat = np.column_stack((cl.g.F, cl.g.U))
    for frame, limit in [(a, row.smooth_la), (b, row.smooth_lb)]:
        x = np.r_[f, z]; target = len(f) + k; x[target] = frame.z[k]
        v = x / np.linalg.norm(x); s = h + mat @ v
        # Independent calculation with the exact angle in radians and explicit rival loops.
        chord = 2 * np.sin(.5 * np.arcsin(EPS_F / np.linalg.norm(x)))
        scores = cl.m.prior + ((8 * s + s ** 2) / 39) @ cl.m.A
        lower = []
        for j in range(len(h)):
            if j == frame.w: continue
            d = cl.m.A[:, frame.w] - cl.m.A[:, j]; linear = d * (2 * s + 8)
            losses = (EPS_H * np.abs(linear).sum() + chord * np.linalg.norm(linear @ mat))
            width = EPS_H + chord * np.sqrt((mat ** 2).sum(axis=1))
            losses += sum(-di * wi ** 2 for di, wi in zip(d, width) if di < 0)
            lower.append(scores[frame.w] - scores[j] - losses / 39 - 5e-12)
        assert min(lower) > TOL and abs(min(lower) - limit) < 1e-10
        for _ in range(32):
            delta = rng.normal(size=x.size); delta[target] = 0
            trial = x + EPS_F * delta / np.linalg.norm(delta)
            hs = h + EPS_H * rng.choice([-1, 1], size=len(h))
            sc = cl.scores(hs, trial[:len(f)], trial[len(f):]); sc[frame.w] -= np.max(np.delete(sc, frame.w))
            assert sc[frame.w] >= min(lower) - 1e-10
        # Compare the reduced quadratic margin against the original classifier on random completions.
        for _ in range(16):
            known = np.r_[np.ones(len(f), dtype=bool), rng.integers(0, 2, 9).astype(bool)]
            H = np.linalg.norm(x[known]); vv = np.column_stack([mat[:,known] @ x[known] / H, mat[:,~known]])
            w = x.copy(); w[~known] = rng.uniform(-5, 5, size=(~known).sum())
            u = np.r_[H,w[~known]]; u /= np.linalg.norm(u)
            j = (frame.w + 1) % len(h); d = cl.m.A[:, frame.w] - cl.m.A[:,j]
            Q = vv.T @ (d[:,None] * vv); bvec = vv.T @ (d*(8+2*h))
            a0 = 39*(cl.m.prior[frame.w]-cl.m.prior[j]) + (8*h+h**2)@d
            sc = cl.scores(h,w[:len(f)],w[len(f):]); val = a0+bvec@u+u@Q@u
            assert abs(val/39 - sc[frame.w] + sc[j]) < 1e-10
            lam = np.linalg.eigvalsh(Q)[0]-1e-12; P=Q-lam*np.eye(len(u)); t = rng.normal(size=len(u))
            assert a0+lam-t@P@t+(bvec+2*P@t)@u <= val+1e-10


@torch.inference_mode()
def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); rng = np.random.default_rng(411204)
    native_reference_check(); cl = gallery(True)
    obs = join('*_observed.csv'); pairs = join('*_pairs.csv'); trials = join('*_trials.csv')
    assert len(obs) == 1584 and len(pairs) == 2376 and obs.specimen.nunique()==44
    assert not obs.duplicated(['specimen','scale','pose','light']).any()
    assert int(obs.correct.sum()) == (obs.winner==obs.true).sum()
    assert len(list(OUT.glob('*_trials.csv')))==11
    records = []
    for method, t in trials.groupby('method'):
        winners = t[t.smooth_primary==1]
        records.append(dict(method=method, panel=11, eligible=t.object.nunique(), candidates=len(t),
                            switched=t[t.smooth_switch==1].object.nunique(), swapped=t[t.smooth_swap==1].object.nunique(),
                            certified=winners.object.nunique(), both_strong=winners[winners.smooth_stable==1].object.nunique(),
                            at_fixed_centre=winners[winners['mode']=='fixed'].object.nunique(),
                            correct_on_one_side=winners[(winners.object==winners.smooth_a)|(winners.object==winners.smooth_b)].object.nunique()))
    pd.DataFrame(records).to_csv(OUT/'method_summary.csv',index=False)
    verified = []
    for path in sorted(OUT.glob('*_projected.npz')):
        row=pd.read_csv(path.with_suffix('.csv')).iloc[0]
        with np.load(path) as arrays:
            aa, bb=arrays['a'],arrays['b']; assert np.array_equal(aa[:,:,0]+aa[:,:,1],bb[:,:,0]+bb[:,:,1]); assert np.array_equal(aa[:,:,2],bb[:,:,2]); assert abs(255*np.mean((aa-bb)**2)**.5-row.rms255)<1e-6
            a,b=[independently_replay(cl,xx,rng) for xx in (aa,bb)];verify_bounds(cl,a,b,row,rng)
        verified.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),target=int(row.target),winner_a=row.smooth_a,winner_b=row.smooth_b,minimum_lower=min(row.smooth_la,row.smooth_lb)))
    assert len(verified)==9
    pd.DataFrame(verified).to_csv(OUT/'replay_summary.csv',index=False)
    summary=dict(physical_specimens=44,material_categories=11,photos=len(obs),correct=int(obs.correct.sum()),zero_shape=int((obs.witness==0).sum()),cost_witness=obs.witness.mean(),cost_gradient=obs.gradient.mean(),recorded_pairs=len(pairs),recorded_switches=int(pairs.class_switch.sum()),recorded_exact=int(pairs.exact.sum()),recorded_primary=int(pairs.primary.sum()),min_recorded_dh=pairs.dh.min(),min_recorded_df=pairs.df.min(),hashes=len(pd.read_csv(OUT/'sources.csv')),replayed=len(verified))
    assert summary['min_recorded_dh']>2*EPS_H
    (OUT/'external_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary);print(records)

if __name__=='__main__':
    main()
