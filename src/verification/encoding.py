"""Re-evaluate the retained continuous RGB witnesses at fixed integer precision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def encoded_pair(a, b, depth, preserve_sum):
    if depth is None:
        return a, b
    levels = (1 << depth) - 1
    dtype = np.uint8 if depth == 8 else np.uint16
    a, b = a.astype(float), b.astype(float)
    if not preserve_sum:
        return tuple(np.rint(im * levels).astype(dtype) for im in (a, b))
    center = np.rint(((a + b) / 2) * levels).astype(np.int32)
    delta = np.rint(((a[:, :, 0] - b[:, :, 0]) / 2) * levels).astype(np.int32)
    red, green = center[:, :, 0], center[:, :, 1]
    room = np.minimum.reduce([red, green, levels - red, levels - green])
    delta = np.clip(delta, -room, room)
    left, right = center.copy(), center.copy()
    left[:, :, 0] += delta
    left[:, :, 1] -= delta
    right[:, :, 0] -= delta
    right[:, :, 1] += delta
    assert np.array_equal(left[:, :, 0] + left[:, :, 1], right[:, :, 0] + right[:, :, 1])
    assert np.array_equal(left[:, :, 2], right[:, :, 2])
    return left.astype(dtype), right.astype(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('reproduced'), help='Output directory for the per-pair CSV')
    args = parser.parse_args()
    from balls import EH, EX, GUARD, vec, norm, ceil64, floor64, exact, evidence_root
    import images
    root = evidence_root()
    from smooth import smooth_check
    import cv2
    import torch

    def evaluate(frames, model, target):
        left, right = frames
        hs = [vec(frame.h) for frame in frames]
        xs = [vec(np.r_[frame.f, frame.z]) for frame in frames]
        k = len(left.f) + target
        h_differences = [abs(a - b) for a, b in zip(*hs)]
        dh_upper = max(value.upper() for value in h_differences)
        dh_lower = max(value.lower() for value in h_differences)
        dx = norm([a - b for i, (a, b) in enumerate(zip(*xs)) if i != k])
        mid_h = [(a + b) / 2 for a, b in zip(*hs)]
        mid_x = [(a + b) / 2 for a, b in zip(*xs)]
        lower, observed = [], []
        for frame in frames:
            x = mid_x.copy()
            x[k] = exact(frame.z[target])
            rivals = model.branch(mid_h, x, frame, EH, EX)
            lower.extend(m[1] for m in rivals)
            observed.extend(m[2] for m in rivals)
        different = left.w != right.w
        h_pass = bool(dh_upper <= 2 * EH)
        x_pass = bool(dx <= 2 * EX)
        if not h_pass and not dh_lower > 2 * EH:
            raise ArithmeticError('Observed similarity separation straddles the threshold')
        if not x_pass and not dx > 2 * EX:
            raise ArithmeticError('Colour separation straddles the threshold')
        common = h_pass and x_pass
        certified = bool(different and left.z[target] != right.z[target] and common
                         and all(m > GUARD for m in lower) and all(m > GUARD for m in observed))
        return dict(switch=int(different), common=int(common), certified=int(certified),
                    common_h_pass=int(h_pass), common_colour_pass=int(x_pass),
                    separation_h_lower=max(0.0, floor64(dh_lower)), separation_h_upper=ceil64(dh_upper),
                    separation_colour_lower=max(0.0, floor64(dx)), separation_colour_upper=ceil64(dx),
                    worst_ball_margin_lower=min(floor64(m) for m in lower))

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    modes = [('original', None, False), ('rgb8', 8, False), ('rgb16', 16, False),
             ('symmetric8', 8, True), ('symmetric16', 16, True)]
    rows = []
    with torch.inference_mode(), np.load(root / 'verification' / 'inputs' / 'image_galleries.npz') as params:
        panels = [('Drexel', images.Smooth(images.FullScore), root / 'jws_lumi' / 'results' / 'continuous', 17),
                  ('KTH', images.gallery(True, images.FullScore), root / 'external' / 'results', 9)]
        for name, cl, folder, count in panels:
            model = images.Frozen(cl, params, name + '_continuous')
            if model.coefficient_difference != 0:
                raise ArithmeticError(
                    f"{name}: rebuilt and archived gallery coefficients differ by "
                    f"{model.coefficient_difference:.6g}. For a comparison using the "
                    "frozen coefficient arrays, run verification/reextract_cases.py."
                )
            pairs = sorted(p for p in folder.glob('*_projected.npz') if not p.name.startswith('Bark_'))
            assert len(pairs) == count
            for path in pairs:
                case = pd.read_csv(path.with_suffix('.csv')).iloc[0]
                target = int(case.target)
                with np.load(path, allow_pickle=False) as data:
                    a, b = data['a'], data['b']
                assert min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) <= 1
                for label, bits, symmetric in modes:
                    arrays = encoded_pair(a, b, bits, symmetric)
                    if bits is not None:
                        decoded = []
                        for rgb in arrays:
                            ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                            assert ok
                            bgr = cv2.imdecode(png, cv2.IMREAD_UNCHANGED)
                            rgb_again = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            assert rgb.dtype == rgb_again.dtype and np.array_equal(rgb, rgb_again)
                            decoded.append(rgb_again)
                        arrays = decoded
                    frames = [cl.run(im) for im in arrays]
                    result = evaluate(frames, model, target)
                    ordinary = smooth_check(*frames, target, cl)
                    assert result['certified'] == ordinary['smooth_primary']
                    assert result['common'] == ordinary['smooth_feasible']
                    first, second = [cl.refs[fr.w] for fr in frames]
                    if label == 'original':
                        assert result['certified'] and (first, second) == (case.smooth_a, case.smooth_b)
                    rows.append(dict(panel=name, specimen=case['object'], target=target, encoding=label,
                                     winner_a=first, winner_b=second,
                                     same_labels_as_original=int((first, second) == (case.smooth_a, case.smooth_b)),
                                     **result))
            print('Checked', name, count, 'retained pairs', flush=True)
    table = pd.DataFrame(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / 'precision_by_pair.csv', index=False)
    print(table.groupby(['encoding', 'panel'])[['switch', 'common', 'certified', 'common_h_pass', 'common_colour_pass']].sum().to_string())


if __name__ == '__main__':
    main()
