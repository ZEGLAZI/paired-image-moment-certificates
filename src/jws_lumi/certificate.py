"""Necessity of one shape measurement at a common observation of two RGB images."""
import numpy as np

EPS_H = 1e-5
EPS_F = 1e-3
TOL = 1e-8


def robust_margin(cl, h, f, z, y, eh, ef):
    """Lower bound on winner y against every rival over the full observation ball."""
    g = cl.g
    radius = float(np.sqrt(f @ f + z @ z))
    if radius <= ef:
        raise ValueError("The normalization ball contains the origin")
    similarity = h + (g.F @ f + g.U @ z) / radius
    scores = (similarity * (8 + similarity) / 39) @ g.m.A + g.m.prior
    contrast = g.m.A[:, [y]] - g.m.A
    linear = contrast * (8 + 2 * similarity[:, None])

    # The tangent to the ball around (f,z) gives the maximal chord after normalization.
    q = ef / radius
    chord = q * np.sqrt(2 / (1 + np.sqrt(1 - q * q)))
    colour = np.column_stack((g.F, g.U))
    delta = eh + np.linalg.norm(colour, axis=1) * chord
    linear_error = eh * np.abs(linear).sum(axis=0) + chord * np.linalg.norm(colour.T @ linear, axis=0)
    quadratic_error = (delta ** 2) @ np.maximum(0, -contrast)
    lower = scores[y] - scores - (linear_error + quadratic_error) / 39 - 5e-12
    lower[y] = np.inf
    return float(lower.min())


def check(a, b, cl):
    different = np.flatnonzero(a.z != b.z)
    k = int(different[0]) if len(different) == 1 else -1
    h = (a.h + b.h) / 2
    f = (a.f + b.f) / 2
    dh = float(np.abs(a.h - b.h).max())
    df = float(np.linalg.norm(a.f - b.f))
    raw = int(np.count_nonzero(a.raw != b.raw))
    switch = a.w != b.w
    exact = bool(switch and k >= 0 and raw == 0 and min(a.margin, b.margin) > TOL)
    result = dict(k=k, delta_groups=len(different), class_switch=int(switch), raw_changes=raw,
                  dh=dh, df=df, margin_a=a.margin, margin_b=b.margin, exact=int(exact), primary=0,
                  strict=0, loose=0, stable_margin=int(min(a.margin, b.margin) >= 1e-4),
                  lower_a=np.nan, lower_b=np.nan, first_selected=0, online_both_immediate=0, prefix=-1)
    if not switch or k < 0:
        return result

    for scale, name in ((.1, 'strict'), (1., 'primary'), (10., 'loose')):
        eh, ef = scale * EPS_H, scale * EPS_F
        if dh > 2 * eh + 1e-15 or df > 2 * ef + 1e-15:
            continue
        la = robust_margin(cl, h, f, a.z, a.w, eh, ef)
        lb = robust_margin(cl, h, f, b.z, b.w, eh, ef)
        if name == 'primary':
            result.update(lower_a=la, lower_b=lb)
        result[name] = int(min(la, lb) > TOL)

    if exact or any(result[name] for name in ('strict', 'primary', 'loose')):
        ya, trace_a = cl.path(h, f, a.z)
        yb, trace_b = cl.path(h, f, b.z)
        if ya == a.w and yb == b.w:
            assert k in trace_a and k in trace_b
            pos = trace_a.index(k)
            assert trace_a[:pos + 1] == trace_b[:trace_b.index(k) + 1]
            result.update(first_selected=int(trace_a[0] == k),
                          online_both_immediate=int(trace_a[-1] == trace_b[-1] == k), prefix=pos)
    return result
