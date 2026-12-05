"""Wavelet score enclosures shared by the historical and reference extractors."""
import numpy as np
from balls import matrix, col, vec, norm, exact, require, ceil64, floor64, GUARD, EH, EX


def model_arrays(cl):
    return {'M':np.column_stack((cl.g.F,cl.g.U)), 'A':np.asarray(cl.m.A),
            'prior':np.asarray(cl.m.prior), 'names':np.asarray(cl.refs,dtype=str)}


class Frozen:
    def __init__(self,cl,archive,key):
        ordinary=model_arrays(cl)
        frozen={name:archive[key+'_'+name] for name in ordinary}
        require(np.array_equal(ordinary['names'],frozen['names']),"reference label order changed")
        require(all(ordinary[n].shape==frozen[n].shape for n in ('M','A','prior')),"gallery dimension mismatch")
        self.coefficient_difference=max(float(np.max(np.abs(ordinary[n]-frozen[n]))) for n in ('M','A','prior'))
        require(np.isfinite(self.coefficient_difference),"nonfinite rebuilt gallery")
        self._use_arrays(frozen)

    @classmethod
    def from_arrays(cls, frozen):
        verifier = cls.__new__(cls)
        verifier._use_arrays(frozen)
        return verifier

    def _use_arrays(self, frozen):
        self.M=matrix(frozen['M'])
        self.mt=self.M.transpose()
        self.a=matrix(frozen['A'])
        self.pi=vec(frozen['prior'])
        self.row_norms=[norm(r) for r in self.M.tolist()]

    def similarities(self, h, x):
        r = norm(x)
        require(r > 0, "colour direction undefined")
        v = (self.M * col(x)).entries()
        return [hi + vi/r for hi, vi in zip(h, v)], r

    def margins(self, s, w):
        k = col([(8+t)*t/39 for t in s])
        scores = (self.a.transpose()*k).entries()
        scores = [p+x for p, x in zip(self.pi, scores)]
        return [scores[w]-v for v in scores]

    def branch(self, h, x, fr, radius_h, radius_x):
        s, r = self.similarities(h, x)
        actual, _ = self.similarities(vec(fr.h), vec(np.r_[fr.f, fr.z]))
        w = int(fr.w)
        observed = self.margins(actual, w)
        mid = self.margins(s, w)
        require(r > radius_x, "colour ball contains origin")
        q = radius_x / r
        chord = q * (2 / (1 + (1-q*q).sqrt())).sqrt()
        widths = [radius_h+n*chord for n in self.row_norms]
        bounds = []
        for j in range(len(self.pi)):
            if j == w:
                continue
            d = [self.a[i,w]-self.a[i,j] for i in range(len(s))]
            alpha = [v*(8+2*t) for v,t in zip(d,s)]
            loss = radius_h*sum(abs(t) for t in alpha)
            loss += chord*norm((self.mt*col(alpha)).entries())
            loss += sum((-v).nonnegative_part()*width*width for v,width in zip(d,widths))
            bounds.append((j, mid[j]-loss/39, observed[j]))
        return bounds


def margin_record(model, cl, arrays, k, *, native=False, details=None):
    frames = [cl.run(x) for x in arrays]
    hs = [vec(frame.h) for frame in frames]
    xs = [vec(np.r_[frame.f,frame.z]) for frame in frames]
    coord = len(frames[0].f) + k
    dh = max(abs(a - b).upper() for a, b in zip(*hs))
    dx = norm([a - b for i,(a,b) in enumerate(zip(*xs)) if i != coord])
    mid_h = [(a + b)/2 for a,b in zip(*hs)]
    mid_x = [(a + b)/2 for a,b in zip(*xs)]
    bounds = []
    obs = []
    for side, frame in zip("ab", frames):
        x = mid_x.copy()
        x[coord] = exact(frame.z[k])
        rivals = model.branch(mid_h, x, frame, EH, EX)
        if details is not None:
            for rival, bound, observed in rivals:
                details.append(dict(side=side, target=k, winner=str(cl.refs[frame.w]),
                                    rival=str(cl.refs[rival]), bound=floor64(bound),
                                    observed=floor64(observed)))
        bounds.extend(m[1] for m in rivals)
        obs.extend(m[2] for m in rivals)
    swaps = frames[0].w != frames[1].w and frames[0].z[k] != frames[1].z[k]
    common = dh <= 2 * EH and dx <= 2 * EX
    observed_pass = all(v > GUARD for v in obs)
    cert = swaps and common and observed_pass and all(v > GUARD for v in bounds)
    labels = [str(cl.refs[f.w]) for f in frames]
    raw_equal = all(np.array_equal(getattr(frames[0], attr),getattr(frames[1], attr)) for attr in ("h","f","raw"))
    other_shapes_equal = np.array_equal(np.delete(frames[0].z,k),np.delete(frames[1].z,k))
    exact_obs = raw_equal and other_shapes_equal and swaps and observed_pass
    if native:
        cert = cert and other_shapes_equal
    return dict(certified=int(cert), winner_a=labels[0], winner_b=labels[1],
                common=int(common), exact=int(exact_obs), raw_equal=int(raw_equal), other_shapes_equal=int(other_shapes_equal),
                h_upper=ceil64(dh), colour_upper=ceil64(dx),
                min_observed_lower=min(floor64(v) for v in obs),
                min_ball_lower=min(floor64(v) for v in bounds))

