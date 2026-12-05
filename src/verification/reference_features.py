"""CPU reference extraction for the three-scale wavelet witness experiment.

The filter taps are read from the published pytorch-wavelets 1.3.0 data files.
Only NumPy and SciPy perform arithmetic. Region and orientation order agrees
with jws_measure/features.py. This implementation is for evaluation.
"""
from functools import lru_cache
from importlib.metadata import distribution
from math import sqrt

import numpy as np
from scipy.special import gammaln, ndtri
from scipy.stats import rankdata

LEVELS = (4, 2, 1)
BETA = np.geomspace(0.3, 3.5, 160)
LOG_BETA = np.log(BETA)
RATIO = np.exp(gammaln(7/(2*BETA)) + gammaln(3/(2*BETA)) - 2*gammaln(5/(2*BETA)))


@lru_cache(maxsize=1)
def taps():
    package = distribution("pytorch-wavelets")
    if package.version != "1.3.0":
        raise ValueError("Reference filter data require pytorch-wavelets==1.3.0")
    folder = package.locate_file("pytorch_wavelets/dtcwt/data")
    kernels = {}
    for family, names in (("near_sym_b", ("h0o","h1o")), ("qshift_b", ("h0a","h0b","h1a","h1b"))):
        with np.load(folder / (family + ".npz"), allow_pickle=False) as data:
            for name in names:
                # The fitted score used the single-precision filter coefficients.
                kernels[name] = data[name].ravel()[::-1].astype(np.float32).astype(np.float64)
    return kernels


def opponent(rgb):
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] != 3 or any(n % 32 for n in a.shape[:2]):
        raise ValueError("Expected H x W x 3 RGB with dimensions divisible by 32")
    if a.dtype in (np.uint8, np.uint16):
        x = a.astype(np.float32) / np.float32(np.iinfo(a.dtype).max)
    elif a.dtype.kind == "f" and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1:
        x = a.astype(np.float32)
    else:
        raise ValueError("Expected finite normalized floats or uint8/uint16 RGB")
    r, g, b = np.moveaxis(x, -1, 0)
    # Keep the binary32 R+G used when the matched integer pairs were constructed.
    rg = (r + g).astype(np.float64)
    r, g, b = (band.astype(np.float64) for band in (r, g, b))
    return np.stack(((rg+b)/sqrt(3), (r-g)/sqrt(2), (rg-2*b)/sqrt(6)))


def valid_filter(x, weights, stride):
    length = (x.shape[-1] - len(weights)) // stride + 1
    result = np.zeros((*x.shape[:-1], length), dtype=np.float64)
    for offset, weight in enumerate(weights):
        # A separate multiply and add fixes the summation order for every pixel.
        result += x[..., offset:offset + stride*length:stride] * weight
    return result


def axis_filter(x, axis, name, first_level):
    a = np.moveaxis(x, axis, -1)
    kernel = taps()
    if first_level:
        w = kernel[name + "o"]
        width = len(w)//2
        edge = np.pad(a, [(0,0)]*(a.ndim-1) + [(width,width)], mode="symmetric")
        out = valid_filter(edge, w, 1)
    else:
        wa, wb = kernel[name+"b"], kernel[name+"a"]
        width = len(wa)
        edge = np.pad(a, [(0,0)]*(a.ndim-1) + [(width,width)], mode="symmetric")
        even = valid_filter(edge[..., 2::2], wa, 2)
        odd = valid_filter(edge[..., 3::2], wb, 2)
        bands = (odd, even) if name == "h1" else (even, odd)
        out = np.stack(bands, axis=-1).reshape(*even.shape[:-1], 2*even.shape[-1])
    return np.moveaxis(out, -1, axis)


def quadrants(band):
    y = band / sqrt(2)
    a, b = y[:,::2,::2], y[:,::2,1::2]
    c, d = y[:,1::2,::2], y[:,1::2,1::2]
    return (a-d, b+c), (a+d, b-c)


def transform(rgb):
    low = opponent(rgb)
    coefficients = []
    for scale in range(3):
        first = scale == 0
        row_low = axis_filter(low, 2, "h0", first)
        row_high = axis_filter(low, 2, "h1", first)
        low = axis_filter(row_low, 1, "h0", first)
        h = quadrants(axis_filter(row_low, 1, "h1", first))
        d = quadrants(axis_filter(row_high, 1, "h1", first))
        v = quadrants(axis_filter(row_high, 1, "h0", first))
        oriented = (h[0], d[0], v[0], v[1], d[1], h[1])
        coefficients.append(tuple(np.stack(bands, axis=1) for bands in zip(*oriented)))
    return coefficients


def resize_plane(a, side, axis):
    """Linear interpolation at pixel centres, replicating the boundary sample."""
    n = a.shape[axis]
    if side == n:
        return a
    position = np.clip((np.arange(side)+0.5)*n/side - 0.5, 0, n-1)
    lo = position.astype(np.intp)
    w = position-lo
    shape = [1]*a.ndim
    shape[axis] = side
    return np.take(a,lo,axis=axis)*(1-w.reshape(shape)) + np.take(a,np.minimum(lo+1,n-1),axis=axis)*w.reshape(shape)


def cells(a, grid):
    """Channels x H x W to row-major regional samples x channels."""
    channels,h,w = a.shape
    return np.ascontiguousarray(a.reshape(channels,grid,h//grid,grid,w//grid)
                                .transpose(1,3,2,4,0).reshape(grid*grid,-1,channels))


def half(values):
    return values.astype(np.float16).astype(np.float64)


def covariance(x):
    # Explicit dot-product contraction avoids a backend-selected matrix product.
    return np.einsum("bni,bnj->bij", x, x, optimize=False) / max(1,x.shape[1]-1)


def regularize(a):
    return (a+a.swapaxes(-1,-2))*0.5 + np.eye(a.shape[-1])*1.e-4


def log_upper(a):
    values, vectors = np.linalg.eigh(regularize(a))
    logged = np.einsum("bik,bk,bjk->bij", vectors, np.log(values.clip(1.e-6)), vectors, optimize=False)
    i,j = np.triu_indices(a.shape[-1])
    return logged[:,i,j]


def luminance(nine, grid):
    x = cells(nine, grid)
    u = (rankdata(x, axis=1, method="average") - 0.5) / x.shape[1]
    z = ndtri(np.clip(u, (1-0.99999)/2, (1+0.99999)/2))
    cov = covariance(z - z.mean(1,keepdims=True))
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2).clip(1.e-8))
    corr = cov / (sd[:,:,None] * sd[:,None,:]).clip(1.e-8)
    return half(log_upper(regularize(corr)))


def colour(real, grid, continuous):
    c,o,h,w = real.shape
    x = cells(real.reshape(c*o,h,w),grid).reshape(grid*grid,-1,c,o)
    x = np.ascontiguousarray(x.transpose(0,1,3,2).reshape(grid*grid,-1,c))
    x -= x.mean(1,keepdims=True)
    cov = regularize(covariance(x))
    scale = np.linalg.det(cov).clip(1.e-12)**(1/6)
    scatter = regularize(cov / scale[:,None,None]**2)
    q = np.einsum("bni,bij,bnj->bn", x, np.linalg.inv(cov), x, optimize=False).clip(1.e-8)
    ratio = (q*q).mean(1)/np.square(q.mean(1)).clip(1.e-8)
    indices = abs(ratio[:,None]-RATIO).argmin(1)
    raw = half(np.column_stack((log_upper(scatter), np.log(scale), LOG_BETA[indices])))
    if continuous:
        raw[:,-1] = np.interp(ratio, RATIO[::-1], LOG_BETA[::-1])
    return raw


def upper_features(a, dim, orbit=False):
    i,j = np.triu_indices(dim)
    a[:,:len(i)] *= np.where(i == j,1.0,sqrt(2))
    if not orbit:
        return a.mean(0)
    groups = {}
    for idx,(left,right) in enumerate(zip(i,j)):
        key = min(tuple(sorted(((left+t)%6 if left<6 else left,
                                (right+t)%6 if right<6 else right))) for t in range(6))
        groups.setdefault(key, []).append(idx)
    return np.stack([a[:,ids].mean(1) for ids in groups.values()],1).mean(0)


def blocks(rgb, continuous):
    coeff = transform(rgb)
    powers = [r*r+i*i for r,i in coeff]
    mags = [np.sqrt(p[0]+1.e-10) for p in powers]
    mid = mags[1]
    h,w = mid.shape[-2:]
    means = [resize_plane(resize_plane(m.mean(0), h, 0), w, 1) for m in mags]
    nine = np.concatenate((mid,np.stack(means)))
    log = lambda a: np.log(np.maximum(a,1.e-10))
    energy = log(np.square(cells(nine,4)).mean(1))
    energy[:,:6] = np.sort(energy[:,:6],axis=1)
    rings, pilot = [], []
    for (real,_),p in zip(coeff,powers):
        c,o,h,w = real.shape
        z = cells(real.reshape(c*o,h,w),4).reshape(16,-1,c,o)
        rings.append(log(np.square(z).mean((1,3))))
        pilot.append(log(cells(p[0],4).mean(1).mean(1)))
    out = dict(E7=half(energy), E8=half(np.concatenate(rings,1)), P=half(np.stack(pilot,axis=1)))
    for grid in LEVELS:
        out[f"L{grid}"] = upper_features(luminance(nine,grid),9,True)
    for s,(real,_) in enumerate(coeff):
        for grid in LEVELS:
            out[f"C{s}{grid}"] = upper_features(colour(real,grid,continuous),3)
    return out
