"""Common outward-rounded primitives. Stored binary inputs are exact dyadics."""
import math
from pathlib import Path
import numpy as np
from flint import arb, arb_mat, ctx

ctx.prec = 128
GUARD = arb(1) / 100000000
EH = arb(1) / 100000
EX = arb(1) / 1000


def exact(value):
    if isinstance(value, arb):
        return value
    value = float(value)
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite input")
    return arb(value)


def vec(values):
    return [exact(x) for x in values]


def col(values):
    values = list(values)
    return arb_mat(len(values), 1, values)


def row(values):
    return col(values).transpose()


def matrix(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ArithmeticError("nonfinite matrix")
    return arb_mat(*values.shape, values.ravel().tolist())


def diag_times(values, mat):
    return arb_mat(mat.nrows(), mat.ncols(),
                   [v * mat[i, j] for i, v in enumerate(values) for j in range(mat.ncols())])


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), arb(0))


def norm(a):
    return dot(a, a).sqrt()


def floor64(v):
    if not v.is_finite():
        raise ArithmeticError("nonfinite enclosure")
    return math.nextafter(float(v.lower()), -math.inf)


def ceil64(v):
    if not v.is_finite():
        raise ArithmeticError("nonfinite enclosure")
    return math.nextafter(float(v.upper()), math.inf)


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def evidence_root():
    import os
    p = Path(os.environ.get("JWS_EVIDENCE", Path(__file__).resolve().parents[1])).resolve()
    require((p / 'jws_measure/results').is_dir(), "extract S1 and S2 first")
    return p
