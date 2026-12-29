"""Out-of-domain controls on the local speaker-verification heads and scorer.

AS-Norm2 follows Matějka et al., Interspeech 2017, Eq. (8), p. 1568.
https://www.isca-archive.org/interspeech_2017/matejka17_interspeech.pdf#page=2
The cosine backend, trial rounding and standard-deviation floor below are
protocol choices. They are not implied by the paper's normalization formula.
"""

import numpy as np


def _bank(x, name):
    x = np.asarray(x)
    if x.dtype.kind not in "iuf" or x.ndim != 3 or not x.size:
        raise ValueError(f"{name} needs a real nonempty [services,items,dimension] bank")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or np.max(np.abs(np.linalg.norm(x, axis=-1) - 1.0)) > 1e-5:
        raise ValueError(f"{name} needs finite, unit-normalized rows")
    return x


def _stats(scores, selection):
    """Group each source vector by each opposite endpoint's cohort list."""
    m, r, _ = scores.shape
    _, c, k = selection.shape
    means = np.empty((m, r, c))
    sds = np.empty_like(means)
    # Limit the size of the temporary [M,rows,columns,k] score bank.
    chunk = max(1, (1 << 20) // (m * c * k))
    for lo in range(0, r, chunk):
        sl = slice(lo, lo + chunk)
        cells = np.take_along_axis(scores[:, sl, None, :], selection[:, None, :, :], axis=-1)
        means[:, sl] = cells.mean(-1)
        sds[:, sl] = np.maximum(cells.std(-1, ddof=0), 0.001)
    return means, sds


def cross(E, T, C, top):
    """Return unquantized AS-Norm2 scores Y and replayable auxiliary arrays.

    E[M,r,d], T[M,s,d], C[M,h,d] hold unit rows, with one common cohort
    index space on both sides of each service. Arithmetic uses float64.
    raw=round(E@T.T,5) has shape [M,r,s]. ec[M,r,h] and tc[M,s,h]
    are unrounded cohort scores. idx_e[M,r,top] and idx_t[M,s,top]
    rank each endpoint's own scores, descending, ties by lower cohort index.
    mu_e,std_e,mu_t,std_t all have shape [M,r,s]. At (i,j), use
    ec[i,idx_t[j]] for the first two and tc[j,idx_e[i]] for the latter.
    Population standard deviations are floored at 0.001. No rounding of Y.
    """
    E, T, C = _bank(E, "E"), _bank(T, "T"), _bank(C, "C")
    if E.shape[::2] != T.shape[::2] or T.shape[::2] != C.shape[::2]:
        raise ValueError("mismatched service counts or dimensions")
    if (
        not isinstance(top, (int, np.integer))
        or isinstance(top, (bool, np.bool_))
        or not 1 <= top <= C.shape[1]
    ):
        raise ValueError("top must be an integer within cohort size")
    raw = np.round(E @ T.swapaxes(1, 2), 5)
    ec, tc = E @ C.swapaxes(1, 2), T @ C.swapaxes(1, 2)
    idx_e = np.argsort(-ec, axis=-1, kind="stable")[..., :top].copy()
    idx_t = np.argsort(-tc, axis=-1, kind="stable")[..., :top].copy()
    mu_e, std_e = _stats(ec, idx_t)
    mu_t, std_t = (v.swapaxes(1, 2) for v in _stats(tc, idx_e))
    y = 0.5 * ((raw - mu_e) / std_e + (raw - mu_t) / std_t)
    return y, dict(
        raw=raw,
        ec=ec,
        tc=tc,
        idx_e=idx_e,
        idx_t=idx_t,
        mu_e=mu_e,
        std_e=std_e,
        mu_t=mu_t,
        std_t=std_t,
    )


def perturb(weights, kind):
    """Return new C-contiguous float32 arrays for both bias-free linear layers.

    'int8' is weight-only fake quantization. Per output row use zero point
    0, scale max(abs(row))/127 and nearest-even rounding to [-127,127].
    Quantize and dequantize in float64 then return float32. All-zero rows
    remain zero. No integer inference or activation quantization is assumed.

    'prune20' independently selects exactly (N+2)//5 positions per N-entry
    matrix, i.e. the nearest integer to 20% (exact when N is divisible by 5).
    Order by increasing absolute magnitude, breaking ties by row-major index.
    Existing zeros count toward the quota. If already sparser than 20%, the
    procedure does not restore any weights. Neither mode changes the input.
    """
    keys = ("map.0.weight", "map.2.weight")
    if not isinstance(weights, dict) or set(weights) != set(keys):
        raise ValueError("expected exactly the two residual-head weight matrices")
    if kind not in ("int8", "prune20"):
        raise ValueError("unknown weight transformation")
    out = {}
    for key in keys:
        w = weights[key]
        if (
            not isinstance(w, np.ndarray)
            or w.dtype != np.float32
            or w.ndim != 2
            or not w.size
            or not np.isfinite(w).all()
        ):
            raise ValueError(f"{key} needs a finite nonempty float32 matrix")
        if kind == "int8":
            v = w.astype(np.float64)
            scale = np.abs(v).max(axis=1, keepdims=True) / 127.0
            scale[scale == 0.0] = 1.0
            codes = np.clip(np.rint(v / scale), -127.0, 127.0)
            out[key] = np.ascontiguousarray(codes * scale, dtype=np.float32)
        else:
            pruned = w.copy(order="C")
            count = (pruned.size + 2) // 5
            order = np.argsort(np.abs(pruned.ravel()), kind="stable")
            pruned.ravel()[order[:count]] = 0.0
            out[key] = pruned
    return out
