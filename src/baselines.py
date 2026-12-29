"""Score-only comparisons of complete enrollment-by-probe trial matrices.

See PROTOCOL.md for references, adaptation details and zero-norm conventions.
All methods operate on the same n*n measurements. No identity labels are used.
"""

import numpy as np


__all__ = ["score_bank"]
_CHUNK_CELLS = 262144
_TOL = 64 * np.finfo(np.float64).eps
_METHODS = (
    "SAC_normal",
    "SAC_FRI",
    "Linear_CKA",
    "RSA",
    "DistanceCorr",
    "Pearson",
    "Cosine",
    "Spearman",
    "DoubleCenter",
)


def _real_array(a):
    a = np.asarray(a)
    if a.dtype.kind not in "fiu":
        raise TypeError("expected real numerical scores")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("all scores must be finite")
    return a


def _unit(a):
    """Normalize each last-axis vector. Near-zero vectors map to zero."""
    norm = np.sqrt(np.einsum("...i,...i->...", a, a))[..., None]
    return np.divide(a, norm, out=np.zeros_like(a), where=norm > _TOL)


def _flat(a):
    return a.reshape(len(a), -1)


def _center(a):
    return a - a.mean(axis=-1, keepdims=True)


def _double_center(a):
    z = _center(a)
    return z - z.mean(axis=-2, keepdims=True)


def _midranks(a):
    """One-based average ranks within each row, never pooling candidates."""
    order = np.argsort(a, axis=1, kind="stable")
    sorted_a = np.take_along_axis(a, order, axis=1)
    start = np.ones_like(a, dtype=bool)
    start[:, 1:] = sorted_a[:, 1:] != sorted_a[:, :-1]
    index = np.flatnonzero(start)
    length = np.diff(np.append(index, a.size))
    mid = (index % a.shape[1]) + (length + 1) * 0.5
    result = np.empty_like(a, dtype=np.float64)
    np.put_along_axis(result, order, np.repeat(mid, length).reshape(a.shape), axis=1)
    return result


def _gram(a):
    return a @ a.swapaxes(-1, -2)


def _profiles(a, triangle):
    """Rows are aligned observations. Columns supply response coordinates."""
    fri = _gram(_unit(a))

    # Linear CKA uses the Gram of feature-centered response profiles.
    centered = a - a.mean(axis=1, keepdims=True)
    centered[np.abs(centered) < _TOL] = 0.0
    centered = _unit(_flat(centered)).reshape(a.shape)
    gram = _gram(centered)
    cka = _unit(_flat(gram))

    # Reuse the Gram, but use ordinary Euclidean distances, not squares.
    diag = np.diagonal(gram, axis1=1, axis2=2)
    scale = diag[:, :, None] + diag[:, None, :]
    d2 = scale - 2 * gram
    d2[d2 <= _TOL * scale] = 0.0
    dist = _unit(_flat(_double_center(np.sqrt(d2))))

    # RSA ranks pattern correlation distances. Round only the *derived*
    # distances to make duplicate correlations reproducible across BLASes.
    corr = _gram(_unit(_center(a)))[:, triangle[0], triangle[1]]
    rdm = np.round(1 - np.clip(corr, -1, 1), 12)
    rsa = _unit(_center(_midranks(rdm)))
    return _flat(fri), cka, rsa, dist


def _features(raw, triangle):
    # A per-matrix positive scale prevents squared-norm overflow. Only
    # scale-invariant features use it. Rank the original scores at full precision.
    scale = np.max(np.abs(raw), axis=(1, 2), keepdims=True)
    a = np.divide(raw, scale, out=np.zeros_like(raw), where=scale > 0)
    profiles = (_profiles(a, triangle), _profiles(a.swapaxes(1, 2), triangle))
    vectors = {
        "Pearson": _unit(_center(_flat(a))),
        "Cosine": _unit(_flat(a)),
        "Spearman": _unit(_center(_midranks(_flat(raw)))),
        "DoubleCenter": _unit(_flat(_double_center(a))),
    }
    return profiles, vectors


def _dot(a, one):
    return np.clip(np.einsum("ki,i->k", a, one[0]), -1.0, 1.0)


def _negative_mae(x, y):
    # The usual cosine/AS-norm range needs no rescaling. For very large finite
    # scores normalize before summing, saturating only unrepresentable values.
    limit = np.finfo(np.float64).max
    size = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    if size < limit / (4 * y.size):
        return -np.abs(x - y).mean(axis=(1, 2))
    scale = np.maximum(np.max(np.abs(x), axis=(1, 2)), np.max(np.abs(y)))
    scale = np.maximum(scale, 1.0)
    den = scale[:, None, None]
    delta = np.abs(x / den - y / den).mean(axis=(1, 2))
    with np.errstate(over="ignore"):
        return -np.minimum(scale * delta, limit)


def score_bank(X, y):
    """Return nine higher-is-better float64 score vectors of shape (K,).

    X is a (K, n, n) bank of reference trial scores. y is the visible (n, n)
    matrix for one system. Rows and columns are disjoint sets of utterances,
    so all n*n entries count, including the diagonal. Require n >= 4, K >= 1.
    Inputs are read-only. A zero norm contributes zero to normalized products.
    """
    X, y = _real_array(X), _real_array(y)
    if y.ndim != 2 or y.shape[0] != y.shape[1] or y.shape[0] < 4:
        raise ValueError("y must have shape (n, n), n >= 4")
    if X.ndim != 3 or X.shape[0] == 0 or X.shape[1:] != y.shape:
        raise ValueError("X must have shape (K, n, n), K >= 1, matching y")
    triangle = np.triu_indices(y.shape[0], k=1)
    observed, target = _features(y[None, :, :], triangle)
    result = {name: np.zeros(len(X), dtype=np.float64) for name in _METHODS}
    step = max(1, _CHUNK_CELLS // y.size)
    for start in range(0, len(X), step):
        sl = slice(start, start + step)
        batch = X[sl]
        reference, raw = _features(batch, triangle)
        result["SAC_normal"][sl] = _negative_mae(batch, y)
        for name, features in raw.items():
            result[name][sl] = _dot(features, target[name])
        for (f, c, r, d), (fo, co, ro, do) in zip(reference, observed):
            result["SAC_FRI"][sl] -= 0.5 * np.abs(f - fo).mean(axis=1)
            result["Linear_CKA"][sl] += 0.5 * np.maximum(_dot(c, co), 0)
            result["RSA"][sl] += 0.5 * _dot(r, ro)
            result["DistanceCorr"][sl] += 0.5 * np.sqrt(np.maximum(_dot(d, do), 0))
    return result
