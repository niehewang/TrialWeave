"""Three fixed-panel adaptations of published model fingerprint scores.

X[k] contains local candidate scores. Y[m] contains one service's scores.
No labels, fitted parameters, queries, random state or other service are used.
See PROTOCOL.md for sources, assumptions and nonidentifiability at ties.
"""

import numpy as np

__all__ = ["extra_controls"]
_EPS = 64 * np.finfo(np.float64).eps


def _check(a):
    a = np.asarray(a)
    if a.dtype.kind not in "iuf":
        raise TypeError("expected real numerical scores")
    if a.ndim != 3 or not len(a) or a.shape[1] != a.shape[2] or a.shape[1] < 4:
        raise ValueError("expected a nonempty stack of square panels, n >= 4")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("all scores must be finite")
    return a


def _unit(a):
    """Row normalization with a zero-vector extension, safe at extreme scales."""
    scale = np.max(np.abs(a), axis=-1, keepdims=True)
    z = np.divide(a, scale, out=np.zeros_like(a), where=scale > 0)
    norm = np.sqrt(np.sum(z * z, axis=-1, keepdims=True))
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)


def _profiles(a, left, right):
    u = _unit(a)
    # ModelDiff, Definition 2. All unordered pairs of aligned profiles.
    gram = u @ u.swapaxes(-1, -2)
    d = 1.0 - np.clip(gram[:, left, right], -1.0, 1.0)
    zero = ~np.any(u, axis=-1)
    d[(d <= _EPS) | (zero[:, left] & zero[:, right])] = 0.0
    # Center the *cloud* of unit rows, preserving coordinate correspondence.
    centered = u - u.mean(axis=1, keepdims=True)
    return _unit(d), centered


def _aligned(p, q):
    """Negative POSTER Eq. (32) for unit profiles, centered, unit scale."""
    # p has shape (n,n), q has shape (K,n,n). With row vectors use U V^T.
    u, _, vh = np.linalg.svd(p.T @ q, full_matrices=False)
    diff = p @ (u @ vh) - q
    return -np.sum(diff * diff, axis=(1, 2)) / p.shape[0]


def _votes(a, left, right):
    # Comparisons on raw values to preserve quantization ties.
    b, c = a[:, :, left], a[:, :, right]
    return (b > c).astype(np.float64) - (b < c)


def _xlogx(p):
    return p * np.log(p, out=np.zeros_like(p), where=p > 0)


def _fbi(a, b, c):
    """FBI binary entropy normalization from three joint sign moments."""
    ha = -_xlogx((1 + a) / 2) - _xlogx((1 - a) / 2)
    hb = -_xlogx((1 + b) / 2) - _xlogx((1 - b) / 2)
    joint_term = np.zeros_like(c)
    for i in (-1, 1):
        for j in (-1, 1):
            p = np.maximum(0.0, (1 + i * a + j * b + (i * j) * c) / 4)
            joint_term += _xlogx(p)
    denom = np.minimum(ha, hb)
    mi = ha + hb + joint_term
    mi[mi < _EPS] = 0.0
    score = np.divide(mi, denom, out=np.zeros_like(mi), where=denom > 0)
    return np.clip(score, 0.0, 1.0)


def extra_controls(X, Y):
    """Return one (M,K) float64 array per score, higher is closer.

    X is (K,n,n), Y is (M,n,n), n >= 4. FBI uses the entire local bank
    for its majority reference, independently of Y. Each service is scored
    separately. Values for a constant service are tied at zero in each method.
    """
    x, y = _check(X), _check(Y)
    if x.shape[1:] != y.shape[1:]:
        raise ValueError("candidate and service panel sizes must agree")
    n = x.shape[1]
    left, right = np.triu_indices(n, k=1)
    shape = (len(y), len(x))
    ddv, align = np.zeros(shape), np.zeros(shape)
    a, b, c = np.zeros(len(x)), np.zeros((len(y), 1)), np.zeros(shape)
    # Block the pair dimension in FBI to cap peak space for large panels.
    step = max(1, 262144 // (n * max(len(x), len(y))))
    for xx, yy in ((x, y), (x.swapaxes(1, 2), y.swapaxes(1, 2))):
        dx, q = _profiles(xx, left, right)
        dy, p = _profiles(yy, left, right)
        for m in range(len(y)):
            ddv[m] += 0.5 * (dx @ dy[m])
            align[m] += 0.5 * _aligned(p[m], q)
        for start in range(0, len(left), step):
            sl = slice(start, start + step)
            vx = _votes(xx, left[sl], right[sl]).reshape(len(x), -1)
            vy = _votes(yy, left[sl], right[sl]).reshape(len(y), -1)
            r = np.sign(vx.sum(axis=0))
            a += vx @ r
            b[:, 0] += vy @ r
            c += vy @ vx.T
    count = 2 * n * len(left)
    fbi = _fbi(a[None, :] / count, b / count, c / count)
    out = {"ModelDiff_DDV": np.clip(ddv, 0, 1), "FBI_NMI": fbi, "POSTER_Align": align}
    constant = np.all(y == y[:, :1, :1], axis=(1, 2))
    for score in out.values():
        score[constant] = 0.0
    return out
