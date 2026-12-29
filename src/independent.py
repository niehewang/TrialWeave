"""Independent replay of saved crossed-panel evidence. NumPy only.

verify(X,Y,step,delta,st,w,margin,a,b) checks the complete Cartesian product.
X[K,n,n] is a declared five-decimal cosine bank. Y[M,n,n] is on a
zero-origin score grid. st,margin are integer [M,K], w integer [M,K,n,n],
and a,b are [M,K,2n] endpoint offsets and gains, rows first. All outputs
are JSON-compatible summary scalars. Failures raise, including shape errors.
No optimization, score matching, or production certificate code is used.
"""

from decimal import Decimal, ROUND_CEILING
from fractions import Fraction

import numpy as np

_I64 = int(np.iinfo(np.int64).max)


def _array(name, x, shape=None, integer=False):
    x = np.asarray(x)
    if x.dtype.kind not in ("iu" if integer else "iuf"):
        raise ValueError(f'{name} must be {"integer" if integer else "real"}')
    if shape is not None and x.shape != shape:
        raise ValueError(f"{name} shape {x.shape}, expected {shape}")
    return x


def _finite(name, x):
    v = np.asarray(x, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError(f"{name} must be finite")
    return v


def _cosines(X):
    X = _finite("X", _array("X", X))
    if X.ndim != 3 or X.shape[-1] != X.shape[-2] or not X.size:
        raise ValueError("X must be a nonempty bank of square panels")
    if X.shape[-1] ** 2 > 10**9 or np.max(np.abs(X)) > 1.0:
        raise ValueError("invalid panel dimensions or cosine")
    xi = np.rint(X * 100000.0).astype(np.int64)
    if not np.array_equal(X, xi / 100000.0):
        raise ValueError("X must be the canonical float64 five-decimal grid")
    return X, xi


def _number(name, value):
    return float(_finite(name, _array(name, value, ())))


def _fail_if(bad, i, j, msg):
    if np.any(bad):
        k = np.flatnonzero(bad)[0]
        raise ValueError(f"{msg} at observation {i[k]}, candidate {j[k]}")


def _support(v, vx, axis, ticks):
    """Upper bound for one side of the bipartite panel in 1e-5 units."""
    # An endpoint contributes 500 times the positive part of
    # sum(v*x_int) + ceil(sum(abs(v))*delta*1e5). For integer grid radius
    # ticks=ceil(delta*1e12), use ceil(z)=-floor(-z). Splitting the negative
    # numerator makes the fractional product < 1e16 even at delta=2.
    term = vx.sum(axis=axis)
    if ticks:
        t = np.abs(v).sum(axis=axis)
        whole, rem = divmod(-ticks, 10_000_000)
        term -= whole * t + (rem * t) // 10_000_000
    return np.maximum(term, 0).sum(1)


def _negative(x, y, v, claimed, i, j, p, q, ticks):
    # n^2 and each |v| are <=1e9 before any reduction, so mass and all
    # marginal sums here are <=1e18. Exclude INT64_MIN before abs.
    _fail_if(((v > 10**9) | (v < -(10**9))).any((1, 2)), i, j, "weight range")
    size = np.abs(v).sum((1, 2))
    _fail_if((size <= 0) | (size > 10**9), i, j, "contrast mass")
    _fail_if(v.sum(1).any(1) | v.sum(2).any(1), i, j, "unbalanced contrast")
    # With mass <=1e9, |sum(v*y_int)|<=4e18, |sum(v*x_int)|<=1e14.
    # Twice the first minus mass stays in int64. Across both endpoint
    # sets the total positive support is <=6e14+2*n.
    signal = 2 * (v * y).sum((1, 2)) - size
    _fail_if((signal <= 0) | (claimed <= 0), i, j, "nonpositive evidence")
    vx = v * x
    cost = _support(v, vx, 1, ticks) + _support(v, vx, 2, ticks)
    # Factors are positive. Subtraction of two nonnegative signed int64
    # values is safe iff each product fits. Else use Python integers.
    A, B = 100000 * p, 1000 * q
    if max(A * int(signal.max()), B * int(cost.max())) > _I64:
        signal, cost = signal.astype(object), cost.astype(object)
    actual = A * signal - B * cost
    _fail_if(actual != claimed, i, j, "integer margin mismatch")
    return float(np.min(claimed / size) / (200000 * q))


def _positive(x, y, a, b, i, j, half, delta):
    n = x.shape[-1]
    _fail_if(~np.isfinite(a).all(1) | ~np.isfinite(b).all(1), i, j, "nonfinite primal witness")
    _fail_if(((b < 0.0) | (b > 500.0)).any(1), i, j, "gain outside [0,500]")
    # Independently intersect the interval swept by the cosine uncertainty
    # with the interval that would quantize to the observed score.
    with np.errstate(over="raise", invalid="raise"):
        rows = a[:, :n, None]
        cols = a[:, None, n:]
        g = b[:, :n, None] + b[:, None, n:]
        left = rows + cols + (x - delta) * g
        right = rows + cols + (x + delta) * g
        required = np.maximum(left - y, y - right)
        err = np.abs(rows + cols + x * g - y)
        mag = np.abs(rows) + np.abs(cols) + (np.abs(x) + delta) * g + np.abs(y) + 1.0
        guard = 32 * np.finfo(np.float64).eps * mag
        tol = 2e-8 * np.maximum(np.abs(y).max((1, 2)), max(1.0, half))
        _fail_if(
            (required + guard).max((1, 2)) >= half - tol,
            i,
            j,
            "primal witness lacks a strict interior",
        )
        need = max(0.0, float(required.max()))
    return need, float(err.max()), float(b.max())


def verify(X, Y, step, delta, st, w, margin, a, b):
    """Replay all pairs in bounded blocks. Raises on inconsistent evidence.

    A -1 must have a strictly positive, matching integer margin. A +1 needs
    finite offsets and bounded gains giving strict interval overlap. A 0
    contributes only to the unresolved count. Unused contrasts and margins
    must be zero. Undefined primal coefficients outside +1 are ignored.

    min_normalized_margin is in score units after dividing the positive
    integer margin by 2*q*1e5*||w||_1 for step=p/q. max_feasible_residual
    is the largest required half-width after cosine uncertainty is allowed.
    max_abs_error is before allowing this uncertainty. Empty strata use None.
    """
    X, xi = _cosines(X)
    K, n, _ = X.shape
    Y = _finite("Y", _array("Y", Y))
    if Y.ndim != 3 or Y.shape[1:] != (n, n) or not Y.size:
        raise ValueError("Y must be nonempty [M,n,n]")
    M = len(Y)
    step, delta = _number("step", step), _number("delta", delta)
    if step <= 0.0 or not 0.0 <= delta <= 2.0:
        raise ValueError("invalid step or cosine radius")
    h = Fraction(str(step)).limit_denominator(10**7)
    p, q = h.numerator, h.denominator
    if not 0 < p <= _I64 or abs(float(h) - step) > 2e-15 * step:
        raise ValueError("invalid rational grid")
    ticks = int((Decimal(str(delta)) * 10**12).to_integral_value(rounding=ROUND_CEILING))
    if np.max(np.abs(Y)) / float(h) > 4e9:
        raise ValueError("score exceeds fixed-point range")
    yi = np.rint(Y / float(h)).astype(np.int64)
    target = yi.astype(float) * p / q
    if np.max(np.abs(target - Y)) > 1e-12:
        raise ValueError("Y is off the score grid")
    st = _array("st", st, (M, K), True)
    margin = _array("margin", margin, (M, K), True)
    w = _array("w", w, (M, K, n, n), True)
    a = _array("a", a, (M, K, 2 * n))
    b = _array("b", b, (M, K, 2 * n))
    half = float(h) / 2
    rejects = fits = 0
    min_margin = np.inf
    max_need = max_err = max_gain = 0.0
    # Materialize only a bounded number of pairs, even from memory maps.
    block = max(1, min(32768, (1 << 18) // (n * n)))
    for start in range(0, M * K, block):
        obs, cand = np.divmod(np.arange(start, min(start + block, M * K)), K)
        s, m = st[obs, cand], margin[obs, cand]
        v = w[obs, cand]
        if (v.dtype.kind == "u" and int(v.max()) > _I64) or (
            m.dtype.kind == "u" and int(m.max()) > _I64
        ):
            raise ValueError("unsigned evidence exceeds signed range")
        v, m = v.astype(np.int64, copy=False), m.astype(np.int64, copy=False)
        neg, pos = s == -1, s == 1
        _fail_if(~(neg | pos | (s == 0)), obs, cand, "invalid status")
        _fail_if(~neg & ((m != 0) | v.any((1, 2))), obs, cand, "stray certificate")
        if neg.any():
            i, j = obs[neg], cand[neg]
            rejects += len(i)
            bound = _negative(xi[j], yi[i], v[neg], m[neg], i, j, p, q, ticks)
            min_margin = min(min_margin, bound)
        if pos.any():
            i, j = obs[pos], cand[pos]
            fits += len(i)
            need, err, gain = _positive(
                X[j], target[i], a[i, j].astype(float), b[i, j].astype(float), i, j, half, delta
            )
            max_need = max(max_need, need)
            max_err = max(max_err, err)
            max_gain = max(max_gain, gain)
    return dict(
        total=M * K,
        excluded=rejects,
        compatible=fits,
        unknown=M * K - rejects - fits,
        min_normalized_margin=min_margin if rejects else None,
        max_feasible_residual=max_need if fits else None,
        min_feasible_slack=half - max_need if fits else None,
        max_abs_error=max_err if fits else None,
        max_gain=max_gain if fits else None,
    )


def verify_service(Xall, obs, aux, top):
    """Replay in-domain, pre-quantization symmetric score normalization.

    aux is [row_mean,row_std,col_mean,col_std,row_indices,col_indices].
    This checks the supplied statistics, index shapes/distinctness, and score
    arithmetic. Without cohort vectors it cannot validate the top-k ranking,
    index upper bound, or independently derive the claimed moments.
    """
    X, _ = _cosines(Xall)
    M, n, _ = X.shape
    obs = _finite("obs", _array("obs", obs, X.shape))
    if (
        not isinstance(top, (int, np.integer))
        or isinstance(top, (bool, np.bool_))
        or top < 1
        or not isinstance(aux, (list, tuple))
        or len(aux) != 6
    ):
        raise ValueError("expected positive top and six service arrays")
    top = int(top)
    mean_l, sd_l, mean_r, sd_r = [_finite("moment", _array("moment", v, (M, n))) for v in aux[:4]]
    for mu, sd, inds in [(mean_l, sd_l, aux[4]), (mean_r, sd_r, aux[5])]:
        ids = _array("indices", inds, (M, n, top), True)
        if np.any(ids < 0) or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
            raise ValueError("negative or repeated cohort index")
        if (
            np.min(sd) < 0.001
            or np.max(sd) > 1.000002
            or np.max(np.abs(mu)) > 1.000002
            or np.max(mu**2 + sd**2) > 1.000006
        ):
            raise ValueError("moments incompatible with normalized embeddings or std floor")
    left, right = 0.5 / sd_l, 0.5 / sd_r
    scale = left[:, :, None] + right[:, None, :]
    l = (mean_l * left)[:, :, None]
    r = (mean_r * right)[:, None, :]
    estimate = X * scale - l - r
    error = np.abs(estimate - obs)
    limit = (
        64 * np.finfo(float).eps * (1.0 + np.abs(obs) + np.abs(X) * scale + np.abs(l) + np.abs(r))
    )
    if not np.all(error <= limit):
        idx = tuple(map(int, np.unravel_index(np.argmax(error - limit), error.shape)))
        raise ValueError(f"service formula mismatch at {idx}")
    return dict(
        services=M,
        scores=X.size,
        top=top,
        max_error=float(error.max()),
        min_std=float(min(sd_l.min(), sd_r.min())),
        max_gain=float(max(left.max(), right.max())),
    )
