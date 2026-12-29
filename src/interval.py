"""Interval consistency for a complete crossed speaker-verification panel."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

_GRID = 1 << 42
_OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def _inputs(x, y, delta, half):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not x.size or y.shape != x.shape:
        raise ValueError("expected two equal, nonempty square matrices")
    if any(t.dtype.kind not in "iuf" or not np.isfinite(t).all() for t in (x, y)):
        raise ValueError("expected finite real matrices")
    for v in (delta, half):
        s = np.asarray(v)
        if s.ndim or s.dtype.kind not in "iuf" or not np.isfinite(s) or s < 0:
            raise ValueError("delta and half must be finite nonnegative scalars")
    x, y = x.astype(float, copy=False), y.astype(float, copy=False)
    if not np.isfinite(y).all() or np.max(np.abs(x)) > 1 + 2e-6:
        raise ValueError("expected cosine scores and finite float64 observations")
    return x, y, float(delta), float(half)


@lru_cache(maxsize=8)
def _geometry(n):
    # Row-major edges. Pin the final offset to zero to remove one free gauge.
    B = np.c_[np.repeat(np.eye(n), n, axis=0), np.tile(np.eye(n), (n, 1))]
    bounds = [(None, None)] * (2 * n - 1) + [(0, None)] * (2 * n + 1)
    c = np.zeros(4 * n)
    c[-1] = 1
    return B, bounds, c


def _solve(x, y, delta):
    B, bounds, c = _geometry(len(x))
    # Minimum r at which the predicted and reported intervals can overlap.
    upper = np.column_stack((B[:, :-1], (x.ravel() - delta)[:, None] * B, -np.ones(x.size)))
    lower = np.column_stack((-B[:, :-1], -(x.ravel() + delta)[:, None] * B, -np.ones(x.size)))
    return linprog(
        c,
        A_ub=np.vstack((upper, lower)),
        b_ub=np.r_[y.ravel(), -y.ravel()],
        bounds=bounds,
        method="highs",
        options=_OPTIONS,
    )


def _raw_w(solution, n):
    # HiGHS marginals of <= constraints are nonpositive: [-p, -q].
    upper, lower = solution.ineqlin.marginals.reshape(2, n, n)
    return upper - lower


def _dual_error(x, delta, w):
    d = x * w + delta * np.abs(w)
    return float(
        max(
            0.0,
            np.abs(w).sum() - 1,
            np.abs(w.sum(0)).max(),
            np.abs(w.sum(1)).max(),
            d.sum(0).max(),
            d.sum(1).max(),
        )
    )


def _cycle(w):
    """Snap to a binary grid, restoring exact row and column balance."""
    size = np.abs(w).sum()
    if not np.isfinite(size) or size == 0:
        return np.zeros_like(w)
    i = np.argmax(np.abs(w).sum(1))
    j = np.argmax(np.abs(w).sum(0))
    q = np.rint((w / size) * (_GRID - 8 * w.size)).astype(np.int64)
    q[:, j] -= q.sum(1)
    q[i, :] -= q.sum(0)
    return q / _GRID


def _integers(values):
    # Every finite float64 is an integer over a power of two.
    parts = [float(t).as_integer_ratio() for t in values]
    scale = max(d for _, d in parts)
    return [a * (scale // d) for a, d in parts]


def _verified(x, y, delta, half, w, margin):
    """Independent exact arithmetic on the actual binary64 input values."""
    n = len(x)
    if w.shape != x.shape or w.dtype.kind not in "fiu" or not np.isfinite(w).all():
        return False
    weights = _integers(w.flat)
    norm = sum(map(abs, weights))
    if not norm:
        return False
    if any(sum(weights[i * n : (i + 1) * n]) or sum(weights[i::n]) for i in range(n)):
        return False
    xx = _integers([*x.flat, delta])
    radius = xx.pop()
    d = [v * t + radius * abs(t) for v, t in zip(xx, weights)]
    if any(sum(d[i * n : (i + 1) * n]) > 0 or sum(d[i::n]) > 0 for i in range(n)):
        return False
    yy = _integers([*y.flat, half, margin])
    return sum(v * t for v, t in zip(yy, weights)) > (yy[-2] + yy[-1]) * norm


def verify_witness(x, y, w, delta=0.0, half=0.05):
    """Check exclusion by exact dyadic arithmetic. The witness may be rescaled."""
    x, y, delta, half = _inputs(x, y, delta, half)
    return _verified(x, y, delta, half, np.asarray(w), 0.0)


def certificate(x, y, delta=0.0, half=0.05):
    """Return a minimum-half-width estimate and a conservative three-way status.

    Offsets a and gains b are 2*n vectors in row-then-column order.
    gap = minimum required output half-width minus half.
    Only 'excluded' supplies a nonzero, independently verified witness w.
    """
    x, y, delta, half = _inputs(x, y, delta, half)
    n = len(x)
    tol = 2e-8 * max(1.0, float(np.max(np.abs(y))), half)
    result = dict(
        status="unknown",
        reason="solver",
        gap=float("nan"),
        min_half=float("nan"),
        w=np.zeros_like(x),
        a=np.zeros(2 * n),
        b=np.zeros(2 * n),
        tolerance=tol,
        primal_violation=float("inf"),
        dual_violation=float("inf"),
        objective_error=float("inf"),
        witness_margin=0.0,
    )
    sol = _solve(x, y, delta)
    if not sol.success or not np.isfinite(sol.x).all():
        result["reason"] = f"solver_{sol.status}"
        return result

    a = np.r_[sol.x[: 2 * n - 1], 0.0]
    b = sol.x[2 * n - 1 : -1].copy()
    r = float(sol.x[-1])
    # Reconstruct the constraints by endpoint arithmetic, independently of B.
    gain = b[:n, None] + b[None, n:]
    offset = a[:n, None] + a[None, n:]
    discrepancy = np.abs(offset + x * gain - y) - delta * gain
    pv = float(max(0.0, -r, -b.min(), discrepancy.max() - r))
    raw = _raw_w(sol, n)
    dv = _dual_error(x, delta, raw)
    err = float(abs(np.sum(raw * y) - r))
    result.update(
        gap=r - half,
        min_half=r,
        a=a,
        b=b,
        primal_violation=pv,
        dual_violation=dv,
        objective_error=err,
    )
    if (
        not np.isfinite(raw).all()
        or not np.isfinite(discrepancy).all()
        or not np.isfinite([err, pv, dv]).all()
        or max(pv, dv, err) > tol
    ):
        result["reason"] = "numerical_residual"
        return result

    if r < half - tol:
        # Keep the solution only when a nonnegative primal point passes.
        # Clamp sub-tolerance negative solver noise and recheck its effect.
        b = np.maximum(b, 0.0)
        gain = b[:n, None] + b[None, n:]
        need = np.abs(offset + x * gain - y) - delta * gain
        cancellation = (
            32
            * np.finfo(float).eps
            * (
                np.abs(a[:n, None])
                + np.abs(a[None, n:])
                + (np.abs(x) + delta) * gain
                + np.abs(y)
                + 1.0
            )
        )
        if np.all(need + cancellation < half) and need.max() - r <= tol:
            result.update(
                status="compatible",
                reason="interior",
                b=b,
                primal_violation=float(max(0.0, -r, need.max() - r)),
            )
        else:
            result["reason"] = "primal_recheck"
        return result
    if r <= half + tol:
        result["reason"] = "boundary"
        return result

    # An optimum often has exactly active dual inequalities. If rounding breaks
    # one, seek a stricter witness; these auxiliary solves never change the gap.
    result["reason"] = "unverified_witness"
    for guard in (0.0, 1e-6, 1e-8):
        if guard:
            trial = _solve(x, y, delta + guard)
            if not trial.success:
                continue
            raw = _raw_w(trial, n)
        w = _cycle(raw)
        if _verified(x, y, delta, half, w, tol):
            margin = np.sum(w * y) / np.abs(w).sum() - half
            result.update(
                status="excluded",
                reason="exact_witness",
                w=w,
                witness_margin=float(margin),
                dual_violation=_dual_error(x, delta, w),
            )
            break
    return result
