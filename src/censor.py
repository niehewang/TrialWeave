"""Endpoint consistency with a score display clipped at +/-cap, then rounded.

All trial cosines x are on the 1e-5 grid and y on the tenth grid. A display
at +cap imposes z >= cap-.05 only; a display at -cap imposes z <= -cap+.05
only. Interior displays impose |z-y| <= .05. The raw cosine radius is zero.
The prediction is z[i,j] = a[i]+a[n+j]+x[i,j]*(b[i]+b[n+j]), b in [0,500].

Any real contrast used for exclusion is only a proposal. Integer cycle
extraction preserves the one-sided sign constraints, and exact replay checks
the final inequality. Strict primal overlap is also checked by exact replay.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

__all__ = ["certify", "audit", "verify"]
_OPTIONS = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)


def _inputs(x, y, cap):
    x, y, c = np.asarray(x), np.asarray(y), np.asarray(cap)
    if (
        x.ndim != 2
        or not x.size
        or x.shape[0] != x.shape[1]
        or x.shape != y.shape
        or c.ndim
        or any(z.dtype.kind not in "iuf" for z in (x, y, c))
    ):
        raise ValueError("expected matching square real panels and scalar cap")
    x, y, c = x.astype(float, copy=False), y.astype(float, copy=False), float(c)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not 0 < c <= 4e8
        or np.abs(x).max() > 1
        or np.abs(y).max() > c + 1e-12
    ):
        raise ValueError("nonfinite or out-of-range input")
    xi = np.rint(100000 * x).astype(np.int64)
    yi = np.rint(10 * y).astype(np.int64)
    ci = round(c * 10)
    if (
        not np.array_equal(x, xi / 100000.0)
        or np.any(np.abs(y - yi / 10.0) > 1e-12)
        or ci < 1
        or abs(c - ci / 10.0) > 1e-12
        or np.any(np.abs(yi) > ci)
    ):
        raise ValueError("expected canonical five-decimal cosines and tenth-grid scores/cap")
    return xi, yi, ci


def _replay(xi, yi, ci, w):
    """Python integers throughout, including products and endpoint supports."""
    w = np.asarray(w)
    if w.shape != xi.shape or w.dtype.kind not in "iu":
        raise ValueError("expected integer contrast with panel shape")
    n = len(xi)
    balance, support = [0] * (2 * n), [0] * (2 * n)
    signed = mass = 0
    for (i, j), value in np.ndenumerate(w):
        v = int(value)
        if not v:
            continue
        label = int(yi[i, j])
        if (label == ci and v < 0) or (label == -ci and v > 0):
            raise ValueError("contrast has wrong sign at a censored observation")
        balance[i] += v
        balance[n + j] += v
        effect = v * int(xi[i, j])
        support[i] += effect
        support[n + j] += effect
        signed += v * label
        mass += abs(v)
    if any(balance) or mass > 10**9:
        raise ValueError("contrast is unbalanced or above the mass limit")
    penalty = 10000 * sum(max(0, v) for v in support)
    return max(0, (2 * signed - mass) * 100000 - penalty)


def _primal(xi, yi, ci, a, b):
    """Exact comparison of stored binary64 endpoints to decimal intervals."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(xi)
    if (
        a.shape != (2 * n,)
        or b.shape != a.shape
        or any(z.dtype.kind not in "iuf" or not np.isfinite(z).all() for z in (a, b))
        or np.any(b < 0)
        or np.any(b > 500)
    ):
        return False
    parts = [float(v).as_integer_ratio() for v in np.r_[a, b]]
    den = max(q for _, q in parts)
    values = [num * (den // q) for num, q in parts]
    offs, gains = values[: 2 * n], values[2 * n :]
    for (i, j), label in np.ndenumerate(yi):
        label = int(label)
        # Difference from the display center in units of 1/(100000*den).
        diff = (
            100000 * (offs[i] + offs[n + j])
            + int(xi[i, j]) * (gains[i] + gains[n + j])
            - 10000 * den * label
        )
        if label < ci and diff >= 5000 * den:
            return False
        if label > -ci and diff <= -5000 * den:
            return False
    return True


def audit(x, y, w, cap=3.0):
    """Return a nonnegative integer margin, raising on invalid contrast signs."""
    return _replay(*_inputs(x, y, cap), w)


def verify(x, y, rec, cap=3.0):
    """Raise on invalid evidence. Status zero makes no compatibility claim."""
    xi, yi, ci = _inputs(x, y, cap)
    st, w, margin = rec["status"], rec["w"], rec["margin"]
    if any(
        not isinstance(z, (int, np.integer)) or isinstance(z, (bool, np.bool_))
        for z in (st, margin)
    ) or st not in (-1, 0, 1):
        raise ValueError("invalid status or margin")
    exact = _replay(xi, yi, ci, w)
    if int(margin) != exact or (st == -1) != (exact > 0) or (st != -1 and np.any(w)):
        raise ValueError("nonmatching integer evidence")
    if st == 1 and not _primal(xi, yi, ci, rec["a"], rec["b"]):
        raise ValueError("invalid strict primal evidence")
    return True


@lru_cache(maxsize=8)
def _incidence(n):
    B = np.column_stack((np.repeat(np.eye(n), n, axis=0), np.tile(np.eye(n), (n, 1))))
    B.flags.writeable = False
    return B


def _solve(x, yi, ci, radius):
    # Each row is sign*(prediction-display) <= t. Omit the nonexistent
    # upper bound at +cap and the nonexistent lower bound at -cap.
    n = len(x)
    left = np.flatnonzero(yi.ravel() < ci)
    right = np.flatnonzero(yi.ravel() > -ci)
    edge = np.r_[left, right]
    sign = np.r_[np.ones(len(left)), -np.ones(len(right))]
    B = _incidence(n)[edge]
    slope = sign * x.ravel()[edge] - radius
    A = np.column_stack((sign[:, None] * B[:, :-1], slope[:, None] * B, -np.ones(len(edge))))
    rhs = sign * (yi.ravel()[edge] / 10.0)
    bounds = [(None, None)] * (2 * n - 1) + [(0.0, 500.0)] * (2 * n) + [(0.0, None)]
    obj = np.zeros(4 * n)
    obj[-1] = 1.0
    result = linprog(obj, A_ub=A, b_ub=rhs, bounds=bounds, method="highs-ds", options=_OPTIONS)
    return result, edge, sign


def _circulation(direction, scale):
    """Extract integer directed cycles from rounded edge capacities.

    Positive cells flow from rows to columns and negative cells in reverse.
    Every cycle contributes a balanced signed matrix. Rounding may leave
    unmatched paths; discard these instead of flipping a one-sided sign.
    """
    n = len(direction)
    w = np.zeros((n, n), np.int64)
    size = np.abs(direction).sum()
    if not np.isfinite(size) or size < 1e-12:
        return w
    capacity = np.rint(np.abs(direction / size) * scale).astype(np.int64)
    links = [[] for _ in range(2 * n)]
    for i, j in zip(*np.nonzero(capacity)):
        u, v = (i, n + j) if direction[i, j] > 0 else (n + j, i)
        links[u].append((v, i, j))
    # Each iteration consumes or discards at least one nonzero arc.
    for start in range(2 * n):
        while links[start]:
            path, visited, u = [], {}, start
            while u not in visited:
                visited[u] = len(path)
                while links[u] and capacity[links[u][-1][1:]] == 0:
                    links[u].pop()
                if not links[u]:
                    if path:
                        capacity[path[-1][1:]] = 0
                    break
                edge = links[u][-1]
                path.append(edge)
                u = edge[0]
            else:
                cycle = path[visited[u] :]
                qty = min(capacity[i, j] for _, i, j in cycle)
                for target, i, j in cycle:
                    w[i, j] += qty if target >= n else -qty
                    capacity[i, j] -= qty
    return w


def certify(x, y, cap=3.0):
    """Classify one square panel with a known positive tenth-grid clip level.

    status -1 means integer exclusion, +1 a verified strict interior, 0
    unresolved. w, margin, lower have the sparse_cert convention. For +1,
    a,b are row then column endpoints and need is the largest nonnegative
    one-sided or absolute residual. gap is the numerical minimum half-width
    minus .05. Neither gap nor the LP status alone certifies an exclusion.
    """
    xi, yi, ci = _inputs(x, y, cap)
    n = len(xi)
    x, y = xi / 100000.0, yi / 10.0
    result = dict(
        status=0,
        w=np.zeros_like(xi),
        margin=0,
        lower=0.0,
        a=np.full(2 * n, np.nan),
        b=np.full(2 * n, np.nan),
        need=np.nan,
        gap=np.nan,
        solves=1,
        reason="unresolved",
    )
    tol = 2e-8 * max(1.0, float(np.max(np.abs(y))))
    sol, edge, sign = _solve(x, yi, ci, 0.0)
    if not sol.success or not np.isfinite(sol.x).all():
        result["reason"] = "solver_" + str(sol.status)
        return result
    gap = float(sol.x[-1]) - 0.05
    result["gap"] = gap
    if gap < -tol:
        a = np.r_[sol.x[: 2 * n - 1], 0.0]
        b = np.clip(sol.x[2 * n - 1 : -1], 0.0, 500.0)
        g = b[:n, None] + b[None, n:]
        error = a[:n, None] + a[None, n:] + x * g - y
        need = np.where(yi == ci, -error, np.where(yi == -ci, error, np.abs(error)))
        guard = (
            32
            * np.finfo(float).eps
            * (np.abs(a[:n, None]) + np.abs(a[None, n:]) + np.abs(x) * g + np.abs(y) + 1.0)
        )
        if (need + guard).max() < 0.05 - tol and _primal(xi, yi, ci, a, b):
            result.update(
                status=1, a=a, b=b, need=max(0.0, float(need.max())), reason="lp_interior"
            )
        else:
            result["reason"] = "primal_guard"
        return result
    if gap <= tol:
        result["reason"] = "boundary"
        return result

    # A tiny auxiliary widening can move an almost-active dual constraint.
    # It supplies only a proposal, always checked on the unmodified panel.
    for radius in (0.0, 1e-7, 1e-8):
        if radius:
            sol, edge, sign = _solve(x, yi, ci, radius)
            result["solves"] += 1
            if not sol.success or not np.isfinite(sol.x).all() or sol.x[-1] <= 0.05:
                continue
        direction = np.bincount(
            edge, weights=sign * sol.ineqlin.marginals, minlength=x.size
        ).reshape(x.shape)
        direction[(yi == ci) & (direction < 0)] = 0.0
        direction[(yi == -ci) & (direction > 0)] = 0.0
        for scale in (10**8, 999000000):
            w = _circulation(direction, scale)
            margin = _replay(xi, yi, ci, w)
            if margin > 0:
                mass = int(np.abs(w).sum())
                result.update(
                    status=-1,
                    w=w,
                    margin=margin,
                    lower=margin / (2000000 * mass),
                    reason="integer_retry" if radius else "integer",
                )
                return result
    result["reason"] = "no_verified_contrast"
    return result
