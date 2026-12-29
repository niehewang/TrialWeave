"""Sparse endpoint-consistency certificates for an observed bipartite graph.

Only mask=True entries are inspected. Each observed x is a five-decimal
cosine, y is a tenth-step output, and the unrounded prediction on edge (i,j)
is a[i]+a[m+j]+x[i,j]*(b[i]+b[m+j]). Each endpoint gain is in [0,500].
All retained observations must share the SAME endpoint statistics. Results
are conditional on this model and the stated precision, with no raw drift.

certify(x,y,mask) returns -1 only after integer replay, +1 only after a
strict primal check and 0 for unresolved cases. Spare endpoints, missing
edges, rectangular panels and multiple connected components are permitted.
A compatible relaxation does not establish origin or registration.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

__all__ = ["certify", "audit", "verify"]

_CAP = 500
_MASS = 10**9
_OPTS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def _inputs(x, y, mask, step):
    h = np.asarray(step)
    if h.ndim or h.dtype.kind not in "iuf" or float(h) != 0.1:
        raise ValueError("only step=.1 is supported")
    x, y, mask = np.asarray(x), np.asarray(y), np.asarray(mask)
    if (
        x.ndim != 2
        or not x.size
        or mask.dtype != bool
        or x.shape != y.shape
        or x.shape != mask.shape
        or x.dtype.kind not in "iuf"
        or y.dtype.kind not in "iuf"
    ):
        raise ValueError("expected matching real matrices and a Boolean observation mask")
    # Select before conversion, rounding and finite checks. No imputation.
    xx = np.asarray(x[mask], dtype=float)
    yy = np.asarray(y[mask], dtype=float)
    if not (
        np.isfinite(xx).all()
        and np.isfinite(yy).all()
        and (np.abs(xx) <= 1).all()
        and (np.abs(yy) <= 4e8).all()
    ):
        raise ValueError("nonfinite or out-of-range observed value")
    xi = np.rint(xx * 100000).astype(np.int64)
    yi = np.rint(yy * 10).astype(np.int64)
    if not np.array_equal(xx, xi / 100000.0) or (np.abs(yy - yi / 10.0) > 1e-12).any():
        raise ValueError("expected canonical float64 five-decimal cosines and tenth scores")
    return mask, xi, yi


@lru_cache(maxsize=48)
def _layout(m, n, packed):
    """Build a spanning forest. Omit one free offset per active component."""
    mask = np.unpackbits(np.frombuffer(packed, np.uint8), count=m * n).reshape(m, n)
    i, j = np.nonzero(mask)
    endpoints = np.column_stack((i, m + j))
    vertices, ids = np.unique(endpoints, return_inverse=True)
    ends = ids.reshape(-1, 2)
    size, edges = len(vertices), len(i)
    adjacency = [[] for _ in vertices]
    for e, (u, v) in enumerate(ends.tolist()):
        adjacency[u].append((v, e))
        adjacency[v].append((u, e))
    seen = set()
    tree = []
    free = np.ones(edges, bool)
    for root in range(size):
        if root in seen:
            continue
        queue = [root]
        seen.add(root)
        for parent in queue:
            for child, e in adjacency[parent]:
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
                    tree.append((child, parent, e))
                    free[e] = False
    # Nonroot offsets first, all active gains next, minimax radius last.
    offset = np.array([child for child, _, _ in tree], dtype=int)
    positions = np.full(size, -1, dtype=int)
    positions[offset] = np.arange(len(offset))
    obs = np.repeat(np.arange(edges), 2)
    columns = positions[ends.ravel()]
    use = columns >= 0
    rows = np.arange(edges)
    # Upper and lower inequalities for a shared variable t >= 0.
    row = np.concatenate((obs[use], edges + obs[use], rows, edges + rows))
    col = np.concatenate((columns[use], columns[use], np.full(2 * edges, len(offset) + size)))
    fixed = np.r_[np.ones(use.sum()), -np.ones(use.sum() + 2 * edges)]
    coeff = np.r_[obs, edges + obs]
    variable = len(offset) + np.tile(ends.ravel(), 2)
    objective = np.zeros(size + len(offset) + 1)
    objective[-1] = 1.0
    bounds = [(None, None)] * len(offset) + [(0.0, _CAP)] * size + [(0.0, None)]
    return (vertices, ends, tree, free, offset, row, col, fixed, coeff, variable, objective, bounds)


def _solve(layout, xx, yy, radius=0.0):
    # The optional widened raw box proposes a stabler dual *only*. Positive
    # primal conclusions never use this auxiliary problem.
    row, col, fixed, coeff, variable, cost, bounds = layout[5:]
    m = len(xx)
    values = np.repeat(np.concatenate((xx - radius, -xx - radius)), 2)
    shape = (2 * m, len(cost))
    if 2 * m * len(cost) < 200000:
        A = np.zeros(shape)
        A[row, col] = fixed
        A[coeff, variable] = values
    else:
        A = coo_matrix(
            (np.r_[fixed, values], (np.r_[row, coeff], np.r_[col, variable])), shape=shape
        ).tocsr()
    return linprog(
        cost,
        A_ub=A,
        b_ub=np.concatenate((yy, -yy)),
        bounds=bounds,
        method="highs-ds",
        options=_OPTS,
    )


def _cycle(layout, direction, scale):
    """Round non-tree edges only. Reverse traversal restores exact balance."""
    vertices, ends, tree, free = layout[:4]
    z = np.zeros(len(ends), np.int64)
    z[free] = np.rint(direction[free] * scale).astype(np.int64)
    totals = np.zeros(len(vertices), np.int64)
    np.add.at(totals, ends[:, 0], z)
    np.add.at(totals, ends[:, 1], z)
    for child, parent, edge in reversed(tree):
        z[edge] = -totals[child]
        totals[parent] += z[edge]
    return z


def _fast_margin(layout, xi, yi, z):
    """First pass in fixed-point arithmetic, with Python integers at the end."""
    vertices, ends = layout[:2]
    mass = int(np.abs(z).sum())
    if not 0 < mass <= _MASS:
        return 0
    # |sum(y_int*z)| <= 4e18, sum(abs(x_int*z)) <= 1e14. L1 mass is checked.
    endpoint = np.zeros(len(vertices), np.int64)
    weight = xi * z
    np.add.at(endpoint, ends[:, 0], weight)
    np.add.at(endpoint, ends[:, 1], weight)
    signal = 2 * int(yi @ z) - mass
    penalty = int(np.maximum(endpoint, 0).sum())
    return max(0, signal * 100000 - 2 * 10 * _CAP * penalty)


def _integer_replay(mask, xi, yi, w):
    """Independent, exact per-edge replay. No solver or forest coordinates."""
    w = np.asarray(w)
    if w.shape != mask.shape or w.dtype.kind not in "iu" or w[~mask].any():
        raise ValueError("integer weights must vanish off the observed graph")
    m, n = mask.shape
    balance = [0] * (m + n)
    support = [0] * (m + n)
    signed = mass = 0
    for e, (i, j) in enumerate(zip(*np.nonzero(mask))):
        i, j = int(i), int(j)
        z = int(w[i, j])
        signed += int(yi[e]) * z
        mass += abs(z)
        balance[i] += z
        balance[m + j] += z
        v = int(xi[e]) * z
        support[i] += v
        support[m + j] += v
    if any(balance) or mass > _MASS:
        raise ValueError("contrast is unbalanced or exceeds the declared mass limit")
    cost = sum(v for v in support if v > 0)
    # fastcert p=1, q=10. The excess in score units is margin/(2e6*mass).
    return max(0, 10000 * (10 * (2 * signed - mass) - cost))


def _primal_replay(mask, xi, yi, a, b):
    """Reinterpret stored binary64 endpoint coefficients as exact dyadics."""
    a, b = np.asarray(a), np.asarray(b)
    if (
        a.shape != (sum(mask.shape),)
        or b.shape != a.shape
        or a.dtype.kind not in "iuf"
        or b.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(b < 0.0)
        or np.any(b > _CAP)
    ):
        return False
    parts = [float(v).as_integer_ratio() for v in np.concatenate((a, b))]
    common = max(q for _, q in parts)
    coeff = [v * (common // q) for v, q in parts]
    offsets, gains = coeff[: len(a)], coeff[len(a) :]
    for e, (i, j) in enumerate(zip(*np.nonzero(mask))):
        i, j = int(i), int(j) + mask.shape[0]
        pred = 100000 * (offsets[i] + offsets[j]) + int(xi[e]) * (gains[i] + gains[j])
        if abs(pred - 10000 * int(yi[e]) * common) >= 5000 * common:
            return False
    return True


def audit(x, y, mask, w, step=0.1):
    """Independently return the nonnegative integer margin of a balanced contrast."""
    return _integer_replay(*_inputs(x, y, mask, step), w)


def verify(x, y, mask, rec, step=0.1):
    """Raise ValueError on invalid evidence. Status 0 makes no claim."""
    mask, xi, yi = _inputs(x, y, mask, step)
    st, margin, w = rec["status"], rec["margin"], rec["w"]
    if (
        not isinstance(st, (int, np.integer))
        or isinstance(st, (bool, np.bool_))
        or st not in (-1, 0, 1)
        or not isinstance(margin, (int, np.integer))
    ):
        raise ValueError("bad status or margin")
    value = _integer_replay(mask, xi, yi, w)
    if int(margin) != value or (st == -1) != (value > 0):
        raise ValueError("no matching strict exclusion")
    if st != -1 and np.any(w):
        raise ValueError("stray weights")
    if st == 1 and not _primal_replay(mask, xi, yi, rec["a"], rec["b"]):
        raise ValueError("no strict primal witness")
    return True


def certify(x, y, mask, step=0.1):
    """Classify one candidate on the observed edges of an m by n panel.

    Unobserved entries can be NaN. x must use canonical five-decimal float64
    scores, y the one-decimal grid, mask Boolean. The output fields include

      status   -1 strict exclusion, 0 unresolved, +1 strict interior
      w        int64 matrix, zero off mask and identically zero unless excluded
      margin   Python integer, exact fastcert p=1, q=10 excess numerator
      lower    verified lower excess in score units, zero unless excluded
      a, b     m+n endpoint offsets and gains, rows first, NaN unless status +1
      need     checked maximum absolute residual on observed edges for +1
      gap      numerical optimal minimax radius minus .05, not evidence
      solves   number of LP calls (a forest needs no LP)
      reason   path or conservative failure diagnostic

    An empty mask is vacuously compatible with no identifying power. On a
    forest, free offsets interpolate every edge. Exactly hitting the boundary
    with no strict integer witness is unresolved.
    """
    mask, xi, yi = _inputs(x, y, mask, step)
    m, n = mask.shape
    blank = np.full(m + n, np.nan)
    rec = dict(
        status=0,
        w=np.zeros(mask.shape, dtype=np.int64),
        margin=0,
        lower=0.0,
        a=blank.copy(),
        b=blank.copy(),
        need=np.nan,
        gap=np.nan,
        solves=0,
        reason="unresolved",
    )
    if not len(xi):
        rec.update(
            status=1, a=np.zeros(m + n), b=np.zeros(m + n), gap=-0.05, need=0.0, reason="empty"
        )
        return rec

    xx, yy = xi / 100000.0, yi / 10.0
    layout = _layout(m, n, np.packbits(mask).tobytes())
    vertices, ends, tree, free, offset = layout[:5]
    tol = 2e-8 * max(1.0, float(np.max(np.abs(yy))))
    sol = None
    if free.any():
        sol = _solve(layout, xx, yy)
        rec["solves"] = 1
        if not sol.success or not np.isfinite(sol.x).all():
            rec["reason"] = "solver_" + str(sol.status)
            return rec
        gap = float(sol.x[-1]) - 0.05
    else:
        gap = -0.05
    rec["gap"] = gap

    if gap < -tol or sol is None:
        a = np.zeros(m + n)
        b = np.zeros(m + n)
        if sol is None:
            for child, parent, edge in tree:
                a[vertices[child]] = yy[edge] - a[vertices[parent]]
        else:
            a[vertices[offset]] = sol.x[: len(offset)]
            b[vertices] = np.clip(sol.x[len(offset) : -1], 0.0, _CAP)
        u, v = vertices[ends.T]
        gain = b[u] + b[v]
        err = np.abs((a[u] + a[v]) + xx * gain - yy)
        guard = (
            32
            * np.finfo(float).eps
            * (np.abs(a[u]) + np.abs(a[v]) + np.abs(xx) * gain + np.abs(yy) + 1.0)
        )
        if (err + guard).max() < 0.05 - tol and _primal_replay(mask, xi, yi, a, b):
            rec.update(
                status=1,
                a=a,
                b=b,
                need=float(err.max()),
                reason="forest" if sol is None else "lp_interior",
            )
        else:
            rec["reason"] = "primal_guard"
        return rec
    if gap <= tol:
        rec["reason"] = "boundary"
        return rec

    # Marginals propose directions, never decisions. If a near-active endpoint
    # loses its sign to rounding, try the dual of a slightly enlarged problem.
    for radius in (0.0, 1e-7, 1e-8):
        if radius:
            sol = _solve(layout, xx, yy, radius)
            rec["solves"] += 1
            if not sol.success or not np.isfinite(sol.x).all() or sol.x[-1] <= 0.05:
                continue
        upper, lower = sol.ineqlin.marginals.reshape(2, -1)
        raw = upper - lower
        norm = np.abs(raw).sum()
        if not np.isfinite(norm) or norm < 1e-12:
            continue
        direction = raw / norm
        for scale in (10**8, 999000000):
            z = _cycle(layout, direction, scale)
            margin = _fast_margin(layout, xi, yi, z)
            if not margin:
                continue
            w = rec["w"]
            w[mask] = z
            if _integer_replay(mask, xi, yi, w) != margin:
                raise ArithmeticError("sparse integer witness replay mismatch")
            rec.update(
                status=-1,
                margin=margin,
                reason="integer" if not radius else "integer_retry",
                lower=margin / (2000000 * int(np.abs(z).sum())),
            )
            return rec
    rec["reason"] = "no_verified_contrast"
    return rec
