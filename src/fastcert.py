"""Batch exclusion for complete crossed score panels. See batch() for the API.

The fast test assumes each endpoint gain is in [0, 500]. It is a different
decision rule from requiring an unbounded-gain LP witness on every exclusion.
No scores or identity labels are used to select which candidates to test.
"""

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

import interval
from match import audit_fixed
from normalize import dc

CAP = 500
_X = 100_000
_W = 100_000_000
_D = 10_000_000  # radius is stored in ticks of 1/(_X * _D)
_MAXINT = np.iinfo(np.int64).max


def _scalar(value):
    s = np.asarray(value)
    if s.ndim or s.dtype.kind not in "iuf" or not np.isfinite(s):
        raise ValueError("expected a finite real scalar")
    return float(s)


def _inputs(X, Y, step, delta):
    X, Y = np.asarray(X), np.asarray(Y)
    if (
        X.ndim != 3
        or Y.ndim != 3
        or X.shape[1:] != Y.shape[1:]
        or X.shape[1] != X.shape[2]
        or X.size == 0
        or Y.size == 0
    ):
        raise ValueError("expected nonempty banks [K,n,n] and [M,n,n]")
    if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (X, Y)):
        raise ValueError("expected finite real banks")
    X, Y = X.astype(float, copy=False), Y.astype(float, copy=False)
    step, delta = _scalar(step), _scalar(delta)
    if np.max(np.abs(X)) > 1.000002 or not 0 <= delta <= 2 or step <= 0:
        raise ValueError("expected cosines, positive step, and 0 <= delta <= 2")
    h = Fraction(str(step)).limit_denominator(10**7)
    p, q = h.numerator, h.denominator
    if not 0 < p <= _MAXINT or abs(float(h) - step) > 2e-15 * step:
        raise ValueError("step needs a rational grid denominator <= 10^7")
    if np.max(np.abs(Y)) / float(h) > 4e9:
        raise ValueError("score in grid units exceeds safe integer range")
    yi = np.rint(Y / float(h)).astype(np.int64)
    y = yi.astype(float) * p / q
    if not np.allclose(Y, y, rtol=0, atol=1e-12):
        raise ValueError("observations off the declared score grid")
    xi = np.rint(X * _X).astype(np.int64)
    # Treat five-decimal inputs as declared fixed-point cosines. If an
    # off-grid binary64 is supplied, cover the conversion error per candidate.
    err = np.abs(X - xi / _X).max(axis=(1, 2))
    extra = np.where(err == 0, 0, np.ceil((err + 1e-15) * (_X * _D))).astype(np.int64)
    d = Fraction(str(delta)) * (_X * _D)
    radius = extra + (d.numerator + d.denominator - 1) // d.denominator
    return X, y, xi, yi, p, q, delta, radius


def _balance(w):
    """Exactly the integer rounding convention in match.audit_fixed."""
    v = np.zeros(w.shape, np.int64)
    v[..., :-1, :-1] = np.rint(w[..., :-1, :-1] * _W).astype(np.int64)
    v[..., -1, :-1] = -v[..., :-1, :-1].sum(axis=-2)
    v[..., :, -1] = -v[..., :, :-1].sum(axis=-1)
    return v


def _endpoints(z):
    return np.concatenate((z.sum(-1), z.sum(-2)), axis=-1)


def _margin(xi, yi, v, radius, p, q):
    """Integer margin lower bounds, zero for all nonpositive cases.

    For each vertex let c=sum(xi*v) and t=sum(abs(v)) over incident
    edges. The upper support in xi units is CAP*max(0,c + radius*t/_D).
    Round the radius term up per vertex. This can only weaken exclusion.
    """
    if (
        v.dtype != np.int64
        or np.any(v < -(10**9))
        or np.any(v > 10**9)
        or v.shape[-1] ** 2 > 10**9
        or _endpoints(v).any()
    ):
        raise ValueError("unbalanced or out-of-range integer contrast")
    av = np.abs(v)
    mass = av.sum(axis=(-2, -1))
    if np.any(mass > 10**9):
        raise ValueError("excessive integer contrast mass")
    # ||v||_1 <= 10^9, |yi| <= 4*10^9, |xi| <= 10^5, radius <= 2.001e12.
    # Split the fractional product so no fixed-width intermediate overflows.
    signed = (yi * v).sum(axis=(-2, -1))
    m = _endpoints(av)
    d, r = np.divmod(np.asarray(radius, np.int64)[..., None], _D)
    cover = m * d + (m * r + _D - 1) // _D
    support = np.maximum(_endpoints(xi * v) + cover, 0).sum(-1)
    # The final products require arbitrary precision even on small panels.
    val = (2 * signed.astype(object) - mass) * (_X * p) - (2 * q * CAP) * support.astype(object)
    if np.any(val > _MAXINT):
        raise OverflowError("positive margin exceeds the int64 output format")
    return np.asarray(np.maximum(val, 0), np.int64)


def audit(x, y, v, step, delta=0.0):
    """Return positive integer exclusion margin or 0. v must be integral."""
    X, Y = np.asarray(x)[None], np.asarray(y)[None]
    _, _, xi, yi, p, q, _, d = _inputs(X, Y, step, delta)
    v = np.asarray(v)
    if (
        v.shape != X.shape[1:]
        or v.dtype.kind not in "iu"
        or np.any(v > 10**9)
        or (v.dtype.kind == "i" and np.any(v < -(10**9)))
    ):
        raise ValueError("expected an integer certificate with shape [n,n]")
    return int(_margin(xi, yi, v.astype(np.int64)[None], d, p, q)[0])


def _fit(X):
    """Same signed design and SVD threshold as normalize.geometry/profile."""
    k, n, _ = X.shape
    B = np.c_[np.repeat(np.eye(n), n, axis=0), np.tile(np.eye(n), (n, 1))]
    Z = (X.reshape(k, 1, n * n) * B.T).reshape(k, 2 * n, n, n)
    A = dc(Z).reshape(k, 2 * n, n * n).transpose(0, 2, 1)
    u, s, vh = np.linalg.svd(A, full_matrices=False)
    keep = s > 1.0e-10 * s[:, :1]
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=keep)
    pinv = (vh.transpose(0, 2, 1) * inv[:, None]) @ u.transpose(0, 2, 1)
    return u * keep[:, None], pinv, keep.sum(-1)


def _bounded(b):
    # Shift row gains by t and column gains by -t without changing edge
    # sums. If that fails, clip as a heuristic and recheck all edges.
    n = b.shape[-1] // 2
    l, r = b[..., :n], b[..., n:]
    lo = np.maximum(-l.min(-1), r.max(-1) - CAP)
    hi = np.minimum(CAP - l.max(-1), r.min(-1))
    shift = ((lo + hi) / 2)[..., None]
    return np.clip(np.concatenate((l + shift, r - shift), axis=-1), 0.0, CAP)


def _sums(b):
    n = b.shape[-1] // 2
    return b[..., :n, None] + b[..., None, n:]


def _offset(z):
    return np.concatenate((z.mean(-1), z.mean(-2) - z.mean((-2, -1))[..., None]), -1)


def _check(x, y, a, b, delta):
    gain = _sums(b)
    residual = y - (_sums(a) + x * gain)
    guard = (
        32 * np.finfo(float).eps * (_sums(np.abs(a)) + (np.abs(x) + delta) * gain + np.abs(y) + 1.0)
    )
    need = np.max(np.abs(residual) - delta * gain + guard, axis=(-1, -2))
    return need, residual, gain


def _bounded_retry(x, y, delta, half, tol):
    """Retry only when the unbounded LP point violates the endpoint cap."""
    n = len(x)
    B = np.c_[np.repeat(np.eye(n), n, axis=0), np.tile(np.eye(n), (n, 1))]
    lo = np.c_[B[:, :-1], B * (x.ravel() - delta)[:, None], -np.ones(x.size)]
    hi = np.c_[-B[:, :-1], -B * (x.ravel() + delta)[:, None], -np.ones(x.size)]
    bounds = [(None, None)] * (2 * n - 1) + [(0, CAP)] * (2 * n) + [(0, None)]
    sol = linprog(
        np.r_[np.zeros(4 * n - 1), 1.0],
        A_ub=np.vstack((lo, hi)),
        b_ub=np.r_[y.ravel(), -y.ravel()],
        bounds=bounds,
        method="highs",
        options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9),
    )
    out = dict(status="unknown", reason="bounded_lp_uncertain", gap=np.nan)
    if not sol.success or not np.isfinite(sol.x).all():
        return out
    gap = float(sol.x[-1]) - half
    out["gap"] = gap
    if gap < -tol:
        # The caller checks the primal point edge by edge.
        out.update(
            status="compatible",
            reason="bounded_lp_interior",
            a=np.r_[sol.x[: 2 * n - 1], 0.0],
            b=sol.x[2 * n - 1 : -1],
        )
    elif gap > tol:
        upper, lower = sol.ineqlin.marginals.reshape(2, n, n)
        w = upper - lower
        size = np.abs(w).sum()
        # This is only a proposed direction. Never trust the LP sign alone.
        if np.isfinite(size) and size > 0:
            out.update(status="excluded", reason="bounded_lp_margin", w=w / size)
    else:
        out["reason"] = "bounded_lp_boundary"
    return out


def batch(X, Y, step, delta=0.0):
    """Test every [observation, candidate] pair. Return a dict of NumPy arrays.

    X[K,n,n] raw cosines (five decimals recommended), Y[M,n,n] reported
    scores on a zero-origin grid of step=p/q. Use float64. delta in [0,2]
    is the common per-edge cosine radius, distinct from score half=step/2.
    Rational steps with q<=10^7 are supported. Y grid tolerance is 1e-12.
    Interpret delta by its decimal representation and round its width
    outwards on the certificate grid. Check primal points at original delta.
    The model permits free offsets a and endpoint gains b in [0,500].

    [M,K] fields
      status int8 (-1 excluded, +1 compatible interior, 0 unresolved),
      excluded bool, route (residual, fit, refine, lp, unknown),
      margin (strict positive integer only for exclusions), lower (margin
      divided by 2*q*10^5*||w||_1, a conservative score excess, else zero),
      need (verified score half-width upper bound for a,b, else NaN),
      lp bool and gap (unbounded LP estimate minus step/2, NaN if absent),
      bounded_lp bool and bounded_gap (retry with explicit gain cap),
      reason (LP or screening diagnostic), residual (signed least-squares
      residual Frobenius norm), degenerate (rank loss or tiny DC energy).
    w[M,K,n,n] int64 exactly balanced certificate, zero except on exclusion.
    a,b[M,K,2n] row then column primal vectors only for +1, else NaN.
    rank[K] signed design rank, energy[M] squared DC norm of Y.
    radius[K] integer cosine radius in 1e-12 units including any conversion
    to the 1e-5 grid. step_num, step_den are scalars p and q.

    Recheck each exclusion with audit(X[k],Y[m],w[m,k],step,delta). On
    exact five-decimal X, delta=0 and step=1/q the integer formula coincides
    with match.audit_fixed. For general p/q or nonzero radius see _margin.
    A non-exclusion never establishes service origin or gallery membership.
    """
    X, Y, xi, yi, p, q, delta, radius = _inputs(X, Y, step, delta)
    K, n, _ = X.shape
    M = len(Y)
    half = p / (2 * q)
    tol = 2e-8 * np.maximum(np.max(np.abs(Y), (1, 2)), max(1.0, half))
    u, pinv, rank = _fit(X)
    yc = dc(Y).reshape(M, -1)
    energy = np.sum(yc * yc, -1)
    # Project onto the orthogonal complement of the signed-gain design.
    coords = np.einsum("kpd,mp->mkd", u, yc)
    R = dc((yc[:, None] - np.einsum("kpd,mkd->mkp", u, coords)).reshape(M, K, n, n))
    residual = np.linalg.norm(R, axis=(-1, -2))
    norm = np.abs(R).sum((-2, -1), keepdims=True)
    W = _balance(np.divide(R, norm, out=np.zeros_like(R), where=norm > 1e-14))
    margin = _margin(xi[None], yi[:, None], W, radius[None], p, q)
    bad = (rank < min(2 * n - 1, (n - 1) ** 2)) | (np.sum(dc(X) ** 2, (1, 2)) < 1e-16)
    degenerate = bad[None] | (energy[:, None] < 1e-16)
    status = -(margin > 0).astype(np.int8)
    W[status == 0] = 0
    shape = (M, K)
    a = np.full((*shape, 2 * n), np.nan)
    b = np.full_like(a, np.nan)
    need = np.full(shape, np.nan)
    gap = np.full(shape, np.nan)
    bounded_lp = np.zeros(shape, bool)
    bounded_gap = np.full(shape, np.nan)
    route = np.full(shape, "residual", dtype="U10")
    reason = np.full(shape, "integer_margin", dtype="U32")
    # Quick primal search. Refit to a point inside the reported intervals,
    # repeatedly checking against the original Y, never accepting by score.
    i, j = np.where(status == 0)
    z = Y[i]
    for t in range(7):
        if not i.size:
            break
        g = _bounded(np.einsum("bdp,bp->bd", pinv[j], dc(z).reshape(len(z), -1)))
        offs = _offset(z - X[j] * _sums(g))
        req, err, gain = _check(X[j], Y[i], offs, g, delta)
        ok = req < half - tol[i]
        idx = i[ok], j[ok]
        status[idx] = 1
        route[idx] = "fit" if t == 0 else "refine"
        reason[idx] = "interior"
        a[idx], b[idx], need[idx] = offs[ok], g[ok], np.maximum(req[ok], 0.0)
        if t == 6 or ok.all():
            break
        # Over-relaxed projection onto a slightly smaller observation box.
        # This is only a search heuristic and cannot certify infeasibility.
        i, j = i[~ok], j[~ok]
        err = err[~ok]
        box = 0.96 * half + delta * gain[~ok]
        z = Y[i] - err + 1.6 * (err - np.clip(err, -box, box))

    lp = status == 0
    for i, j in zip(*np.where(lp)):
        sol = interval.certificate(X[j], Y[i], delta=delta, half=half)
        gap[i, j] = sol["gap"]
        if sol["status"] == "compatible" and np.max(sol["b"]) > CAP:
            req, _, _ = _check(X[j], Y[i], sol["a"], _bounded(sol["b"]), delta)
            if not req < half - tol[i]:
                bounded_lp[i, j] = True
                sol = _bounded_retry(X[j], Y[i], delta, half, tol[i])
                bounded_gap[i, j] = sol["gap"]
        route[i, j], reason[i, j] = "unknown", sol["reason"]
        if sol["status"] == "compatible":
            g = _bounded(sol["b"])
            req, _, _ = _check(X[j], Y[i], sol["a"], g, delta)
            if req < half - tol[i]:
                a[i, j], b[i, j], need[i, j] = sol["a"], g, max(float(req), 0.0)
                status[i, j], route[i, j] = 1, "lp"
            else:
                reason[i, j] = "bounded_primal_unverified"
        elif sol["status"] == "excluded":
            # audit_fixed constructs integer cycles independently. Its
            # margin is valid directly only at p=1 and radius=0.
            base, v = audit_fixed(xi[j] / _X, yi[i] / q, sol["w"], units=q, cap=CAP)
            m = _margin(xi[j : j + 1], yi[i : i + 1], v[None], radius[j : j + 1], p, q)[0]
            if p == 1 and radius[j] == 0 and m != max(base, 0):
                raise ArithmeticError("inconsistent fixed-point audit")
            if m > 0:
                status[i, j], route[i, j] = -1, "lp"
                margin[i, j], W[i, j] = m, v
            else:
                reason[i, j] = "fixed_margin_nonpositive"

    mass = np.abs(W).sum((-1, -2))
    lower = np.divide(margin, (2.0 * q * _X) * mass, out=np.zeros(shape), where=mass > 0)
    return dict(
        status=status,
        excluded=status == -1,
        route=route,
        reason=reason,
        w=W,
        margin=margin,
        lower=lower,
        a=a,
        b=b,
        need=need,
        lp=lp,
        gap=gap,
        residual=residual,
        rank=rank,
        energy=energy,
        bounded_lp=bounded_lp,
        bounded_gap=bounded_gap,
        degenerate=degenerate,
        radius=radius,
        step_num=np.int64(p),
        step_den=np.int64(q),
    )
