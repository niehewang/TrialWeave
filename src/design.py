"""Choose one complete ASV query panel offline, without seeing service outputs.

X[p,k,i,j] is the local raw cosine of registered version k for trial (i,j)
on panel p. The bank, panel order, utterances and n*n budget must be fixed
before querying the service. The caller randomizes panel order independently
of the scores. Random always chooses slot 0. No other randomness or labels
are used. All candidates have equal standing, including near-duplicates.

RawGap and DCGap maximize the closest pair's RMS difference before or after
two-way centering. RankCond uses the worst reciprocal condition number of
the centered endpoint-gain design, requiring all 2*n-1 identifiable modes.
RivalGap maximizes the smallest directed residual contrast over *ordered*
pairs. Its nominal source has constant combined gain one, with free
offsets. The rival may use any signed endpoint gains and offsets. This
is a design proxy, not a bound for unknown source gains or a forecast of
accuracy. GainSep counts the fraction of unordered pairs for which a
numerical search finds a strict contrast valid for positive gains on
both sides. A miss is inconclusive. No score here certifies a service.

Use select(X) for indices, scores(X) for all scalar criteria, and
pair_margins(X) only when the pairwise diagnostics are needed. All three
return freshly computed results and never mutate X. NumPy is sufficient.
"""

from functools import lru_cache

import numpy as np


__all__ = ["select", "scores", "pair_margins"]
_RCOND = 1e-10
_ABS = 128 * np.finfo(np.float64).eps
_GUARD = 1e-10
_TIE = 1e-12
_STEPS = 40


def _bank(X):
    a = np.asarray(X)
    if a.dtype.kind not in "fiu":
        raise TypeError("expected real numerical cosines")
    if (
        a.ndim != 4
        or a.shape[0] < 1
        or a.shape[1] < 2
        or a.shape[2] < 4
        or a.shape[2] != a.shape[3]
    ):
        raise ValueError("expected (p,k,n,n) with p>=1, k>=2, n>=4")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all() or np.max(np.abs(a)) > 1.000002:
        raise ValueError("expected finite cosines within [-1,1] up to roundoff")
    return a


@lru_cache(maxsize=8)
def _geometry(n):
    # Row-major trial order. P removes every row- and column-specific offset.
    eye = np.eye(n)
    B = np.column_stack((np.repeat(eye, n, axis=0), np.tile(eye, (n, 1))))
    H = eye - 1.0 / n
    P = np.kron(H, H)
    B.flags.writeable = P.flags.writeable = False
    return B, P


def _modes(s):
    return s > np.maximum(_ABS, _RCOND * s[..., :1])


def _rivals(A, centered):
    """Directed radius for a nominal source and each signed-gain rival.

    With e = (I - Proj(A_rival)) P x_source and unit L1 contrast w=e/|e|_1,
    w.T x_source = ||e||_2^2/||e||_1, while w annihilates the rival model.
    This lower-bounds the exact nominal source-to-subspace L-infinity gap.
    For uncertainty boxes of equal radius on both sides, half this gap is
    the corresponding sufficient radius (strict inequality, exact arithmetic).
    """
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = _modes(s)
    # All k sources are projected simultaneously for each rival.
    targets = centered.swapaxes(1, 2)[:, None, :, :]
    coeff = u.swapaxes(-1, -2) @ targets
    residual = targets - u @ (coeff * keep[..., None])
    size = np.abs(residual).sum(axis=-2)
    energy = np.sum(residual**2, axis=-2)
    d = np.divide(energy, size, out=np.zeros_like(energy), where=size > _ABS)
    d = d.swapaxes(1, 2).copy()
    idx = np.arange(d.shape[1])
    d[:, idx, idx] = 0.0
    d[d < _ABS] = 0.0
    # The final singular value is a known row-versus-column gauge mode.
    invcond = np.divide(s[..., -2], s[..., 0], out=np.zeros_like(s[..., 0]), where=keep[..., -2])
    return d, invcond.min(axis=1)


def _positive_contrasts(A, P, i, j):
    """Return an L1-normalized contrast and its weakest signed coefficient.

    A_k=P diag(x_k) B. A strict contrast has A_i.T w>0 and A_j.T w<0
    elementwise, with P w=w. Thus w has opposite signs on the two noiseless
    outputs for any nonzero nonnegative endpoint gains on each candidate.
    If the smallest coefficient is g, a source with gain vector b has
    |w.T z| >= g*sum(b). An unknown scale precludes a uniform noise guarantee.

    Search in the row span of F=[A_i,-A_j] using accelerated projections
    toward the region F.T w >= 1. Positive column scaling preserves the
    sign test. Recheck in the original coordinates after normalization.
    Finite iterations and numerical truncation can miss feasible pairs.
    This is a floating-point diagnostic, never a replacement for an observed
    interval feasibility test or an independently checked exclusion witness.
    """
    F = np.concatenate((A[:, i], -A[:, j]), axis=-1)
    norms = np.linalg.norm(F, axis=-2, keepdims=True)
    unit = np.divide(F, norms, out=np.zeros_like(F), where=norms > _ABS)
    u, s, vt = np.linalg.svd(unit, full_matrices=False)
    keep = _modes(s)
    projector = vt.swapaxes(-1, -2) @ (keep[..., None] * vt)
    q = projector.sum(axis=-1, keepdims=True)
    z = q
    for step in range(_STEPS):
        # The squared distance to the box [1,+inf) has unit Lipschitz
        # gradient. Retain any already positive vector without further steps.
        done = np.min(q, axis=-2, keepdims=True) > 1e-6
        if done.all():
            break
        nxt = np.where(done, q, projector @ np.maximum(z, 1.0))
        z = nxt + (step / (step + 3.0)) * (nxt - q)
        q = nxt
    amps = np.divide(vt @ q, s[..., None], out=np.zeros_like(s[..., None]), where=keep[..., None])
    w = P @ (u @ amps)
    norm = np.abs(w).sum(axis=-2, keepdims=True)
    w = np.divide(w, norm, out=np.zeros_like(w), where=norm > _ABS)
    least = np.min((F.swapaxes(-1, -2) @ w)[..., 0], axis=-1)
    valid = least > _GUARD
    return np.where(valid, least, 0.0), w[..., 0] * valid[..., None]


def _evaluate(X):
    X = _bank(X)
    p, k, n, _ = X.shape
    B, P = _geometry(n)
    x = X.reshape(p, k, n * n)
    centered = x @ P
    A = P @ (x[..., None] * B)
    i, j = np.triu_indices(k, 1)
    rival, cond = _rivals(A, centered)
    margins, _ = _positive_contrasts(A, P, i, j)
    sep = np.zeros((p, k, k))
    sep[:, i, j] = sep[:, j, i] = margins

    def closest_rms(v):
        return np.sqrt(np.mean((v[:, i] - v[:, j]) ** 2, axis=-1)).min(axis=1)

    criteria = {
        "Random": np.zeros(p),
        "RawGap": closest_rms(x),
        "DCGap": closest_rms(centered),
        "RankCond": cond,
        "RivalGap": np.minimum(rival[:, i, j], rival[:, j, i]).min(axis=1),
        "GainSep": np.mean(margins > 0, axis=1),
    }
    if not all(np.isfinite(v).all() for v in criteria.values()):
        raise ArithmeticError("nonfinite panel criterion")
    return criteria, rival, sep


def pair_margins(X):
    """Return dict of (p,k,k) arrays with zero diagonals.

    RivalGap[p,i,j] measures nominal source i against rival j. GainSep[p,i,j]
    is the symmetric weakest signed endpoint coefficient, zero on a miss.
    Panel-level GainSep reports the fraction positive, not the mean margin.
    """
    _, rival, sep = _evaluate(X)
    return {"RivalGap": rival, "GainSep": sep}


def scores(X):
    """Return dict[str, ndarray(p,)] with larger values preferred."""
    return _evaluate(X)[0]


def select(X):
    """Return dict[str, int] of zero-based panels. Ties within 1e-12 go first."""
    return {name: int(np.argmax(a >= a.max() - _TIE)) for name, a in scores(X).items()}
