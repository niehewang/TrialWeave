"""In-memory score-panel interface. NumPy and SciPy only."""

import numpy as np

import censor
import extra
import fastcert
import independent
import match

FIELDS = ("status", "w", "margin", "a", "b")


def inspect(X, Y, step=0.1, delta=0.0, cap=None):
    """Test every candidate on every response, returning replayable evidence.

    X[K,n,n] holds local candidate cosines; Y[M,n,n] holds displayed scores.
    Set cap only for a known clipped channel. The clipped implementation uses
    the same evidence fields but calls the one-sided LP on every pair.
    """
    if cap is None:
        answer = fastcert.batch(X, Y, step, delta=delta)
        independent.verify(X, Y, step, delta, *(answer[k] for k in FIELDS))
        return {k: answer[k] for k in FIELDS}
    if step != 0.1 or delta != 0.0:
        raise ValueError("clipped mode requires step=.1 and delta=0")
    X, Y = np.asarray(X), np.asarray(Y)
    if X.ndim != 3 or Y.ndim != 3 or X.shape[1:] != Y.shape[1:] or not X.size or not Y.size:
        raise ValueError("expected two nonempty banks of matching panels")
    rows = []
    for y in Y:
        pairs = []
        for x in X:
            rec = censor.certify(x, y, cap=cap)
            censor.verify(x, y, rec, cap=cap)
            pairs.append(rec)
        rows.append(pairs)
    return {k: np.asarray([[r[k] for r in row] for row in rows]) for k in FIELDS}


def union(status):
    """Reduce alternative *whole-panel* fits: any +1 wins, all -1 excludes."""
    a = np.asarray(status)
    if a.ndim != 3 or not a.size or not np.isin(a, (-1, 0, 1)).all():
        raise ValueError("expected [paths, services, candidates] status matrices")
    return a.max(0)


def decisions(status):
    """Report conditionally compatible and unresolved candidate indices."""
    a = np.asarray(status)
    if a.ndim != 2 or not a.size or not np.isin(a, (-1, 0, 1)).all():
        raise ValueError("expected [services, candidates] status matrix")
    result = []
    for row in a:
        yes = np.flatnonzero(row == 1).tolist()
        unknown = np.flatnonzero(row == 0).tolist()
        if unknown:
            state = "unresolved"
        elif not yes:
            state = "empty"
        elif len(yes) == 1:
            state = "unique"
        else:
            state = "ambiguous"
        result.append(dict(state=state, compatible=yes, unresolved=unknown))
    return result


def rankings(X, Y):
    """Higher is closer. Constant observations have no preferred candidate."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    scores = match.rankings(X, Y)
    scores.update(extra.extra_controls(X, Y))
    info = np.ptp(Y, axis=(1, 2)) > 0.0
    for result in scores.values():
        result[~info] = 0.0
    return scores, info


def calibrate(scores, informative):
    """Fit the two reference thresholds for one ranking rule.

    scores[panels,2*K,K] contains the K member services (diagonal truth)
    followed by K independent calibration outsiders. Informative is Boolean
    [panels,2*K]. Use calibration data only. Returns minimum_true and
    balanced_max. An infinite balanced_max means reject all informative rows.
    """
    s, mask = np.asarray(scores, float), np.asarray(informative)
    if (
        s.ndim != 3
        or s.shape[1] != 2 * s.shape[2]
        or s.shape[2] < 2
        or mask.shape != s.shape[:2]
        or mask.dtype != bool
        or not np.isfinite(s).all()
    ):
        raise ValueError("bad calibration layout")
    k = s.shape[2]
    if not mask[:, :k].any():
        raise ValueError("no informative calibration members")
    diag = s[:, :k].diagonal(axis1=1, axis2=2)
    minimum = diag[mask[:, :k]].min()
    top = s.max(-1)
    unique = ((top[..., None] - s) <= 1e-10).sum(-1) == 1
    good = unique[:, :k] & (top[:, :k] == diag)
    best = (-1, -np.inf)
    for threshold in np.r_[np.inf, np.unique(top[mask])]:
        hit = (good & mask[:, :k] & (top[:, :k] >= threshold)).sum()
        out = (mask[:, k:] & (top[:, k:] < threshold)).sum()
        best = max(best, (int(hit + out), float(threshold)))
    return float(minimum), best[1]


def ranking_decisions(scores, informative, rules, mode):
    """Calibrated ranking controls. Return a state and selected indices per row."""
    a, mask = np.asarray(scores, float), np.asarray(informative)
    if (
        a.ndim != 2
        or mask.shape != a.shape[:1]
        or mask.dtype != bool
        or a.shape[1] < 2
        or not np.isfinite(a).all()
        or mode not in ("set_min", "max_min", "max_bal")
    ):
        raise ValueError("invalid scores or rule")
    threshold = rules[int(mode == "max_bal")]
    result = []
    for row, valid in zip(a, mask):
        if not valid:
            result.append(
                ("ambiguous", list(range(len(row)))) if mode == "set_min" else ("unresolved", [])
            )
            continue
        top = row.max()
        tied = top - row <= 1e-10
        if top < threshold:
            result.append(("empty", []))
            continue
        selected = np.flatnonzero(row >= threshold if mode == "set_min" else tied).tolist()
        state = "unique" if len(selected) == 1 and tied.sum() == 1 else "ambiguous"
        result.append((state, selected))
    return result


def crossed_weights(draws=2000, seed=712905):
    """Weights for [encoder,bank,corpus,group], after averaging heads and rolls."""
    rng = np.random.Generator(np.random.PCG64(seed))
    picks = rng.integers(4, size=(draws, 7, 4))
    count = (picks[..., None] == np.arange(4)).sum(axis=2)
    return count[:, :3, :, None, None] * count[:, None, None, 3:, :] / 192.0
