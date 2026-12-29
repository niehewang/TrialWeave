"""Ranking and independently checkable bounded-gain exclusion."""

import numpy as np
from normalize import dc, profile
from baselines import score_bank


def rankings(X, Y):
    S = [score_bank(X, y) for y in Y]
    out = {k: np.stack([s[k] for s in S]) for k in S[0]}

    def local(axis):
        R = X - X.mean(axis, keepdims=True)
        T = Y - Y.mean(axis, keepdims=True)
        ip = (R[None] * T[:, None]).sum(axis)
        e = (R**2).sum(axis)
        explained = (np.maximum(0, ip) ** 2 / np.maximum(1e-16, e[None])).sum(-1)
        return explained / np.maximum(1e-16, (T * T).sum((1, 2))[:, None])

    out["OneSideFit"] = (local(-1) + local(-2)) / 2

    def standard(x, axis):
        return (x - x.mean(axis, keepdims=True)) / np.maximum(1e-10, x.std(axis, keepdims=True))

    def sym(x):
        return (standard(x, -1) + standard(x, -2)) / 2

    out["LocalZ"] = -np.mean((sym(X)[None] - sym(Y)[:, None]) ** 2, (2, 3))
    for k in ("Profile", "Shrink"):
        out[k] = np.zeros((len(Y), len(X)))
    valid = np.linalg.norm(dc(Y), axis=(1, 2)) > 1.0e-8
    if valid.any():
        out["Profile"][valid] = profile(X, Y[valid])
        out["Shrink"][valid] = profile(X, Y[valid], 0.02)
    if not all(np.isfinite(arr).all() for arr in out.values()):
        raise ArithmeticError("nonfinite score")
    return out


def audit_fixed(x, y, w, units=10, cap=500):
    """Exact integer exclusion check. x=raw/10^5, y=observed/units.
    Each endpoint gain is in [0,cap]. Enrollment plus probe row/col sums of w=0.
    Returns integer left-minus-right margin in units 1/(2*units*100000)
    of the unscaled integer contrast, and its balanced integer weights.
    """
    xi = np.rint(x * 100000).astype(np.int64)
    yi = np.rint(y * units).astype(np.int64)
    if not (
        np.allclose(x, xi / 100000.0, atol=1e-12, rtol=0)
        and np.allclose(y, yi / units, atol=1e-12, rtol=0)
    ):
        raise ValueError("not on the declared grid")
    if np.abs(w).sum() > 1.00001 or not np.isfinite(w).all():
        raise ValueError("abnormal contrast")
    v = np.zeros(x.shape, dtype=np.int64)
    v[:-1, :-1] = np.rint(w[:-1, :-1] * 1.0e8).astype(np.int64)
    v[-1, :-1] = -v[:-1, :-1].sum(axis=0)
    v[:, -1] = -v[:, :-1].sum(axis=1)
    assert not np.any(v.sum(0)) and not np.any(v.sum(1))
    vi = v.astype(object)
    z = vi * xi.astype(object)
    bound = sum(max(0, int(c)) for c in list(z.sum(0)) + list(z.sum(1)))
    signed = int((vi * yi.astype(object)).sum())
    margin = (2 * signed - int(np.abs(vi).sum())) * 100000 - 2 * int(units) * int(cap) * bound
    return margin, v


def credit(scores):
    n = scores.shape[1]
    a = scores[:n]
    win = (a.max(1)[:, None] - a) <= 1.0e-10
    return win.diagonal() / win.sum(1)


def selftest():
    rng = np.random.default_rng(230)
    X = rng.normal(size=(4, 4, 4))
    Y = rng.normal(size=(2, 4, 4))
    np.testing.assert_allclose(credit(np.eye(3)), 1.0)
    np.testing.assert_allclose(credit(np.ones((5, 4))), 0.25)
    # Independent augmented design, free global coefficient, penalty on endpoint departures.
    B = np.c_[np.repeat(np.eye(4), 4, axis=0), np.tile(np.eye(4), (4, 1))]
    P = np.eye(16) - B @ np.linalg.pinv(B)
    scores = rankings(X, Y)
    for i, x in enumerate(X):
        u = P @ x.ravel()
        A = P @ (x.ravel()[:, None] * B)
        Ap = A - np.outer(u, u @ A) / (u @ u)
        lam = 0.02 * (Ap * Ap).sum() / 8
        D = np.block([[u[:, None], A], [np.zeros((8, 1)), np.eye(8) * np.sqrt(lam)]])
        for j, y in enumerate(Y):
            b = np.r_[P @ y.ravel(), np.zeros(8)]
            resid = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
            np.testing.assert_allclose(
                -(resid @ resid) / (b @ b), scores["Shrink"][j, i], atol=1e-10
            )
    x = np.eye(2)
    w = np.array([[-1.0, 1.0], [1.0, -1.0]]) / 4
    assert audit_fixed(x, -x, w)[0] > 0 and audit_fixed(x, x, w)[0] < 0
    assert audit_fixed(x, -x, -w)[0] < 0 and audit_fixed(x, x, np.zeros_like(x))[0] == 0
    assert audit_fixed(x, x, -w)[0] < 0
    assert audit_fixed(x, x * 1000, -w)[0] <= 0
    print("ridge, credit, bounded contrast and nonnegative regression fixtures passed")


if __name__ == "__main__":
    selftest()
