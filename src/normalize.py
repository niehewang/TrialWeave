"""Reference-conditioned score matching on crossed ASV trials."""

import numpy as np


def dc(x):
    return (
        x
        - x.mean(axis=-1, keepdims=True)
        - x.mean(axis=-2, keepdims=True)
        + x.mean(axis=(-1, -2), keepdims=True)
    )


def geometry(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or min(X.shape) < 1 or not np.isfinite(X).all():
        raise ValueError("bank")
    k, n, m = X.shape
    # Column a for scaling enrollment row a, column n+b for probe b.
    W = np.concatenate(
        (
            np.broadcast_to(np.eye(n)[:, None, :], (n, m, n)),
            np.broadcast_to(np.eye(m)[None, :, :], (n, m, m)),
        ),
        axis=2,
    ).transpose(2, 0, 1)
    A = dc(X[:, None] * W[None]).reshape(k, n + m, n * m).transpose(0, 2, 1)
    return np.linalg.svd(A, full_matrices=False)[:2]


def profile(X, Y, strength=0.0):
    """Return banks of negative normalized unexplained energy, higher is better.
    The unpenalized statistic projects onto a linear superset (signed gains).
    The ridge variant regularizes departures from the global calibration slope.
    """
    if not np.isfinite(Y).all() or Y.ndim != 3 or X.shape[1:] != Y.shape[1:]:
        raise ValueError("observation")
    y = dc(Y.astype(np.float64)).reshape(len(Y), -1)
    E = (y * y).sum(1)
    if (E < 1e-16).any():
        raise ValueError("uninformative observation")
    x = dc(X.astype(np.float64)).reshape(len(X), -1)
    if ((x * x).sum(1) < 1e-16).any():
        raise ValueError("constant candidate")
    u, s = geometry(X)
    t = np.einsum("kpd,jp->kjd", u, y, optimize=True)
    if strength == 0:
        shrink = s > 1e-10 * s[:, :1]
        energy = np.sum((t * shrink[:, None, :]) ** 2, axis=2)
        return -np.maximum(0, 1 - energy.T / E[:, None])
    # Eliminate the common slope without regularizing it.
    w = x / np.linalg.norm(x, axis=1, keepdims=True)
    M = u * s[:, None, :]
    A = M - w[:, :, None] * np.sum(M * w[:, :, None], axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    t = np.einsum("kpd,jp->kjd", u, y, optimize=True)
    shrink = np.divide(s**2, s**2 + strength * np.mean(s**2, 1, keepdims=True) + 1e-25)
    energy = (y @ w.T) ** 2 + np.sum(t * t * shrink[:, None, :], axis=2).T
    return -np.maximum(0, 1 - energy / E[:, None])


def normalized_scores(enroll, probe, cohort, top):
    """All embeddings must already be row-normalized. Cohort is service-only."""
    score = enroll @ probe.T

    def moments(E):
        dot = E @ cohort.T
        if not 1 < top <= dot.shape[1]:
            raise ValueError("cohort")
        idx = np.argsort(-dot, axis=1, kind="stable")[:, :top]
        z = np.take_along_axis(dot, idx, axis=1)
        sd = z.std(1)
        if np.min(sd) < 1.0e-8:
            raise ValueError("zero variance reference")
        return z.mean(1), sd, idx

    a, b, ii = moments(enroll)
    c, d, jj = moments(probe)
    return 0.5 * ((score - a[:, None]) / b[:, None] + (score - c[None, :]) / d[None, :]), (
        a,
        b,
        c,
        d,
        ii,
        jj,
    )


def test():
    rng = np.random.default_rng(952)
    for n in [4, 5, 8]:
        X = rng.normal(size=(3, n, n))
        a, b = rng.normal(size=(2, n))
        z = X[0] * (np.exp(a)[:, None] + np.exp(b)[None]) + a[:, None] + b[None]
        S = profile(X, z[None])[0]
        assert abs(S[0]) < 1e-11 and S[1:].max() < -1e-6
        assert abs(profile(X, (5 * X[0] + a[:, None] + b[None])[None], 0.1)[0, 0]) < 1e-11
        B = np.concatenate((np.repeat(np.eye(n), n, axis=0), np.tile(np.eye(n), (n, 1))), 1)
        for xx, s in zip(X, S):
            T = np.c_[B, B * xx.ravel()[:, None]]
            r = z.ravel() - T @ np.linalg.lstsq(T, z.ravel(), rcond=1e-10)[0]
            assert abs(s + np.sum(r * r) / np.sum(dc(z) ** 2)) < 1.0e-10
        for bad in [z[None] * np.nan, np.ones_like(z[None])]:
            try:
                profile(X, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted degeneracy")
    e = np.array([[1.0, 0.0], [0.0, 1.0]])
    c = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(normalized_scores(e, e, c, 2)[0], [[1, -1], [-1, 1]])
    print("profile, dense OLS, known cohort, constant and nonfinite tests passed")


if __name__ == "__main__":
    test()
