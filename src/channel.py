"""Simulation of the symmetric score channel on unit-normalized embeddings."""

import numpy as np


def unit(z):
    scale = np.linalg.norm(z, axis=-1, keepdims=True)
    if np.min(scale) < 1.0e-12:
        raise ValueError("invalid norm")
    return z / scale


def service(E, T, C, top):
    # Independent scorer. Round the raw trial once at the service. Select entire speaker centroids.
    def stats(U):
        arr = U @ C.transpose(0, 2, 1)
        inds = np.argsort(-arr, axis=2, kind="stable")[:, :, :top]
        chosen = np.take_along_axis(arr, inds, axis=2)
        return chosen.mean(2), np.maximum(chosen.std(2), 1.0e-3), inds

    a, b, I = stats(E)
    c, d, J = stats(T)
    R = np.round(E @ T.transpose(0, 2, 1), 5)
    y = 0.5 * ((R - a[:, :, None]) / b[:, :, None] + (R - c[:, None, :]) / d[:, None, :])
    return y, [a, b, c, d, I, J]


def verify_eer(scores, matches):
    # Linearly interpolate adjacent DET vertices, group ties.
    _, g = np.unique(scores, return_inverse=True)
    t = matches.ravel()
    p = np.bincount(g.ravel(), weights=t.astype(float))
    n = np.bincount(g.ravel(), weights=(~t).astype(float))
    fr = np.r_[0.0, np.cumsum(p) / p.sum()]
    fa = 1 - np.r_[0.0, np.cumsum(n) / n.sum()]
    return float(np.interp(0, fr - fa, fr))


def samples(c, group, roll):
    assert c in range(4) and group in range(5) and roll >= 0
    # Same people, paired clips, and nested prefix for all methods, models, and budgets.
    rng = np.random.default_rng(np.random.SeedSequence([38291, c, group, roll]))
    who = 8 * group + rng.permutation(8)
    i = rng.integers(0, 6, 8)
    j = rng.integers(6, 12, 8)
    return who, i, j


def validate_top(L, R, C, aux, top):
    for endpoint, m, sd, idx in [(L, aux[0], aux[1], aux[4]), (R, aux[2], aux[3], aux[5])]:
        allsim = np.einsum("bnd,bcd->bnc", endpoint, C)
        selected = np.take_along_axis(allsim, idx, axis=-1)
        target = np.partition(allsim, -top, axis=-1)[:, :, -top:]
        np.testing.assert_allclose(
            np.sort(selected, axis=-1), np.sort(target, axis=-1), atol=2.0e-12
        )
        np.testing.assert_allclose(m, target.mean(2), atol=2.0e-12)
        np.testing.assert_allclose(sd, np.maximum(1.0e-3, target.std(2)), atol=2.0e-12)
