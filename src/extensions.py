"""Follow-up trial design, alternate linear heads and nested galleries."""

import itertools

import numpy as np
import scipy.linalg as sla

TRI = np.array(list(itertools.combinations(range(5), 3)), int)


def lift(X):
    # Nominal residual conditioning. This proposal sees no new service score.
    k = len(X)
    B = np.c_[np.repeat(np.eye(5), 5, axis=0), np.tile(np.eye(5), (5, 1))]
    D = np.concatenate(
        [np.broadcast_to(B, (k, 25, 10)), X[:, :5, :5].reshape(k, 25, 1) * B], axis=2
    )
    pinv = np.linalg.pinv(D.transpose(0, 2, 1), rcond=1.0e-10)
    x = X[:, 5, :5]
    v = x[:, TRI]
    r = v[:, :, [1, 2, 0]] - v[:, :, [2, 0, 1]]
    norm = abs(r).sum(-1)
    r = r / np.maximum(norm[:, :, None], 1.0e-14)
    z = np.einsum("ktj,tjc->ktc", r, np.eye(5)[TRI])
    b = np.zeros((k, len(TRI), 20))
    b[:, :, 5:10] = -z
    b[:, :, 15:] = -z * x[:, None]
    w = np.einsum("kne,kte->ktn", pinv, b)
    err = abs(np.einsum("kne,ktn->kte", D, w) - b).max(-1)
    cost = 1 + abs(w).sum(-1)
    cost[(err > 1.0e-7) | (norm < 1.0e-12)] = 1.0e8
    return cost


def lda(X, seed):
    # Per-speaker random subsample, within-class shrinkage and a fixed 64-d subspace.
    rng = np.random.default_rng(seed)
    n, p, d = X.shape
    j = np.stack([rng.permutation(p)[:12] for _ in range(n)])
    T = X[np.arange(n)[:, None], j]
    mu = T.mean(1)
    w = (T - mu[:, None]).reshape(-1, d)
    W = w.T @ w / len(w)
    center = mu.mean(0)
    z = mu - center
    B = z.T @ z / n
    W = 0.9 * W + 0.1 * (np.trace(W) / d) * np.eye(d)
    s, V = sla.eigh(B, W, subset_by_index=[d - 64, d - 1])
    assert s[0] > 0 and np.isfinite(s).all()
    np.testing.assert_allclose(V.T @ W @ V, np.eye(64), atol=1.0e-8)
    return j, center, V


def masks(K, k):
    row = np.arange(2 * K) % K
    return (row // k)[:, None] == (np.arange(K) // k)[None, :]
