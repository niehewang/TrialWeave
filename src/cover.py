"""Selection using only registered versions, two local paths and proxy references."""

import numpy as np
from channel import service


def balanced_max(v, n):
    # Choose n distinct speakers, then the best available utterance for each speaker.
    t = v.reshape(8, 6)
    idx = t.argmax(1) + 6 * np.arange(8)
    return idx[np.argsort(-v[idx], kind="stable")[:n]]


def exchange(A, n, seed):
    # Alternate row/column updates for a modular objective on each side.
    assert A.shape == (48, 48) and np.isfinite(A).all()
    rng = np.random.default_rng(seed)
    best = None
    for run in range(8):
        j = balanced_max(A.mean(0) if run == 0 else rng.random(48), n)
        for t in range(12):
            i = balanced_max(A[:, j].sum(1), n)
            new = balanced_max(A[i].sum(0), n)
            if np.array_equal(j, new):
                break
            j = new
        value = A[i][:, j].sum()
        if best is None or value > best[0] + 1.0e-12:
            best = (value, i, j)
    return best[1], best[2]


def proposed(P, Q, C):
    # Registry heads only. Two possible local acoustic paths, external reference speakers only.
    assert P.shape[1:3] == (8, 48) and Q.shape == P.shape and C.shape[:2] == (8, 32)
    predicted = []
    raw = []
    for a, b in zip(P, Q):
        y, _ = service(a, b, C, 10)
        predicted.append(y)
        raw.append(a @ b.transpose(0, 2, 1))
    S = np.concatenate(predicted)
    R = np.concatenate(raw)
    return R.mean(0), (1 / (1 + np.exp(np.clip((abs(S) - 2.7) / 0.4, -40, 40)))).mean(0)


def make_choices(P, Q, C, seed, n):
    rng = np.random.default_rng(seed)
    i = rng.permutation(8)[:n] * 6 + rng.integers(0, 6, n)
    j = rng.permutation(8)[:n] * 6 + rng.integers(0, 6, n)
    raw, soft = proposed(P, Q, C)
    ii, jj = exchange(raw, n, seed)
    kk, ll = exchange(soft, n, seed)
    return [(i, j), (ii, jj), (kk, ll)], raw, soft
