"""Small, deterministic checks. Run from this directory with python -B test_baselines.py."""

from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

import baselines as bl


A = np.array([[8, 2, 4, -5], [1, 7, -1, 2], [-3, 4, 1, 1], [2, -2, 6, 4]]) / 10
B = np.array([[1, 4, 2, 0], [5, -3, 1, 2], [0, -4, 4, 4], [6, 1, -7, 3]]) / 10
Y = np.array([[1, 2, 4, -3], [1, -2, -2, 0], [3, 4, 1, -1], [0, 2, 1, 2.0]])
NAMES = {
    "SAC_normal",
    "SAC_FRI",
    "Linear_CKA",
    "RSA",
    "DistanceCorr",
    "Pearson",
    "Cosine",
    "Spearman",
    "DoubleCenter",
}


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denom) if denom > 1e-13 else 0.0


def corr(a, b):
    return cosine(a - np.mean(a), b - np.mean(b))


def rank(raw):
    # Count comparisons directly instead of using a sort.
    v = raw.ravel()
    return np.array([(v < z).sum() + (1 + (v == z).sum()) / 2 for z in v])


def four_edges(a):
    pairs = list(combinations(range(len(a)), 2))
    return np.array([a[i, j] + a[k, l] - a[i, l] - a[k, j] for i, k in pairs for j, l in pairs])


def profile_scores(a, b):
    # Independent loop definitions, CKA via cross-products of centered features.
    n = len(a)
    h = np.eye(n) - np.ones((n, n)) / n

    def pairwise(x, fn):
        return np.array([[fn(u, v) for u in x] for v in x])

    def rdm(x):
        q = [1.0 - corr(u, v) for u, v in combinations(x, 2)]
        return rank(np.round(q, 12))

    def dist(x):
        return h @ pairwise(x, lambda u, v: np.linalg.norm(u - v)) @ h

    p, q = h @ a, h @ b
    cka = np.linalg.norm(p.T @ q) ** 2 / (np.linalg.norm(p.T @ p) * np.linalg.norm(q.T @ q))
    return np.array(
        [
            -np.abs(pairwise(a, cosine) - pairwise(b, cosine)).mean(),
            cka,
            corr(rdm(a), rdm(b)),
            np.sqrt(max(0, cosine(dist(a), dist(b)))),
        ]
    )


class TestScoreBank(unittest.TestCase):
    def test_hand_fixture_and_all_formulas(self):
        result = bl.score_bank(np.stack((A, B)), Y)
        self.assertEqual(set(result), NAMES)
        for scores in result.values():
            self.assertEqual(scores.shape, (2,))
            self.assertEqual(scores.dtype, np.float64)
        for k, x in enumerate((A, B)):
            self.assertAlmostEqual(result["SAC_normal"][k], -np.abs(x - Y).sum() / 16)
            self.assertAlmostEqual(result["Pearson"][k], corr(x, Y))
            self.assertAlmostEqual(result["Cosine"][k], cosine(x, Y))
            self.assertAlmostEqual(result["Spearman"][k], corr(rank(x), rank(Y)))
            self.assertAlmostEqual(result["DoubleCenter"][k], cosine(four_edges(x), four_edges(Y)))
            expected = (profile_scores(x, Y) + profile_scores(x.T, Y.T)) / 2
            actual = [result[m][k] for m in ("SAC_FRI", "Linear_CKA", "RSA", "DistanceCorr")]
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)

    def test_self_negative_and_all_diagonals_used(self):
        result = bl.score_bank(np.stack((A, -A)), A)
        for m in ("SAC_normal", "SAC_FRI"):
            self.assertAlmostEqual(result[m][0], 0)
        for m in ("Pearson", "Cosine", "Spearman", "DoubleCenter"):
            np.testing.assert_allclose(result[m], [1, -1], atol=2e-13, rtol=0)
        for m in ("Linear_CKA", "RSA", "DistanceCorr"):
            np.testing.assert_allclose(result[m], [1, 1], atol=2e-13, rtol=0)
        self.assertAlmostEqual(result["SAC_FRI"][1], 0)
        self.assertAlmostEqual(bl.score_bank(A[None], A + np.eye(4))["SAC_normal"][0], -0.25)

    def test_rank_ties_and_row_boundaries(self):
        v = np.array([[4, 0, 4, 0, 4], [4, 4, 4, 4, 4], [1, 2, 3, 2, 0]])
        expected = [[4, 1.5, 4, 1.5, 4], [3] * 5, [2, 3.5, 5, 3.5, 1]]
        np.testing.assert_array_equal(bl._midranks(v), expected)
        self.assertAlmostEqual(bl.score_bank(A[None], np.exp(A))["Spearman"][0], 1)

    def test_five_by_five_offsets_and_signed_raw_values(self):
        x = (
            np.array(
                [
                    [1, 8, 6, 4, 9],
                    [4, 2, 3, 1, 7],
                    [2, 3, -1, 0, -5],
                    [2, -8, 3, -6, 4],
                    [-1, 0, 4, 4, -2],
                ],
                dtype=np.float32,
            )
            / 16
        )
        y = x * 8 + 120
        bank = np.stack([x, x.T])
        result = bl.score_bank(bank, y)
        self.assertEqual(result["Pearson"].shape, (2,))
        for name in ("Pearson", "Spearman", "Linear_CKA", "RSA", "DistanceCorr", "DoubleCenter"):
            self.assertAlmostEqual(result[name][0], 1)
        self.assertLess(result["SAC_normal"][0], -100)
        self.assertLess(result["Cosine"][0], 0.99)
        self.assertLess(result["SAC_FRI"][0], 0)
        self.assertAlmostEqual(
            result["DoubleCenter"][1],
            cosine(four_edges(x.T.astype(float)), four_edges(y.astype(float))),
        )

    def test_four_edge_identity_and_asnorm_boundary(self):
        n = len(A)
        h = np.eye(n) - np.ones_like(A) / n
        lhs = four_edges(A) @ four_edges(B)
        self.assertAlmostEqual(lhs, n**2 * np.sum((h @ A @ h) * (h @ B @ h)))
        bias = np.array([1, -1, 4, 2])[:, None] + np.array([0, 3, -2, 1])[None, :]
        observed = 3 * A + bias
        self.assertAlmostEqual(bl.score_bank(A[None], observed)["DoubleCenter"][0], 1)
        gain = np.array([1, 2, 3, 1])[:, None] + np.array([2, 1, 1, 4])[None, :]
        gain_obs = A * gain + bias
        changed = bl.score_bank(A[None], gain_obs)["DoubleCenter"][0]
        self.assertLess(changed, 0.9999)
        self.assertAlmostEqual(changed, cosine(four_edges(A), four_edges(gain_obs)))
        self.assertEqual(bl.score_bank(A[None], bias)["DoubleCenter"][0], 0)

    def test_immutability_transposition_permutation_and_chunking(self):
        x = np.stack([B, A, B, -B, A])
        y = Y.copy()
        x.flags.writeable = y.flags.writeable = False
        scores = bl.score_bank(x, y)
        rows, cols = [2, 1, 0, 3], [3, 0, 2, 1]
        permuted = bl.score_bank(x[:, rows][:, :, cols], y[rows][:, cols])
        transposed = bl.score_bank(x.transpose(0, 2, 1), y.T)
        with patch.object(bl, "_CHUNK_CELLS", 32):
            reverse = bl.score_bank(x[::-1], y)
        for m, values in scores.items():
            self.assertAlmostEqual(values[0], values[2])
            for alt in (permuted[m], transposed[m], reverse[m][::-1]):
                np.testing.assert_allclose(values, alt, rtol=0, atol=2e-13)

    def test_degenerate_banks_and_extremes(self):
        x = np.stack((A, B, np.zeros_like(A), np.ones_like(A)))
        for y in (np.ones_like(Y), np.zeros_like(Y), np.full_like(Y, np.finfo(float).max)):
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                scores = bl.score_bank(x, y)
            for v in scores.values():
                self.assertTrue(np.isfinite(v).all())
            for m in ("Linear_CKA", "DistanceCorr", "RSA", "Pearson", "Spearman", "DoubleCenter"):
                np.testing.assert_array_equal(scores[m], np.zeros(4))
        # Both a zero row and a repeated row, without collapsing the full trial.
        z = np.stack((B[0], B[0], np.zeros(4), B[3]))
        for v in bl.score_bank(x, z).values():
            self.assertTrue(np.isfinite(v).all())

    def test_check_shapes_and_input_types(self):
        for x, y in (
            (A, Y),
            (np.empty((0, 4, 4)), Y),
            (A[None], Y[None]),
            (np.ones((2, 4, 3)), Y),
            (np.ones((2, 3, 3)), Y[:3, :3]),
            (A[None], np.full_like(Y, np.inf)),
            (np.full((1, 4, 4), np.nan), Y),
        ):
            with self.assertRaises(ValueError):
                bl.score_bank(x, y)
        with self.assertRaises(TypeError):
            bl.score_bank(A[None].astype(complex), Y)


if __name__ == "__main__":
    unittest.main(verbosity=2)
