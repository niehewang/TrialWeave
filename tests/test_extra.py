"""Synthetic functionality checks. No recorded trials or model files."""

from itertools import combinations, product
import unittest

import numpy as np

from extra import extra_controls


def unit(x):
    z = np.linalg.norm(x)
    return x / z if z else np.zeros_like(x)


def profiles(x):
    u = np.array([unit(row) for row in x])
    ds = [0.0 if not (a.any() or b.any()) else 1 - a.dot(b) for a, b in combinations(u, 2)]
    return unit(np.maximum(0, ds)), u - u.mean(axis=0)


def alignment_oracle(p, q):
    # Minimum squared cost via singular values only, independent of U, V.
    h = sum(np.outer(a, b) for a, b in zip(p, q))
    return (2 * np.linalg.svd(h, compute_uv=False).sum() - np.sum(q * q) - np.sum(p * p)) / len(p)


def coin(v):
    return [v] if v else [-1, 1]


def direct_nmi(x, y, k):
    # Enumerate fair tie-breaks and accumulate the actual contingency table.
    tbl = np.zeros((2, 2))
    for xx, yy in ((x, y), (x.transpose(0, 2, 1), y.T)):
        for i in range(len(y)):
            for j, h in combinations(range(len(y)), 2):
                u = np.sign(xx[:, i, j] - xx[:, i, h])
                v = np.sign(yy[i, j] - yy[i, h])
                r = np.sign(u.sum())
                cases = list(product(coin(u[k]), coin(v), coin(r)))
                for a, b, ref in cases:
                    tbl[int(a == ref), int(b == ref)] += 1.0 / len(cases)
    tbl /= tbl.sum()
    m, n = tbl.sum(axis=1), tbl.sum(axis=0)
    entropy = lambda p: -sum(z * np.log(z) for z in p if z > 0)
    norm = min(entropy(m), entropy(n))
    if not norm:
        return 0.0
    return (
        sum(
            tbl[i, j] * np.log(tbl[i, j] / (m[i] * n[j]))
            for i, j in product(range(2), repeat=2)
            if tbl[i, j]
        )
        / norm
    )


class TestControls(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(467)
        self.x = rng.uniform(-1, 1, (8, 5, 5))
        self.y = np.round(rng.normal(size=(16, 5, 5)), 1)

    def test_shapes_independence(self):
        x, y = self.x, self.y
        x.setflags(write=False)
        y.setflags(write=False)
        full = extra_controls(x, y)
        self.assertEqual(set(full), {"ModelDiff_DDV", "FBI_NMI", "POSTER_Align"})
        for m in range(len(y)):
            single = extra_controls(x, y[m : m + 1])
            for name, arr in full.items():
                self.assertEqual(arr.shape, (16, 8))
                self.assertEqual(arr.dtype, np.float64)
                np.testing.assert_allclose(arr[m], single[name][0], atol=2e-14)

    def test_exact_scalar_oracles(self):
        x = np.round(self.x[:4, :4, :4])
        y = np.round(self.y[:3, :4, :4])
        x[0, 0] = 0
        y[1, 1:3] = 0
        actual = extra_controls(x, y)
        for m, obs in enumerate(y):
            for k, row in enumerate(x):
                ddv, fit = 0.0, 0.0
                for a, b in ((row, obs), (row.T, obs.T)):
                    dx, q = profiles(a)
                    dy, p = profiles(b)
                    ddv += 0.5 * dx.dot(dy)
                    fit += 0.5 * alignment_oracle(p, q)
                self.assertAlmostEqual(actual["ModelDiff_DDV"][m, k], ddv, 12)
                self.assertAlmostEqual(actual["POSTER_Align"][m, k], fit, 12)
                self.assertAlmostEqual(actual["FBI_NMI"][m, k], direct_nmi(x, obs, k), 12)

    def test_identity_and_scale(self):
        # With continuous panels no raw ties, and nonconstant vote agreement.
        out = extra_controls(self.x, self.x * 8.0)
        for name, arr in out.items():
            perfect = 0.0 if name == "POSTER_Align" else 1.0
            np.testing.assert_allclose(arr.diagonal(), perfect, atol=2e-13)
            self.assertTrue(np.all(arr <= perfect + 2e-13))

    def test_symmetries(self):
        x, y = self.x, self.y
        ref = extra_controls(x, y)
        changed = extra_controls(x[::-1].transpose(0, 2, 1), y.transpose(0, 2, 1))
        order = [2, 0, 3, 1, 4]
        other = extra_controls(x[:, order, ::-1], y[:, order, ::-1])
        for key in ref:
            np.testing.assert_allclose(ref[key], changed[key][:, ::-1], atol=1e-13)
            np.testing.assert_allclose(ref[key], other[key], atol=1e-13)

    def test_constancy_and_extremes(self):
        x = np.zeros((3, 4, 4))
        x[1] = np.eye(4)
        x[2] = -x[1]
        y = np.array([np.ones((4, 4)), x[0], x[1] * 1e307, x[1] * 1e-300])
        with np.errstate(all="raise"):
            out = extra_controls(x, y)
        for arr in out.values():
            self.assertTrue(np.isfinite(arr).all())
            np.testing.assert_array_equal(arr[:2], 0)
            np.testing.assert_allclose(arr[2], arr[3], atol=1e-14)
        # A unanimous local bank over untied comparisons has zero entropy.
        z = np.tile(self.x[:1], (8, 1, 1))
        np.testing.assert_array_equal(extra_controls(z, self.y)["FBI_NMI"], 0)

    def test_validation(self):
        for invalid in (
            self.x[:, :, 1:],
            self.x[0],
            self.x[:0],
            self.x[:, :3, :3],
            self.x[:, :4, :4],
            self.x * np.nan,
            self.x.astype(complex),
        ):
            with self.assertRaises((TypeError, ValueError)):
                extra_controls(invalid, self.y)


if __name__ == "__main__":
    unittest.main()
