"""Small self-contained replay tests with hand-computed contrasts."""

import json
import unittest

import numpy as np

from independent import verify, verify_service


def cases():
    X = np.eye(2)[None]
    Y = np.concatenate((-2 * X, X, 0 * X))
    st = np.array([[-1], [1], [0]], np.int8)
    w = np.zeros((3, 1, 2, 2), np.int64)
    w[0, 0] = [[-1, 1], [1, -1]]
    margin = np.array([[7600000], [0], [0]], np.int64)
    a = np.full((3, 1, 4), np.nan)
    b = np.full_like(a, np.nan)
    a[1], b[1] = 0.0, 0.5
    return X, Y, 0.1, 0.0, st, w, margin, a, b


class Replay(unittest.TestCase):
    def test_counts(self):
        d = verify(*cases())
        json.dumps(d, allow_nan=False)
        self.assertEqual((d["excluded"], d["compatible"], d["unknown"]), (1, 1, 1))
        self.assertEqual(d["min_normalized_margin"], 0.95)
        self.assertEqual(d["max_feasible_residual"], 0.0)
        self.assertEqual(d["min_feasible_slack"], 0.05)
        args = cases()
        for v in args[4:7]:
            v.fill(0)
        d = verify(*args)
        self.assertEqual(d["unknown"], 3)
        self.assertIsNone(d["min_normalized_margin"])
        self.assertIsNone(d["max_feasible_residual"])
        json.dumps(d, allow_nan=False)

    def test_bad_evidence(self):
        for field, index, replacement in [
            (0, (0, 0, 0), 0.123456),
            (1, (1, 1, 0), 0.001),
            (4, (0, 0), 2),
            (4, (0, 0), 0),
            (5, (0, 0, 0, 0), -2),
            (5, (0, 0, 0, 0), -(1 << 63)),
            (6, (0, 0), 7600001),
            (6, (0, 0), 0),
            (7, (1, 0, 0), 0.05),
            (8, (1, 0, 2), 501.0),
            (8, (1, 0, 2), -1e-15),
            (7, (1, 0, 1), np.nan),
        ]:
            args = cases()
            args[field][index] = replacement
            with self.assertRaises(ValueError):
                verify(*args)
        args = list(cases())
        args[5] = args[5].astype(float)
        with self.assertRaises(ValueError):
            verify(*args)

    def test_radius_and_boundary(self):
        X, Y, _, _, s, w, m, a, b = cases()
        X.fill(0.0)
        # Use step=1 here. A constant offset .5 and gains summing to
        # 1000 cover the two edges with absolute error .5 at delta>0.
        Y[1] = np.eye(2)
        b[1], a[1] = 500.0, 0.25
        for radius, margin in [(0.0004, 80000), (0.0004000000001, 76000)]:
            m[0] = margin
            d = verify(X, Y, 1.0, radius, s, w, m, a, b)
            self.assertAlmostEqual(d["min_normalized_margin"], margin / 800000)
            self.assertAlmostEqual(d["max_feasible_residual"], 0.5 - 1000 * radius)
        m[0] = 1
        with self.assertRaises(ValueError):
            verify(X, Y, 1.0, 0.0005, s, w, m, a, b)

    def test_large_products(self):
        # Both sides individually exceed signed int64, difference fits.
        X = np.eye(2)[None]
        Y = 1000.1 * X
        W = np.array([[[[1, -1], [-1, 1]]]], np.int64) * 10**8
        m = 400000000 * (1000100000 - 1) * 100000 - 1000 * 10**6 * 400000000 * 100000
        z = np.zeros((1, 1, 4))
        d = verify(X, Y, 1e-6, 0.0, [[-1]], W, [[m]], z, z)
        self.assertAlmostEqual(d["min_normalized_margin"], 0.05 - 0.5e-6)
        with self.assertRaises(ValueError):
            verify(X, Y, 1e-6, 0.0, [[-1]], W, [[m - 1]], z, z)

    def test_block_and_nonreciprocal_grid(self):
        X, Y, _, _, s, w, m, a, b = cases()
        Y[0] = -2.1 * X[0]
        Y[1] = 0.9 * X[0]
        b[1] = 0.45
        # Step 3/10, signed grid contrast 14, mass 4.
        m[0] = (28 - 4) * 3 * 100000
        k = 10924
        rep = lambda z: np.broadcast_to(z, (3, k) + z.shape[2:])
        d = verify(
            np.broadcast_to(X, (k, 2, 2)), Y, 0.3, 0.0, rep(s), rep(w), rep(m), rep(a), rep(b)
        )
        self.assertEqual(d["total"], 3 * k)
        self.assertEqual(d["excluded"], k)

    def test_service(self):
        X = np.array([[[0.1, 0.3], [0.2, 0.5]]])
        l, r = np.array([[0.1, -0.2]]), np.array([[0.3, 0.1]])
        sl, sr = np.array([[0.3, 0.001]]), np.array([[0.1, 0.2]])
        idx = np.array([[[0, 1], [2, 3]]])
        aux = [l, sl, r, sr, idx, idx.copy()]
        Y = 0.5 * ((X - l[:, :, None]) / sl[:, :, None] + (X - r[:, None, :]) / sr[:, None, :])
        d = verify_service(X, Y, aux, 2)
        json.dumps(d, allow_nan=False)
        self.assertEqual(d["max_gain"], 500.0)
        self.assertLess(d["max_error"], 1e-10)
        with self.assertRaises(ValueError):
            verify_service(X, Y + 0.00001, aux, 2)
        with self.assertRaises(ValueError):
            verify_service(X, Y, aux, 3)
        aux[5][0, 0, 0] = 1
        with self.assertRaises(ValueError):
            verify_service(X, Y, aux, 2)


if __name__ == "__main__":
    unittest.main()
