"""Synthetic interval tests. These tests use no recordings or model weights."""

import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

import interval as iv

C = np.array([[1.0, -1.0], [-1.0, 1.0]])
X = np.array([[7, -1, 4, 5], [3, 8, -2, 1], [-1, 2, 6, 1], [0, 2, -1, 8.0]]) / 10
Y = np.array([[4, 0, 3, 0], [1, 3, 0, 2], [2, 0, 2, 0], [2, 1, -1, 3.0]])


def direct_dual(x, y, delta):
    """Independent dual LP using explicit signed edge weights and absolute bounds."""
    edges = list(np.ndindex(x.shape))
    m = len(edges)
    eq, ub = [], []
    for side in (0, 1):
        for k in range(len(x)):
            ids = [int(ij[side] == k) for ij in edges]
            eq.append(ids + [0] * m)
            ub.append([x[ij] * i for i, ij in zip(ids, edges)] + [delta * i for i in ids])
    for i in range(m):
        for sign in (1, -1):
            row = [0] * (2 * m)
            row[i] = sign
            row[m + i] = -1
            ub.append(row)
    ub.append([0] * m + [1] * m)
    sol = linprog(
        [-y[ij] for ij in edges] + [0] * m,
        A_eq=eq,
        b_eq=[0] * len(eq),
        A_ub=ub,
        b_ub=[0] * (len(ub) - 1) + [1],
        bounds=[(None, None)] * m + [(0, None)] * m,
        method="highs-ds",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return -sol.fun


class IntervalTests(unittest.TestCase):
    def check_exclusion(self, x, y, d, delta, half):
        self.assertEqual(d["status"], "excluded", d["reason"])
        self.assertGreater(d["gap"], d["tolerance"])
        self.assertLessEqual(d["primal_violation"], d["tolerance"])
        self.assertLessEqual(d["dual_violation"], d["tolerance"])
        self.assertLessEqual(d["objective_error"], d["tolerance"])
        w = d["w"]
        self.assertTrue(iv.verify_witness(x, y, w, delta, half))
        # Recheck with Python fractions, independent of the integer verifier.
        Q = np.vectorize(lambda z: Fraction(float(z)), otypes=[object])
        ww, xx, yy = Q(w), Q(x), Q(y)
        mass = np.abs(ww).sum()
        self.assertTrue(1 - 1e-8 <= mass <= 1)
        for j in (0, 1):
            self.assertTrue((ww.sum(j) == 0).all())
            self.assertTrue(((xx * ww + Fraction(delta) * abs(ww)).sum(j) <= 0).all())
        self.assertGreater((ww * yy).sum(), mass * (Fraction(half) + Fraction(d["tolerance"])))
        self.assertLessEqual(d["witness_margin"], d["gap"] + d["tolerance"])

    def test_analytic_cycle_and_ties(self):
        # With X=-C/2 any admissible slope contributes a nonpositive contrast.
        # C/4 certifies r >= 1, while a=b=0 attains exactly 1.
        for delta in (0.0, 0.125, 0.5):
            d = iv.certificate(-C / 2, C, delta, 0.125)
            self.check_exclusion(-C / 2, C, d, delta, 0.125)
            self.assertAlmostEqual(d["gap"], 0.875)
            self.assertAlmostEqual(d["witness_margin"], 0.875)
        for half in (1.0, 1.0 - 1e-10, 1.0 + 1e-10):
            d = iv.certificate(-C / 2, C, half=half)
            self.assertEqual(d["status"], "unknown")
            self.assertEqual(d["reason"], "boundary")
            np.testing.assert_array_equal(d["w"], 0)
        self.assertEqual(iv.certificate(-C / 2, C, half=1.1)["status"], "compatible")
        self.assertEqual(iv.certificate(C / 2, C, half=0.0)["status"], "unknown")

    def test_input_interval_and_primal(self):
        # When delta > .5, some admissible hidden score has the correct sign.
        x = -C / 2
        d = iv.certificate(x, C, delta=0.51)
        self.assertEqual(d["status"], "compatible")
        self.assertAlmostEqual(d["min_half"], 0)
        self.assertTrue(np.all(d["b"] >= 0))
        a, b = d["a"], d["b"]
        for i, j in np.ndindex(C.shape):
            u, v = a[i] + a[2 + j], b[i] + b[2 + j]
            self.assertLess(u + (x[i, j] - 0.51) * v, C[i, j] + 0.05)
            self.assertGreater(u + (x[i, j] + 0.51) * v, C[i, j] - 0.05)

    def test_known_endpoint_transform(self):
        a = np.array([-0.4, 0.9, -0.3, 0.1])[:, None]
        b = np.array([1.2, 3.1, 0.9, 0.2])[:, None]
        y = a - a.T + X * (b + b.T)
        for x in (X, X * 0.6 + 0.3):
            d = iv.certificate(x, np.round(y, 1))
            self.assertEqual(d["status"], "compatible")
            self.assertLess(d["gap"], 0.0)
            np.testing.assert_array_equal(d["w"], 0)
        additive = a - a.T
        self.assertEqual(iv.certificate(X, additive)["status"], "compatible")

    def test_independent_minimum_and_axis_invariance(self):
        for delta in (0.0, 0.002):
            expected = direct_dual(X, Y, delta)
            self.assertGreater(expected, 0.05)
            for x, y in ((X, Y), (X.T, Y.T), (X[::-1, ::-1], Y[::-1, ::-1])):
                d = iv.certificate(x, y, delta)
                self.check_exclusion(x, y, d, delta, 0.05)
                self.assertAlmostEqual(d["min_half"], expected, places=7)

    def test_bad_witnesses(self):
        w = C / 4
        self.assertTrue(iv.verify_witness(-C / 2, C, w, 0.5, 0.99))
        self.assertFalse(iv.verify_witness(-C / 2, C, -w, 0.5, 0.99))
        self.assertFalse(iv.verify_witness(-C / 2, C, w, 0.5, 1.0))
        self.assertFalse(iv.verify_witness(-C / 2, C, w, np.nextafter(0.5, 1.0), 0.99))
        corrupted = w.copy()
        corrupted[0, 0] = np.nextafter(0.25, 1.0)
        for bad in (corrupted, w * 0.0, w * np.nan, w[:1]):
            self.assertFalse(iv.verify_witness(-C / 2, C, bad))

    def test_inconclusive_guards(self):
        with patch.object(iv, "_verified", return_value=False):
            self.assertEqual(iv.certificate(-C, C)["status"], "unknown")
        with patch.object(iv, "_solve", return_value=SimpleNamespace(success=False, status=4)):
            self.assertEqual(iv.certificate(X, Y)["status"], "unknown")
        with patch.object(iv, "_raw_w", return_value=C):
            self.assertEqual(iv.certificate(-C, C)["status"], "unknown")

    def test_reject_bad_inputs(self):
        for x, y in [
            (X, Y[:2]),
            (X[:2], Y[:2]),
            (X * 2, Y),
            (X, Y * np.nan),
            (X.astype(complex), Y),
            (X[:0, :0], Y[:0, :0]),
        ]:
            with self.assertRaises(ValueError):
                iv.certificate(x, y)
        for bad in (-1.0, np.inf, np.nan, [0.0]):
            with self.assertRaises(ValueError):
                iv.certificate(X, Y, delta=bad)
            with self.assertRaises(ValueError):
                iv.certificate(X, Y, half=bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
