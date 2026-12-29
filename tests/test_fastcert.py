"""Deterministic synthetic fixtures. No models, files, or external data."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

import fastcert as fc
from match import audit_fixed
from normalize import profile


def exact_excess(x, y, v, step, delta):
    """Independent rational support function, no certificate rounding."""
    x = np.array([[Fraction(str(float(z))) for z in row] for row in x], object)
    y = np.array([[Fraction(str(float(z))) for z in row] for row in y], object)
    d = Fraction(str(delta))
    v = v.astype(object)
    z = x * v + d * np.abs(v)
    support = sum(max(0, i) for i in [*z.sum(0), *z.sum(1)])
    return ((y * v).sum() - 500 * support) / np.abs(v).sum() - Fraction(str(step)) / 2


def examples(seed=9465, n=5, k=4):
    rng = np.random.default_rng(seed)
    X = np.round(rng.uniform(-0.6, 0.6, (k, n, n)), 5)
    b = rng.uniform(0.8, 4.0, (2, k, n))
    a = rng.standard_normal((2, k, n))
    U = X * (b[0, :, :, None] + b[1, :, None, :]) + a[0, :, :, None] + a[1, :, None, :]
    Y = np.concatenate((np.round(U, 1), np.round(rng.normal(size=X.shape), 1)))
    return X, Y


class Checks(unittest.TestCase):
    def check_all(self, X, Y, step, delta=0.0):
        d = fc.batch(X, Y, step, delta)
        st = d["status"]
        self.assertEqual(st.shape, (len(Y), len(X)))
        np.testing.assert_array_equal(st == -1, d["excluded"])
        np.testing.assert_array_equal(d["margin"] > 0, st == -1)
        np.testing.assert_array_equal((d["w"] != 0).any((-1, -2)), st == -1)
        self.assertTrue(np.isnan(d["gap"][~d["lp"]]).all())
        self.assertTrue(np.isnan(d["bounded_gap"][~d["bounded_lp"]]).all())
        self.assertFalse(np.any(d["bounded_lp"] & ~d["lp"]))
        for i, j in zip(*np.where(st == -1)):
            x, y, v = X[j], Y[i], d["w"][i, j]
            self.assertFalse(v.sum(0).any() or v.sum(1).any())
            self.assertEqual(fc.audit(x, y, v, step, delta), d["margin"][i, j])
            self.assertEqual(fc.audit(x, y, -v, step, delta), 0)
            truth = exact_excess(x, y, v, step, delta)
            self.assertGreater(truth, 0)
            self.assertLessEqual(d["lower"][i, j], float(truth) + 1e-12)
            if delta == 0 and d["radius"][j] == 0 and d["step_num"] == 1:
                m, w = audit_fixed(x, y, v / 1e8, units=int(d["step_den"]))
                self.assertEqual(d["margin"][i, j], m)
                np.testing.assert_array_equal(w, v)
        for i, j in zip(*np.where(st == 1)):
            n = len(X[j])
            a, b = d["a"][i, j], d["b"][i, j]
            self.assertTrue(np.all((0 <= b) & (b <= 500)))
            g = b[:n, None] + b[None, n:]
            e = np.abs(Y[i] - a[:n, None] - a[None, n:] - X[j] * g) - delta * g
            self.assertLess(e.max(), step / 2)
            self.assertLess(d["need"][i, j], step / 2)
        return d

    def test_projection_and_primal(self):
        for n in (4, 5, 7):
            X, Y = examples(n=n)
            d = self.check_all(X, Y, 0.1)
            self.assertTrue(np.all(d["status"].diagonal() == 1))
            np.testing.assert_allclose(
                -d["residual"] ** 2 / d["energy"][:, None], profile(X, Y), atol=1e-11
            )
            self.assertTrue((d["route"] == "residual").any())
            self.assertFalse(d["degenerate"].any())
            flipped = fc.batch(X[::-1], Y[::-1], 0.1)
            np.testing.assert_array_equal(d["status"], flipped["status"][::-1, ::-1])

    def test_known_boundaries_and_cap(self):
        X = np.eye(2)[None]
        Y = np.concatenate([t * X for t in (-2, -1, 1, 1000, 1001, 1002)])
        d = self.check_all(X, Y, 1.0)
        np.testing.assert_array_equal(d["status"].ravel(), [-1, 0, 1, 1, 0, -1])
        self.assertTrue(d["bounded_lp"][-1, 0])
        self.assertAlmostEqual(d["bounded_gap"][-1, 0], 0.5)
        self.assertLess(d["gap"][-1, 0], 0.0)

    def test_uncertainty_and_degeneracy(self):
        X = np.zeros((1, 2, 2))
        Y = 2 * np.eye(2)[None]
        for r, expected in [(0.0, -1), (0.0004999, -1), (0.0005, 0), (0.00051, 1)]:
            d = self.check_all(X, Y, 1.0, r)
            self.assertEqual(d["status"].item(), expected)
            self.assertTrue(d["degenerate"].item())
        d = self.check_all(X, np.ones_like(X), 1.0)
        self.assertEqual(d["status"].item(), 1)
        self.assertTrue(d["degenerate"].item())
        d = self.check_all(X[:, :1, :1], Y[:, :1, :1], 1.0)
        self.assertEqual(d["status"].item(), 1)

    def test_nonreciprocal_and_off_grid(self):
        X, Y = examples(n=4, k=2)
        X += 1.78e-6
        Y = np.round(Y / 0.3) * 0.3
        d = self.check_all(X, Y, 0.3, 0.0000023498777)
        self.assertEqual((int(d["step_num"]), int(d["step_den"])), (3, 10))
        self.assertTrue((d["radius"] >= 4_129_878).all())
        self.assertTrue(d["excluded"].any())

    def test_no_exclusion_without_valid_contrast(self):
        X = np.eye(2)[None]
        Y = -2 * X
        fake = dict(status="excluded", gap=1.0, w=np.zeros((2, 2)), reason="bad")
        with patch.object(fc.interval, "certificate", return_value=fake):
            d = fc.batch(X, Y, 1.0)
            self.assertEqual(d["status"].item(), 0)
            self.assertEqual(d["reason"].item(), "fixed_margin_nonpositive")
        fake = dict(status="unknown", gap=np.nan, reason="solver")
        with patch.object(fc.interval, "certificate", return_value=fake):
            d = fc.batch(X, Y, 1.0)
            self.assertEqual(d["status"].item(), 0)
            self.assertEqual(d["route"].item(), "unknown")

    def test_invalid(self):
        x = np.eye(2)[None]
        for X, Y, step, delta in [
            (x[0], x, 0.1, 0.0),
            (x, x * 1.01, 0.1, 0.0),
            (x, x, 0.0, 0.0),
            (x, x, 0.1, -1.0),
            (x[:0], x, 0.1, 0.0),
            (x, x, 0.1, np.nan),
            (2 * x, x, 0.1, 0.0),
            (x, np.full_like(x, np.inf), 0.1, 0.0),
        ]:
            with self.assertRaises(ValueError):
                fc.batch(X, Y, step, delta)
        for v in (x[0], np.eye(2, dtype=int), np.array([[1, -1], [-1, 1]]) * 10**9):
            with self.assertRaises(ValueError):
                fc.audit(x[0], x[0], v, 0.1)


if __name__ == "__main__":
    unittest.main()
