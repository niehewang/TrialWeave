"""Synthetic tests only. Run python -B test_censor.py alongside censor.py."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

import censor


def reference(x, y, cap):
    """Independent model. A nonnegative excess above each clipping point
    shifts the observation center in the direction of that endpoint.
    Keep the redundant intercept and use an interior-point solver.
    """
    n = len(x)
    saturated = list(zip(*np.nonzero(abs(y) == cap)))
    nvars = 4 * n + len(saturated) + 1
    rows, rhs = [], []
    for i, j in np.ndindex(x.shape):
        row = np.zeros(nvars)
        row[[i, n + j]] = 1.0
        row[[2 * n + i, 3 * n + j]] = x[i, j]
        if (i, j) in saturated:
            row[4 * n + saturated.index((i, j))] = -np.sign(y[i, j])
        for side in (1, -1):
            v = side * row
            v[-1] = -1.0
            rows.append(v)
            rhs.append(side * y[i, j])
    obj = np.zeros(nvars)
    obj[-1] = 1.0
    bounds = (
        [(None, None)] * (2 * n) + [(0.0, 500.0)] * (2 * n) + [(0.0, None)] * (len(saturated) + 1)
    )
    fit = linprog(obj, A_ub=rows, b_ub=rhs, bounds=bounds, method="highs-ipm")
    if not fit.success:
        raise ArithmeticError(fit.message)
    return float(fit.fun) - 0.05


class Censor(unittest.TestCase):
    def check(self, x, y, expected, cap=3.0):
        r = censor.certify(x, y, cap=cap)
        self.assertEqual(r["status"], expected, r)
        self.assertTrue(censor.verify(x, y, r, cap=cap))
        self.assertEqual(r["w"].dtype, np.dtype(np.int64))
        w = r["w"]
        self.assertEqual(w.shape, x.shape)
        self.assertFalse(w.sum(1).any() or w.sum(0).any())
        self.assertTrue((w[y == cap] >= 0).all() and (w[y == -cap] <= 0).all())
        self.assertEqual(censor.audit(x, y, w, cap), r["margin"])
        if expected == -1:
            self.assertGreater(r["margin"], 0)
            mass = int(np.abs(w).sum())
            vx = w * np.rint(x * 100000).astype(np.int64)
            cost = sum(max(0, int(t)) for t in np.r_[vx.sum(0), vx.sum(1)])
            signal = int((w * np.rint(y * 10).astype(np.int64)).sum())
            self.assertEqual(r["margin"], 100000 * (2 * signal - mass) - 10000 * cost)
            self.assertAlmostEqual(r["lower"], r["margin"] / (2000000 * mass))
        else:
            self.assertFalse(w.any())
            self.assertEqual(r["margin"], 0)
        if expected == 1:
            a, b = r["a"], r["b"]
            self.assertTrue(((0 <= b) & (b <= 500)).all())
            n = len(x)
            z = a[:n, None] + a[None, n:] + x * (b[:n, None] + b[None, n:])
            self.assertLess(float(abs(np.clip(z, -cap, cap) - y).max()), 0.05)
        return r

    def test_both_one_sided_transitions(self):
        x = np.zeros((2, 2))
        for sign in (1.0, -1.0):
            for t, state in ((1.3, -1), (1.4, 0), (1.5, 1), (2.0, 1)):
                y = sign * np.array([[3.0, t], [t, 0.0]])
                rec = self.check(x, y, state)
                self.assertAlmostEqual(rec["gap"], max(0.0, (3.0 - 2 * t) / 4) - 0.05)
        # True z00=4 has a saturated display of 3, not a two-sided bin.
        y = np.array([[3.0, 2.0], [2.0, 0.0]])
        self.assertTrue(
            censor.verify(
                x,
                y,
                dict(
                    status=1,
                    margin=0,
                    w=np.zeros_like(x, dtype=int),
                    a=np.array([2.0, 0.0, 2.0, 0.0]),
                    b=np.zeros(4),
                ),
            )
        )
        self.assertGreater(reference(x, y, 4.0), 0.0)
        self.check(x, y, -1, cap=4.0)

    def test_gain_cap(self):
        x = np.array([[0.001, 0.0], [0.0, 0.0]])
        for t, state in ((0.8, -1), (0.9, 0), (1.0, 1)):
            y = np.array([[3.0, t], [t, 0.0]])
            rec = self.check(x, y, state)
            self.assertAlmostEqual(rec["gap"], reference(x, y, 3.0))

    def test_full_saturation_and_vacuous_cases(self):
        x = np.zeros((2, 2))
        y = np.array([[3.0, -3.0], [-3.0, 3.0]])
        self.check(x, y, -1)
        self.check(y / 10, y, 1)
        self.check(x, np.full((2, 2), 3.0), 1)
        self.check(np.zeros((1, 1)), np.full((1, 1), -3.0), 1)

    def test_against_explicit_clipping_variables(self):
        rng = np.random.default_rng(7329)
        for n in (3, 4, 5):
            for noisy in (False, True):
                for _ in range(3):
                    x = np.round(rng.uniform(-0.7, 0.7, (n, n)), 5)
                    a = rng.uniform(-1.0, 1.0, 2 * n)
                    b = rng.uniform(0.4, 7.0, 2 * n)
                    z = a[:n, None] + a[None, n:] + x * (b[:n, None] + b[None, n:])
                    if noisy:
                        z += rng.normal(size=x.shape)
                    y = np.round(np.clip(z, -3.0, 3.0), 1)
                    gap = reference(x, y, 3.0)
                    state = 1 if gap < -1e-6 else (-1 if gap > 1e-6 else 0)
                    got = self.check(x, y, state)
                    self.assertAlmostEqual(got["gap"], gap, places=6)
                    if not noisy:
                        self.assertEqual(got["status"], 1)

    def test_invalid_and_failed_evidence(self):
        x = np.zeros((2, 2))
        y = np.array([[3.0, 2.0], [2.0, 0.0]])
        # This would be a positive two-sided separator but violates upper censoring.
        wrong = np.array([[-1, 1], [1, -1]])
        self.assertGreater(censor.audit(x, y, wrong, cap=4.0), 0)
        with self.assertRaises(ValueError):
            censor.audit(x, y, wrong)
        with self.assertRaises(ValueError):
            censor.audit(x, -y, -wrong)
        with self.assertRaises(ValueError):
            censor.audit(x, y, np.eye(2, dtype=int))
        pos = self.check(x, y, 1)
        for key, value in [("a", np.zeros(4)), ("b", np.full(4, 501.0))]:
            with self.assertRaises(ValueError):
                censor.verify(x, y, {**pos, key: value})
        y = np.array([[3.0, 1.0], [1.0, 0.0]])
        rec = self.check(x, y, -1)
        with self.assertRaises(ValueError):
            censor.verify(x, y, {**rec, "margin": rec["margin"] + 1})
        with patch.object(censor, "_circulation", return_value=np.zeros((2, 2), np.int64)):
            self.check(x, y, 0)
        with patch.object(censor, "linprog", return_value=SimpleNamespace(success=False, status=4)):
            self.check(x, y, 0)

    def test_cycle_extraction(self):
        # Two superposed cycles plus a dangling rounding error.
        z = np.array([[1.0, -1.0, 0.0], [-1.0, 1.3, -0.3], [0.0, -0.3, 0.3000001]])
        v = censor._circulation(z, 10**8)
        self.assertTrue(v.any())
        self.assertFalse(v.sum(1).any() or v.sum(0).any())
        self.assertTrue((v * z >= 0).all())
        self.assertTrue((v[z == 0] == 0).all())

    def test_invalid_inputs(self):
        x = np.zeros((2, 2))
        for args in (
            (x, x, 0.0),
            (x, x, 2.99),
            (x, x + 3.1),
            (x, x + 0.123),
            (x + 0.123456, x),
            (x + 2.0, x),
            (x, x + np.nan),
            (x, x[:1]),
            (x[:1], x[:1]),
            (x + 1j, x),
            (x, x, np.inf),
        ):
            with self.assertRaises(ValueError):
                censor.certify(*args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
