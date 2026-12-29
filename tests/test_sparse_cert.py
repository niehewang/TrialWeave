"""Synthetic sparse-graph fixtures. No saved panels or experiment imports.

python -B test_sparse_cert.py
python -B test_sparse_cert.py --timing 10000

Timing uses synthetic inputs specified below and does not affect pass/fail.
Set BLAS thread environment variables in the parent process before timing.
"""

import argparse
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

import sparse_cert as sc


def reference(x, y, mask):
    """Independent redundant intercept formulation, with no forest or gauge."""
    m, n = mask.shape
    nv = m + n
    rows, rhs = [], []
    for i, j in zip(*np.nonzero(mask)):
        a = np.zeros(2 * nv + 1)
        a[i] = a[m + j] = 1
        a[nv + i] = a[nv + m + j] = x[i, j]
        for sign in (-1, 1):
            z = sign * a
            z[-1] = -1
            rows.append(z)
            rhs.append(sign * y[i, j])
    if not rows:
        return -0.05
    obj = np.zeros(2 * nv + 1)
    obj[-1] = 1
    result = linprog(
        obj,
        A_ub=rows,
        b_ub=rhs,
        bounds=[(None, None)] * nv + [(0, 500)] * nv + [(0, None)],
        method="highs-ipm",
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun - 0.05


def synthetic(rng, m, n, count):
    x = np.round(rng.uniform(-0.6, 0.95, (m, n)), 5)
    a, b = rng.uniform(-0.5, 0.4, m + n), rng.uniform(0.5, 18.0, m + n)
    y = a[:m, None] + a[None, m:] + x * (b[:m, None] + b[None, m:])
    if count % 2:
        y += rng.normal(0.0, 0.85, (m, n))
    y = np.round(y, 1)
    mask = np.ones((m, n), dtype=bool)
    if m > 5:
        mask[5:, :] = False
        mask[5, : 3 + count % 3] = True
    if n > 5:
        mask[:, 5:] = False
        mask[: 3 + count % 3, 5] = True
    x[~mask] = y[~mask] = np.nan
    return x, y, mask


class SparseTest(unittest.TestCase):
    def inspect(self, x, y, mask, expected=None):
        s = sc.certify(x, y, mask)
        self.assertTrue(sc.verify(x, y, mask, s))
        if expected is not None:
            self.assertEqual(s["status"], expected, s)
        m, n = x.shape
        self.assertEqual(s["a"].shape, (m + n,))
        self.assertEqual(s["b"].shape, (m + n,))
        self.assertEqual(s["w"].shape, (m, n))
        self.assertEqual(s["w"].dtype, np.int64)
        w = s["w"]
        self.assertTrue((w[~mask] == 0).all())
        self.assertTrue((w.sum(1) == 0).all() and (w.sum(0) == 0).all())
        self.assertEqual(sc.audit(x, y, mask, w), s["margin"])
        if s["status"] == -1:
            self.assertGreater(s["margin"], 0)
            # Literal fixed-point dual evaluated independently on the matrix.
            c = np.rint(np.where(mask, x, 0.0) * 100000).astype(np.int64) * w
            z = np.rint(np.where(mask, y, 0.0) * 10).astype(np.int64) * w
            mass = int(np.abs(w).sum())
            cost = sum(max(0, int(v)) for v in np.r_[c.sum(0), c.sum(1)])
            self.assertEqual(s["margin"], 100000 * (2 * int(z.sum()) - mass) - 10000 * cost)
            self.assertAlmostEqual(s["lower"], s["margin"] / (2000000 * mass))
        else:
            self.assertFalse(w.any())
            self.assertEqual(s["margin"], 0)
        if s["status"] == 1:
            a, b = s["a"], s["b"]
            self.assertTrue(np.all((b >= 0) & (b <= 500)))
            for i, j in zip(*np.nonzero(mask)):
                self.assertLess(abs(a[i] + a[m + j] + x[i, j] * (b[i] + b[m + j]) - y[i, j]), 0.05)
        return s

    def test_exact_transition(self):
        x = np.zeros((2, 2))
        mask = np.ones_like(x, bool)
        for y00, expected in ((0.1, 1), (0.2, 0), (0.3, -1)):
            y = np.array([[y00, 0.0], [0.0, 0.0]])
            s = self.inspect(x, y, mask, expected)
            self.assertAlmostEqual(s["gap"], y00 / 4 - 0.05)
            if expected == -1:
                self.assertAlmostEqual(s["lower"], 0.025)

    def test_caps_and_sign_restriction(self):
        mask = np.ones((2, 2), bool)
        x = np.array([[0.001, 0.0], [0.0, 0.0]])
        for y00, expected in ((1.1, 1), (1.2, 0), (1.3, -1), (-0.3, -1)):
            y = np.array([[y00, 0.0], [0.0, 0.0]])
            s = self.inspect(x, y, mask, expected)
            self.assertAlmostEqual(s["gap"], reference(x, y, mask))
        w = np.array([[1, -1], [-1, 1]])
        self.assertEqual(sc.audit(x, np.array([[1.3, 0.0], [0.0, 0.0]]), mask, w), 200000)

    def test_disconnected_forest_and_unseen_values(self):
        mask = np.array([[1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]], bool)
        x = np.where(mask, -0.25, np.nan)
        y = np.where(mask, np.arange(mask.size).reshape(mask.shape) * 0.1, np.inf)
        fit = self.inspect(x, y, mask, 1)
        self.assertEqual(fit["solves"], 0)
        np.testing.assert_array_equal(fit["b"], 0.0)
        invalid = np.full_like(x, np.nan)
        empty = self.inspect(invalid, invalid, np.zeros_like(mask), 1)
        self.assertEqual(empty["reason"], "empty")
        self.inspect(np.array([[0.5]]), np.array([[12.3]]), np.array([[True]]), 1)

    def test_reuse_after_extension(self):
        x, y = np.zeros((6, 6)), np.zeros((6, 6))
        y[5, 2] = 0.5
        mask = np.zeros_like(x, bool)
        mask[:5, :5] = True
        self.inspect(x, y, mask, 1)
        mask[5, :2] = True
        self.inspect(x, y, mask, 1)
        mask[5, 2] = True
        s = self.inspect(x, y, mask, -1)
        x[~mask], y[~mask] = -0.12, 33.7
        self.assertEqual(sc.audit(x, y, mask, s["w"]), s["margin"])
        mask[:] = True
        self.assertTrue(sc.verify(x, y, mask, s))
        self.inspect(x, y, mask, -1)

    def test_multiple_components(self):
        x, y = np.zeros((5, 7)), np.zeros((5, 7))
        mask = np.zeros_like(x, bool)
        mask[np.ix_([0, 2], [0, 5, 6])] = True
        mask[np.ix_([1, 3], [2, 4])] = True
        y[1, 2] = 0.7
        self.inspect(x, y, mask, -1)
        self.inspect(x.T, y.T, mask.T, -1)
        y[1, 2] = 0.1
        self.inspect(x, y, mask, 1)

    def test_reference_sparse_and_dense(self):
        rng = np.random.default_rng(924)
        for m, n in ((5, 5), (5, 6), (6, 5), (6, 6), (4, 7), (8, 3)):
            for k in range(6):
                x, y, mask = synthetic(rng, m, n, k)
                if k > 2:
                    mask &= rng.random(mask.shape) > 0.15
                before = (x.copy(), y.copy(), mask.copy())
                gap = reference(x, y, mask)
                expected = (-1 if gap > 0 else 1) if abs(gap) > 1e-5 else None
                r = self.inspect(x, y, mask, expected)
                self.assertAlmostEqual(r["gap"], gap, places=6)
                if not k % 2:
                    self.assertNotEqual(r["status"], -1)
                for new, orig in zip((x, y, mask), before):
                    np.testing.assert_equal(new, orig)

    def test_larger_sparse_cycle(self):
        mask = np.eye(130, dtype=bool)
        x = np.zeros(mask.shape)
        y = mask * 0.2
        mask |= np.roll(mask, 1, 1)
        self.inspect(x, y, mask, -1)

    def test_safeguards_and_tampering(self):
        x, y = np.zeros((2, 3)), np.zeros((2, 3))
        mask = np.array([[1, 1, 0], [1, 1, 0]], bool)
        good = self.inspect(x, y, mask, 1)
        for key, value in (("b", 501.0), ("a", 0.05)):
            trial = good[key].copy()
            trial[0] = value
            with self.assertRaises(ValueError):
                sc.verify(x, y, mask, {**good, key: trial})
        y[0, 0] = 1.0
        neg = self.inspect(x, y, mask, -1)
        for i, j in ((0, 0), (1, 2)):
            trial = neg["w"].copy()
            trial[i, j] += 1
            with self.assertRaises(ValueError):
                sc.audit(x, y, mask, trial)
        with self.assertRaises(ValueError):
            sc.verify(x, y, mask, {**neg, "margin": neg["margin"] - 1})
        with patch.object(sc, "_solve", return_value=SimpleNamespace(success=False, status=4)):
            self.inspect(x, y, mask, 0)
        with patch.object(sc, "_cycle", return_value=np.zeros(4, np.int64)):
            self.inspect(x, y, mask, 0)

    def test_invalid_input(self):
        z = np.zeros((4, 6))
        m = np.ones_like(z, bool)
        for args in (
            (z, z, m, 0.2),
            (z, z, z),
            (z[:, :4], z, m),
            (z + 0.123456, z, m),
            (z + 2, z, m),
            (z, z + 0.11, m),
            (z + np.inf, z, m),
            (z, z + np.nan, m),
            (z[0], z[0], m[0]),
            (z[:0], z[:0], m[:0]),
            (z + 1j, z, m),
        ):
            with self.assertRaises(ValueError):
                sc.certify(*args)


def selftest():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SparseTest)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("sparse graph tests failed")


def benchmark(total):
    rng = np.random.default_rng(1319)
    samples = [synthetic(rng, 6, 5 + k % 2, k) for k in range(60)]
    for args in samples:
        sc.certify(*args)
    start = time.perf_counter()
    solves = 0
    for k in range(total):
        r = sc.certify(*samples[k % len(samples)])
        solves += r["solves"]
    dt = time.perf_counter() - start
    print(f"{total} synthetic calls, {solves} LPs, {dt:.3f} s, {1000*dt/total:.3f} ms/call")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", type=int, default=0)
    args = parser.parse_args()
    selftest()
    if args.timing > 0:
        benchmark(args.timing)
