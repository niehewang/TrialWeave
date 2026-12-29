"""Local deterministic synthetic checks for design.py.

Run python -B test_design.py. Add --timing to measure one complete
select call on pre-generated synthetic input. For single-thread timing set
OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=1 in the parent shell.
The timing report is informational and never determines test success.
"""

import sys
import time
import unittest

import numpy as np

import design


_NAMES = ("Random", "RawGap", "DCGap", "RankCond", "RivalGap", "GainSep")


def _fixture(p, k, n, seed):
    rng = np.random.default_rng(seed)
    # Make cosine panels from synthetic normalized enrollment and test arrays.
    a, b = rng.normal(size=(2, p, k, n, 13))
    b = b + 0.55 * a
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    return a @ b.swapaxes(-2, -1)


def _explicit_D(x):
    # Construct row/column intercepts and gains directly by trial.
    n = len(x)
    result = np.zeros((n * n, 4 * n))
    for i, j in np.ndindex(n, n):
        row = result[i * n + j]
        row[i] = row[n + j] = 1
        row[2 * n + i] = row[3 * n + j] = x[i, j]
    return result


def _dc(x):
    return x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()


class PanelTests(unittest.TestCase):
    def test_known_margins_and_zero_gain_columns(self):
        s = np.array([1.0, -1.0, 1.0, -1.0])
        x = np.outer(s, s) / 2
        raw = np.array(
            [[x, x], [x, -x], [x, 0.5 * x + 0.1], [x, np.zeros_like(x)], [x, x + 0.1 * s[:, None]]]
        )
        a, d = design.scores(raw), design.pair_margins(raw)
        np.testing.assert_allclose(a["RawGap"], [0, 1, np.hypot(0.25, 0.1), 0.5, 0.1])
        np.testing.assert_allclose(a["DCGap"], [0, 1, 0.25, 0.5, 0], atol=1e-14)
        np.testing.assert_array_equal(a["RankCond"], 0.0)
        # A sign reversal preserves the signed linear space. It cannot be
        # explained with positive gains on the two sides of this checkerboard.
        np.testing.assert_allclose(a["RivalGap"], 0.0, atol=1e-14)
        np.testing.assert_allclose(d["RivalGap"][3], [[0.0, 0.5], [0.0, 0.0]])
        np.testing.assert_array_equal(a["GainSep"], [0.0, 1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(d["GainSep"][1], [[0.0, 0.125], [0.125, 0.0]])
        self.assertEqual(design.select(raw)["GainSep"], 1)

    def test_direct_least_squares_and_condition_control(self):
        for n in (4, 5, 6):
            X = _fixture(2, 4, n, 29 + n)
            diag = design.pair_margins(X)
            stats = design.scores(X)
            for p, panel in enumerate(X):
                raw, centered, cond, gaps = [], [], [], []
                for j, rival in enumerate(panel):
                    D = _explicit_D(rival)
                    F = np.column_stack([_dc(c.reshape(n, n)).ravel() for c in D[:, 2 * n :].T])
                    sv = np.linalg.svd(F, compute_uv=False)
                    cond.append(sv[-2] / sv[0])
                    for i, src in enumerate(panel):
                        if i == j:
                            continue
                        a = np.linalg.lstsq(D, src.ravel(), rcond=1e-10)[0]
                        r = src.ravel() - D @ a
                        gap = r.dot(r) / np.abs(r).sum()
                        gaps.append(gap)
                        raw.append(np.linalg.norm(src - rival) / n)
                        centered.append(np.linalg.norm(_dc(src) - _dc(rival)) / n)
                        self.assertAlmostEqual(diag["RivalGap"][p, i, j], gap, places=11)
                for key, vals in (
                    ("RawGap", raw),
                    ("DCGap", centered),
                    ("RankCond", cond),
                    ("RivalGap", gaps),
                ):
                    self.assertAlmostEqual(stats[key][p], min(vals), places=11)
                count = np.count_nonzero(diag["GainSep"][p])
                self.assertEqual(stats["GainSep"][p], count / (len(panel) * (len(panel) - 1)))

    def test_signs_checked_against_raw_matrices(self):
        # Check the contrast in the unprojected physical coordinates.
        for n in (4, 5, 6):
            X = _fixture(2, 5, n, 930 + n)
            B, P = design._geometry(n)
            F = P @ (X.reshape(2, 5, n * n, 1) * B)
            i, j = np.triu_indices(5, 1)
            g, encoded = design._positive_contrasts(F, P, i, j)
            W = encoded.reshape(2, len(i), n, n)
            np.testing.assert_allclose(W.sum(-1), 0.0, atol=2e-14)
            np.testing.assert_allclose(W.sum(-2), 0.0, atol=2e-14)
            np.testing.assert_allclose(np.abs(W).sum((-1, -2)), (g > 0).astype(float))
            vals = [np.sum(x * W, axis=axis) for x in (X[:, i], -X[:, j]) for axis in (-2, -1)]
            np.testing.assert_allclose(np.concatenate(vals, axis=-1).min(-1), g, atol=2e-14)
            self.assertTrue(np.any(g > 0))
            if n == 6:
                self.assertTrue(np.all(g > 0))
            sep = design.pair_margins(X)["GainSep"]
            np.testing.assert_allclose(sep[:, i, j], g)
            np.testing.assert_array_equal(sep, sep.swapaxes(-2, -1))
            np.testing.assert_array_equal(np.diagonal(sep, axis1=1, axis2=2), 0.0)

    def test_shared_cone_point_rejects_strict_separation(self):
        # Construct non-proportional candidates sharing a positive-gain output.
        n = 5
        i, j = np.indices((n, n))
        x = np.sin(2 * i + 3 * j + 1.0) / 4
        y = (x * (1.5 + 0.1 * i + 0.2 * j) + 0.01 * i - 0.03 * j) / (1.8 - 0.1 * i + 0.07 * j)
        panel = np.array([[x, y], [x, 0.5 * x - 0.04]])
        np.testing.assert_array_equal(design.scores(panel)["GainSep"], 0.0)
        np.testing.assert_allclose(design.scores(panel)["RivalGap"][1], 0.0, atol=2e-14)

    def test_api_ties_immutability_and_permutations(self):
        X = _fixture(3, 5, 5, 173)
        saved = X.copy()
        X.flags.writeable = False
        ans = design.select(X)
        stats = design.scores(X)
        self.assertEqual(tuple(ans), _NAMES)
        self.assertEqual(tuple(stats), _NAMES)
        self.assertEqual(ans["Random"], 0)
        for key, val in stats.items():
            self.assertEqual(val.shape, (3,))
            self.assertTrue(np.isfinite(val).all())
            self.assertIs(type(ans[key]), int)
            self.assertEqual(ans[key], int(np.argmax(val >= val.max() - 1e-12)))
        for alt in (X[:, ::-1], X[:, :, ::-1, :], X.swapaxes(-2, -1)):
            new = design.scores(alt)
            for key in stats:
                np.testing.assert_allclose(new[key], stats[key], atol=1e-12)
            self.assertEqual(design.select(alt), ans)
        np.testing.assert_array_equal(X, saved)
        for bank in (
            np.repeat(X[:1], 2, axis=0),
            np.ones_like(X),
            np.zeros_like(X),
            X[:1].astype(np.float32),
        ):
            self.assertEqual(design.select(bank), dict.fromkeys(_NAMES, 0))
        close = np.zeros((2, 2, 4, 4))
        close[1, 1] += 1e-13
        self.assertEqual(design.select(close)["RawGap"], 0)

    def test_no_other_panels_or_registry_order_used(self):
        X = _fixture(3, 4, 4, 71)
        perm = np.array([3, 1, 0, 2])
        full = design.pair_margins(X)
        for p in range(len(X)):
            one = design.pair_margins(X[p : p + 1, perm])
            for name, data in one.items():
                np.testing.assert_allclose(
                    data[0], full[name][p][perm][:, perm], atol=1e-12, rtol=1e-9
                )
        # Uniform positive rescaling of an entire bank scales nominal gaps
        # and leaves the strict gain separation decision unchanged.
        stats = design.scores(X)
        scaled = design.scores(0.5 * X)
        for name, vals in stats.items():
            factor = 0.5 if name in ("RawGap", "DCGap", "RivalGap") else 1.0
            np.testing.assert_allclose(scaled[name], factor * vals, atol=1e-12)

    def test_bad_input(self):
        for shape in ((4, 4), (1, 2, 3, 3), (1, 2, 4, 5), (0, 2, 5, 5), (1, 1, 6, 6)):
            with self.assertRaises(ValueError):
                design.select(np.zeros(shape))
        for v in (np.nan, np.inf, -np.inf, 1.01, -2):
            with self.assertRaises(ValueError):
                design.select(np.full((2, 2, 4, 4), v))
        for v in (True, "string", 1j):
            with self.assertRaises(TypeError):
                design.select(np.full((2, 2, 4, 4), v))


def selftest():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PanelTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("panel selection checks failed")


def timing():
    for n in (4, 5, 6):
        X = _fixture(6, 8, n, 333 + n)
        design.select(X)
        elapsed = []
        for _ in range(7):
            start = time.perf_counter()
            design.select(X)
            elapsed.append(time.perf_counter() - start)
        print(f"p=6 k=8 n={n} synthetic select median {1000*np.median(elapsed):.2f} ms")


if __name__ == "__main__":
    selftest()
    if "--timing" in sys.argv:
        timing()
