"""Synthetic, local tests for the scorer and transformations in shift.py."""

import unittest

import numpy as np

from shift import cross, perturb


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class ShiftTests(unittest.TestCase):
    def test_hand_cross_not_self(self):
        e = np.array([[[1.0, 0.0]]])
        t = np.array([[[0.0, 1.0]]])
        c = np.array([[[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]]])
        y, d = cross(e, t, c, 2)
        np.testing.assert_array_equal(d["idx_e"], [[[0, 2]]])
        np.testing.assert_array_equal(d["idx_t"], [[[1, 2]]])
        # E scores on T's list are [0,.6], T scores on E's list are [0,.8].
        for key, expected in [("mu_e", 0.3), ("std_e", 0.3), ("mu_t", 0.4), ("std_t", 0.4)]:
            self.assertAlmostEqual(d[key].item(), expected)
        self.assertAlmostEqual(y.item(), -1.0)  # same-side selection gives -6.5
        _, d = cross(e, t, c, 1)
        self.assertEqual(d["std_e"].item(), 0.001)
        self.assertEqual(d["std_t"].item(), 0.001)

    def test_unrounded_cohort_and_ties(self):
        v = np.array([0.5000001, 0.5000002, 0.5000002])
        c = np.stack((v, np.sqrt(1 - v * v)), axis=-1)[None]
        e = np.array([[[1.0, 0.0]]])
        y, a = cross(e, c[:, :1], c, 2)
        np.testing.assert_array_equal(a["idx_e"], [[[1, 2]]])
        np.testing.assert_array_equal(a["ec"][0, 0], v)
        self.assertEqual(a["raw"].item(), 0.5)
        self.assertTrue(np.isfinite(y).all())

    def test_independent_rectangular(self):
        rng = np.random.default_rng(513)
        e, t, c = [unit(rng.normal(size=(2, r, 7))) for r in (3, 4, 6)]
        y, a = cross(e, t, c, 3)
        self.assertEqual(y.shape, (2, 3, 4))
        expected = np.empty_like(y)
        for m, i, j in np.ndindex(y.shape):
            x = round(float(e[m, i] @ t[m, j]), 5)
            se = [float(e[m, i] @ v) for v in c[m]]
            st = [float(t[m, j] @ v) for v in c[m]]

            def term(scores, opposite):
                ids = sorted(range(6), key=lambda k: -opposite[k])[:3]
                mu = sum(scores[k] for k in ids) / 3
                sd = (sum((scores[k] - mu) ** 2 for k in ids) / 3) ** 0.5
                return (x - mu) / max(0.001, sd)

            expected[m, i, j] = (term(se, st) + term(st, se)) / 2
        np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)
        y2, _ = cross(t, e, c, 3)
        np.testing.assert_allclose(y, y2.transpose(0, 2, 1), atol=1e-12)
        np.testing.assert_allclose(
            y, ((a["raw"] - a["mu_e"]) / a["std_e"] + (a["raw"] - a["mu_t"]) / a["std_t"]) / 2
        )

    def test_symmetric_int8(self):
        w = np.array(
            [
                [127.0, 1.5, -0.5, 2.5, -127.0],
                [254.0, 1.0, 3.0, -5.0, -254.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            np.float32,
        )
        before = w.copy()
        out = perturb({"map.0.weight": w, "map.2.weight": w.T}, "int8")
        np.testing.assert_array_equal(
            out["map.0.weight"],
            [[127.0, 2.0, 0.0, 2.0, -127.0], [254.0, 0.0, 4.0, -4.0, -254.0], [0.0] * 5],
        )
        for data, source in zip(out.values(), (w, w.T)):
            self.assertFalse(np.shares_memory(data, source))
            self.assertEqual(data.shape, source.shape)
            self.assertEqual(data.dtype, np.float32)
            self.assertTrue(data.flags.c_contiguous)
            scale = np.abs(source).max(1, keepdims=True) / 127.0
            self.assertTrue(np.all(np.abs(data - source) <= scale * 0.5001))
        np.testing.assert_array_equal(w, before)

    def test_prune_tie_and_fraction(self):
        a = np.array([[2.0, 1.0, -1.0, 1.0, 7.0], [5.0, -4.0, 4.0, 5.0, -2.0]], np.float32)
        b = np.array([[1.0, -2.0], [-1.0, 4.0], [0.25, 0.5], [4.0, 4.0]], np.float32)
        out = perturb({"map.0.weight": a, "map.2.weight": b}, "prune20")
        np.testing.assert_array_equal(np.flatnonzero(out["map.0.weight"] == 0.0), [1, 2])
        np.testing.assert_array_equal(np.flatnonzero(out["map.2.weight"] == 0.0), [4, 5])
        self.assertTrue(a.all() and b.all())
        u = np.array([[0.0, -4.0, 5.0, 6.0, -7.0]], np.float32)
        out = perturb({"map.0.weight": u, "map.2.weight": u.T}, "prune20")
        np.testing.assert_array_equal(out["map.0.weight"], u)

    def test_invalid(self):
        x = np.eye(2)[None]
        for top in [0, 3, True, 1.5]:
            with self.assertRaises(ValueError):
                cross(x, x, x, top)
        with self.assertRaises(ValueError):
            cross(x, x, x * 2, 1)
        with self.assertRaises(ValueError):
            cross(x, x, x.repeat(2, axis=0), 1)
        bad = {"map.0.weight": x[0], "map.2.weight": x[0]}
        for d, k in [({}, "int8"), (bad, "int8"), (bad, "bad")]:
            with self.assertRaises(ValueError):
                perturb(d, k)


if __name__ == "__main__":
    unittest.main()
