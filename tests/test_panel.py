"""Synthetic integration checks. No recorded speech or supplied model files."""

import unittest

import numpy as np

import channel
import cover
import example
import extensions
import match
import normalize
import panel


class Panel(unittest.TestCase):
    def test_readout(self):
        r = example.example()
        answers = panel.decisions(r["status"])
        self.assertEqual([z["state"] for z in answers], ["unique", "unique", "empty"])
        out = panel.decisions([[1, 1], [0, 1], [0, -1]])
        self.assertEqual([z["state"] for z in out], ["ambiguous", "unresolved", "unresolved"])
        self.assertEqual(out[1]["compatible"], [1])
        self.assertEqual(out[1]["unresolved"], [0])

    def test_clipped_and_union(self):
        x = np.zeros((1, 2, 2))
        y = np.array([[[3.0, 2.0], [2.0, 0.0]], [[3.0, 1.0], [1.0, 0.0]]])
        rec = panel.inspect(x, y, cap=3.0)
        np.testing.assert_array_equal(rec["status"], [[1], [-1]])
        a = np.repeat([-1, 0, 1], 3)
        b = np.tile([-1, 0, 1], 3)
        np.testing.assert_array_equal(
            panel.union(np.stack([a, b])[:, None, :]), [[-1, 0, 1, 0, 0, 1, 1, 1, 1]]
        )
        with self.assertRaises(ValueError):
            panel.inspect(x, y, cap=3.0, delta=0.001)

    def test_scores_and_controls(self):
        normalize.test()
        match.selftest()
        rng = np.random.default_rng(141)
        x = np.round(rng.uniform(-0.9, 0.9, (8, 5, 5)), 5)
        y = np.stack((np.round(x[3] * 3, 1), np.ones((5, 5))))
        bank, info = panel.rankings(x, y)
        self.assertEqual(len(bank), 16)
        np.testing.assert_equal(info, [True, False])
        self.assertTrue(all(s.shape == (2, 8) and not s[1].any() for s in bank.values()))
        score = np.array([[[0.7, 0.1], [0.1, 0.8], [0.2, 0.3], [0.3, 0.4]]])
        rules = panel.calibrate(score, np.ones((1, 4), bool))
        self.assertEqual(rules, (0.7, 0.7))
        obs = [[0.7, 0.2], [0.7, 0.7 - 1e-11], [0.4, 0.2], [0.0, 0.0]]
        states = ["unique", "ambiguous", "empty", "ambiguous"]
        for mode in ("set_min", "max_min", "max_bal"):
            decisions = panel.ranking_decisions(obs, [True, True, True, False], rules, mode)
            expected = states if mode == "set_min" else states[:3] + ["unresolved"]
            self.assertEqual([v[0] for v in decisions], expected)
        w = panel.crossed_weights(3)
        self.assertEqual(w.shape, (3, 3, 4, 4, 4))
        np.testing.assert_allclose(w.sum((1, 2, 3, 4)), 1.0)

    def test_channel(self):
        rng = np.random.default_rng(41)
        left = channel.unit(rng.normal(size=(2, 4, 12)))
        right = channel.unit(rng.normal(size=(2, 5, 12)))
        pool = channel.unit(rng.normal(size=(2, 32, 12)))
        z, aux = channel.service(left, right, pool, 10)
        channel.validate_top(left, right, pool, aux, 10)
        a, b, c, d = aux[:4]
        for i, j in np.ndindex(4, 5):
            cosine = np.round((left[:, i] * right[:, j]).sum(-1), 5)
            target = ((cosine - a[:, i]) / b[:, i] + (cosine - c[:, j]) / d[:, j]) / 2.0
            np.testing.assert_allclose(z[:, i, j], target)
        who, l, r = channel.samples(0, 2, 0)
        self.assertEqual(len(set(who)), 8)
        self.assertTrue((who // 8 == 2).all() and (l < 6).all() and (r >= 6).all())
        self.assertEqual(channel.verify_eer(np.eye(4), np.eye(4, dtype=bool)), 0.0)

    def test_public_proxy(self):
        rng = np.random.default_rng(47)
        p, q = [channel.unit(rng.normal(size=(2, 8, 48, 20))) for _ in range(2)]
        c = channel.unit(rng.normal(size=(8, 32, 20)))
        picks, raw, utility = cover.make_choices(p, q, c, 91191, 6)
        self.assertEqual(len(picks), 3)
        for i, j in picks:
            self.assertEqual(len(set(i // 6)), 6)
            self.assertEqual(len(set(j // 6)), 6)
        self.assertTrue(((0 <= utility) & (utility <= 1)).all())
        terms, cosine = [], []
        for t in range(2):
            for k in range(8):
                a, b = p[t, k, 4], q[t, k, 3]
                u = np.sort(a @ c[k].T)[-10:]
                v = np.sort(b @ c[k].T)[-10:]
                y = np.round(a @ b, 5)
                s = (
                    (y - u.mean()) / max(0.001, u.std()) + (y - v.mean()) / max(0.001, v.std())
                ) / 2
                terms.append(1 / (1 + np.exp(np.clip((abs(s) - 2.7) / 0.4, -40, 40))))
                cosine.append(a @ b)
        self.assertAlmostEqual(np.mean(terms), utility[4, 3])
        self.assertAlmostEqual(np.mean(cosine), raw[4, 3])
        a, b = cover.exchange(np.arange(48 * 48).reshape(48, 48), 6, 29)
        np.testing.assert_array_equal(a, [47, 41, 35, 29, 23, 17])
        np.testing.assert_array_equal(a, b)

    def test_extensions(self):
        g = np.random.default_rng(28)
        x = np.round(g.uniform(-0.8, 0.8, (3, 6, 6)), 5)
        u = extensions.lift(x)
        self.assertEqual(u.shape, (3, 10))
        self.assertTrue((u >= 1).all())
        for k in (2, 4, 8, 16, 32):
            r = extensions.masks(32, k)
            self.assertTrue((r.sum(1) == k).all() and r.diagonal().all())
        a = channel.unit(g.normal(size=(80, 16, 72)))
        ids, center, lda = extensions.lda(a, 101)
        self.assertEqual(lda.shape, (72, 64))
        self.assertEqual(center.shape, (72,))
        self.assertTrue(all(len(set(row)) == 12 for row in ids))


if __name__ == "__main__":
    unittest.main()
