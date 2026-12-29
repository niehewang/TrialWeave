"""Small synthetic checks of selection, inference, counting and paired aggregation."""
import unittest
import numpy as np

import build_features as build
import channel
import evaluate
import panel


class Pipeline(unittest.TestCase):
    def test_source_specification(self):
        files = build.manifest()
        self.assertEqual(len(files), 56)
        self.assertEqual(len(set(files.values())), 56)
        self.assertTrue(set(build.ENCODERS).issubset(files))
        self.assertTrue(all(len(d) == 64 for d in files.values()))
        with self.assertRaises(ValueError):
            build.outside(build.ROOT / "demo")
        with self.assertRaises(ValueError):
            build.check_sources(build.ROOT / "docs")

    def test_order(self):
        groups = {"one": [(b"c", "later"), (b"a", "first")], "two": [(b"b", "skip")]}
        self.assertEqual(build.choose(groups, 1, 2), (["one"], ["first", "later"]))
        with self.assertRaises(ValueError):
            build.choose(groups, 2, 2)

    def test_service_and_rankings(self):
        rng = np.random.default_rng(403)
        vectors = channel.unit(rng.normal(size=(24, 40, 12, 24)))
        C = channel.unit(rng.normal(size=(24, 96, 24)))
        X, Y = evaluate.observations(vectors, C, 0, 5, 1, 0)
        left, right = evaluate.observations(vectors, C, 0, 4, 1, 0)
        np.testing.assert_array_equal(left, X[:, :4, :4])
        np.testing.assert_array_equal(right, Y[:, :4, :4])
        status, scores, info = evaluate.infer(X, Y)
        self.assertEqual(status.shape, (16, 8))
        self.assertEqual(len(scores), 17)
        self.assertTrue(np.all(np.diag(status) >= 0))
        cal_x, cal_y = evaluate.observations(vectors, C, 0, 5, 0, 0)
        _, cal, flags = evaluate.infer(cal_x, cal_y)
        thresholds = {
            name: (evaluate.absolute_thresholds(-arr[None]) if name == "Absolute"
                   else panel.calibrate(arr[None], flags[None]))
            for name, arr in cal.items()
        }
        rows, missing = evaluate.tally(scores, info, status, thresholds, 5)
        self.assertEqual(len(rows), 52)
        self.assertEqual(missing["Interval"], 0)
        self.assertTrue(all(x.sum() == 16 for x in rows.values()))

    def test_grouped_summary_and_unknown(self):
        st = -np.ones((16, 8), int)
        np.fill_diagonal(st[:8], 1)
        st[0, 1] = 0
        st[8, 0] = 1
        counts = evaluate.readout(st)
        np.testing.assert_array_equal(counts, [7, 7, 0, 1, 0, 0, 0, 1, 0])
        matrix = np.broadcast_to(6 * counts, (3, 4, 4, 4, len(counts)))
        out = evaluate.summaries({"Interval": matrix}, {"Interval": 0})["Interval"]
        self.assertEqual(out["balanced"], 0.875)
        np.testing.assert_allclose(out["paired_percentiles"], [0.875, 0.875])
        with self.assertRaises(ValueError):
            evaluate.summaries({"Interval": matrix * 0}, {})


if __name__ == "__main__":
    unittest.main()

