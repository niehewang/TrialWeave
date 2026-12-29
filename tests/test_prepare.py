"""Synthetic signal and ordering checks."""

import hashlib
import unittest

import numpy as np
import prepare


class Preparation(unittest.TestCase):
    def test_order(self):
        self.assertEqual(
            prepare.ordering_key("example", True), hashlib.sha256(b"952:example").digest()
        )
        self.assertEqual(
            prepare.ordering_key("example"),
            hashlib.sha256(bytes([84, 87, 55, 49, 50, 58]) + b"example").digest(),
        )

    def test_centering(self):
        x = np.linspace(-0.7, 0.7, 32003, dtype="float32")
        v, start = prepare.crop(x, 16000)
        self.assertEqual(start, 1)
        np.testing.assert_array_equal(v, x[1:-2])
        z = x[:12801]
        a, offset = prepare.crop(z, 16000, command=True)
        self.assertEqual(offset, -1599)
        np.testing.assert_array_equal(a[1599:14400], z)
        self.assertFalse(a[:1599].any() or a[14400:].any())
        self.assertIsNone(prepare.crop(z[:12000], 16000, command=True))
        self.assertIsNone(prepare.crop(np.zeros(32000, np.float32), 16000))

    def test_resampling(self):
        x = (0.4 * np.sin(2 * np.pi * 330 * np.arange(96006) / 48000.0)).astype("float32")
        z, start = prepare.crop(x, 48000)
        self.assertEqual((start, len(z), z.dtype), (3, 32000, np.dtype("float32")))
        result = prepare.bandwidth(np.stack([z, -z]))
        np.testing.assert_allclose(result[0], -result[1], atol=1e-6)
        self.assertEqual(result.shape, (2, 32000))
        with self.assertRaises(ValueError):
            prepare.bandwidth(x[:321][None])


if __name__ == "__main__":
    unittest.main()
