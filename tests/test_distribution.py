"""Check detection rules using constructed sentinel strings only."""
import unittest
import release_audit as scan


class Distribution(unittest.TestCase):
    def setUp(self):
        self.original = scan.ERRORS
        scan.ERRORS = []

    def tearDown(self):
        scan.ERRORS = self.original

    def test_synthetic_patterns(self):
        cases = [
            ("credential", "api_" + "key=" + "fixture"),
            ("credential", "gh" + "p_" + "x" * 24),
            ("location", "/" + "home/" + "fixture"),
            ("location", "X" + ":\\" + "fixture"),
            ("network", ".".join(map(str, (192, 0, 2, 11)))),
            ("editorial", "under" + " review"),
            ("work records", "project" + "_state"),
        ]
        for expected, example in cases:
            with self.subTest(expected=expected):
                scan.ERRORS.clear()
                scan.scan(example, "fixture")
                self.assertIn((expected, "fixture"), scan.ERRORS)

    def test_reject_binary_and_unexpected_path(self):
        scan.inspect("wrong" + ".pem", bytes([0]), "fixture")
        self.assertIn(("unexpected path", "fixture"), scan.ERRORS)
        self.assertIn(("oversize or binary", "fixture"), scan.ERRORS)

    def test_permitted_source(self):
        scan.inspect("src/channel.py", b"value = 5\n", "fixture")
        self.assertEqual(scan.ERRORS, [])


if __name__ == "__main__":
    unittest.main()

