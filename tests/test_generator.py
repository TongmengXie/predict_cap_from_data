import unittest
import numpy as np
from generator import rows, diagnostic, generate


class Generator(unittest.TestCase):
    def test_interaction(self):
        rng = np.random.default_rng(42)
        order = rng.permutation(11)
        data, z = rows(rng, order, 100000, .99)
        u, v = data[:, np.argsort(order)[[1, 10]]].T
        np.testing.assert_array_equal(u * v, z)
        for x in (u, v):
            self.assertLess(abs(np.corrcoef(x, data[:, -1])[0, 1]), .015)

    def test_reliability(self):
        for kind in ("original", "composite"):
            scores = diagnostic(kind)
            print(kind, scores.mean((0, 2)), scores.min(), scores.max())
            self.assertTrue((scores[:, 0].mean(1) > scores[:, 1].mean(1)).all())

    def test_independence(self):
        data, _ = generate(200000, "composite")
        self.assertFalse(np.array_equal(data["past"], data["test"]))
