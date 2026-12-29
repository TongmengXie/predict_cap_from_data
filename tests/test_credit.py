import unittest
import numpy as np

from credit import deletions
from generator import generate, design, correctness


class Credit(unittest.TestCase):
    def test_all_refits(self):
        for kind in ("original", "composite"):
            data, _ = generate(200000, kind)
            challenge = design(data["past"])
            for x in data["histories"][:2]:
                brute = [correctness(design(np.delete(x, i, 0)).sum(0), challenge).mean()
                         for i in range(len(x))]
                np.testing.assert_array_equal(deletions(design(x), challenge), brute)
