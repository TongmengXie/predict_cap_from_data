import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from common import corr, grammar, validate
from experiment import authorize, freeze, score
from generator import generate
from search import predict, walk


class Search(unittest.TestCase):
    def test_pairing_and_ties(self):
        for degree, count in [(2, 78), (3, 298)]:
            space = grammar(12, degree)
            self.assertEqual(len(space), count)
            def path(mode):
                trace = walk(space, lambda i,p: 0, mode, 11)
                ids = [r[0] for r in trace]
                self.assertEqual(len(set(ids)), min(count, 128))
                self.assertEqual(trace[-1][2], min(ids))
                return ids
            self.assertEqual(path("uniform")[:16], path("evolution")[:16])
        self.assertEqual(corr(np.ones(6), np.arange(6)), 0)

    def test_invariance(self):
        data, audit = generate(200000, "composite")
        x, target = data["histories"][:6], data["iid"]
        y = np.arange(6)/6
        p = tuple(audit["program"])
        pred = predict(x, y, target, p)
        del audit
        self.assertGreater(np.ptp(pred), 0)
        np.testing.assert_array_equal(pred, predict(x, y, target[:, ::-1], p))

    def test_boundaries(self):
        for ids, error in [([1], "missing"), ([1,1], "duplicate"), ([1,3], "split")]:
            with self.assertRaisesRegex(ValueError, error):
                validate(ids, [1,2])
        with self.assertRaises(PermissionError):
            authorize(300000, None)
        with self.assertRaises(ValueError):
            authorize(200010, None)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"world"
            freeze(path, 200000, "composite")
            self.assertFalse((path/"scores.csv").exists())
            records = [json.loads(line) for line in (path/"programs.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 534)
            with (path/"forecasts.csv").open("a") as f:
                f.write("changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                score(path)
            self.assertFalse((path/"scores.csv").exists())
