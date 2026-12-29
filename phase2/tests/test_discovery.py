import pickle
import unittest
import numpy as np
from phase2.discovery import profiles,fit,predict
from phase2.__main__ import check


class Discovery(unittest.TestCase):
    def test_controls(self):
        rng = np.random.default_rng(42)
        s = rng.normal(size=(6,64,3,2))
        p = profiles(s,'permuted').reshape(s.shape)
        np.testing.assert_allclose(s.sum(2),p.sum(2))
        self.assertFalse(np.array_equal(p,s))
        x = rng.choice([-1,1],(7,64,12))
        m = fit(x[:6],rng.random(6),'resolved',3,profiles(s,'resolved'))
        result = predict(m,x[6:])
        del s,p
        np.testing.assert_allclose(result,predict(pickle.loads(pickle.dumps(m)),x[6:,::-1]))
        with self.assertRaises(PermissionError):
            check(500000)
