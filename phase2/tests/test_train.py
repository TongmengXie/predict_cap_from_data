import unittest
import numpy as np
from phase2.train import schedule, train, reverse, utility
from phase2.benchmark import benchmark


class Replay(unittest.TestCase):
    def test_derivatives(self):
        data,_ = benchmark(400000,'composite')
        x,ev = data['histories'][0], data['past']
        plan = schedule(11,[400000,0,0,0])
        path = train(x,plan)
        ones = np.ones((3,64))
        replay = train(x,schedule(11,[400000,0,0,0]),ones)
        for t in [0,16,32,48]:
            for a,b in zip(path[t],replay[t]):
                np.testing.assert_array_equal(a,b)
            s = reverse(x,plan[1],path,ev,t)
            self.assertFalse(s[t//16:].any())
            np.testing.assert_allclose(s.sum(0),reverse(x,plan[1],path,ev,t,True)[0],atol=1e-14)
            d = np.random.default_rng(t).normal(size=ones.shape)
            def value(h):
                return utility(ev,train(x,plan,ones+h*d)[t])
            self.assertAlmostEqual((s*d).sum(),(value(.0001)-value(-.0001))/.0002,9)
