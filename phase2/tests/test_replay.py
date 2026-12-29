import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from phase2.__main__ import verify,sha
from phase2.train import schedule,train,utility,effects
from phase2.benchmark import benchmark


class Intervention(unittest.TestCase):
    def test_suppression(self):
        data,_ = benchmark(400000,'original')
        x = data['histories'][0]
        ev = data['past'][:32]
        plan = schedule(10,[400000,0,0,0])
        path = train(x,plan)
        _,r = effects(x,plan,path,[ev,ev],[])
        weights = np.ones((3,64))
        weights[1,5] = 0
        alt = train(x,plan,weights)
        self.assertEqual(r[5,1,0,1],0)
        self.assertAlmostEqual(r[5,1,0,3],utility(ev,path[-1])-utility(ev,alt[-1]))
        self.assertAlmostEqual(-.4-(-.46),.06)

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = ['history.npz','models.pkl','run.json','forecasts.json','uv.lock']
            for name in files:
                (root/name).write_bytes(b'')
            (root/'freeze.sha256').write_text(''.join(f'{sha(b"")}  {name}\n' for name in files))
            (root/'forecasts.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'seal mismatch'):
                verify(root)
