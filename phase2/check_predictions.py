"""Reapply trusted local models in a child that receives only models and labelled rows."""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np


def deploy():
    from phase2.discovery import predict
    models,rows = pickle.load(sys.stdin.buffer)
    if any(name in sys.modules for name in ('generator','phase2.train','phase2.benchmark')):
        raise RuntimeError('unexpected dependency')
    pickle.dump([predict(m,rows) for m in models],sys.stdout.buffer)


def check(path):
    from phase2.__main__ import verify
    from phase2.benchmark import benchmark
    info = verify(path)
    data,_ = benchmark(info['seed'],info['kind'])
    rows = np.concatenate((data['iid'],data['shift']))[:,::-1]
    models = pickle.loads((path/'models.pkl').read_bytes())
    records = json.loads((path/'forecasts.json').read_text())
    # Exclude the explicitly privileged planted comparator.
    pairs = [(m,r) for m,r in zip(models,records,strict=True) if r['mode']!='oracle']
    result = subprocess.run([sys.executable,__file__,'--child'],check=True,
                            input=pickle.dumps(([m for m,_ in pairs],rows)),stdout=subprocess.PIPE)
    np.testing.assert_allclose(pickle.loads(result.stdout),[r['predictions'] for _,r in pairs],
                               rtol=0,atol=1e-14)
    print(path,len(pairs)*64,'predictions matched')


if __name__=='__main__':
    if sys.argv[1:] == ['--child']:
        deploy()
    else:
        for path in sys.argv[1:]:
            check(Path(path))
