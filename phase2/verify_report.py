"""Recompute the primary comparison without importing the reporting code."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    values = []
    for world in range(400000,400010):
        folder = root/f'dev-{world}'
        with np.load(folder/'scores.npz') as data:
            targets = [sum(row)/3 for row in data['actual'][32:]]
        records = json.loads((folder/'forecasts.json').read_text())
        methods = {r['mode']:r['predictions'][32:] for r in records if r['h']==16 and r['degree']==3}
        row = {}
        for mode,pred in methods.items():
            row[mode] = sum(abs(x-y) for x,y in zip(pred,targets,strict=True))*100/32
        values.append(row)
    with (Path(__file__).parent/'development/gains.csv').open() as f:
        for record in csv.DictReader(f):
            if (record['histories'],record['degree'],record['regime'])!=('16','3','shifted'):
                continue
            method = record['comparator']
            raw = np.array([v[method] for v in values])
            gains = raw-np.array([v['resolved'] for v in values])
            indices = np.random.default_rng(87).integers(10,size=(10000,10))
            expected = [raw.mean(),gains.mean(),*np.percentile(gains[indices].mean(1),[2.5,97.5])]
            np.testing.assert_allclose(expected,[float(record[k]) for k in ('mae_pp','estimate','lower','upper')],
                                       atol=1e-12,rtol=0)
            print(method,*expected)


if __name__=='__main__':
    main(Path(sys.argv[1]))
