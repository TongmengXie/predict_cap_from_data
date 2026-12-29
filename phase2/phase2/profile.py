from time import perf_counter
from pathlib import Path
import numpy as np
from .benchmark import benchmark
from .history import collect

if __name__ == '__main__':
    for seed in range(400000,400010):
        start = perf_counter()
        values = collect(*benchmark(seed,'composite'),seed)
        np.savez(Path('runs')/f'{seed}.npz',**values)
        a = values['audit']
        print(seed,perf_counter()-start,values['cost'],a[:,-1,0].mean()-a[:,0,0].mean(),
              np.median(a[:,-1,4]),values['checks'][:,-1].mean(),flush=True)
