import csv
import hashlib
from itertools import combinations

import numpy as np


def grammar(width, degree=3):
    return [p for d in range(1, degree + 1) for p in combinations(range(width), d)]


def expression(x, p):
    return np.prod(x[..., list(p)], axis=-1, dtype=float)


def corr(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    norm = np.sqrt((x*x).sum(-1) * (y*y).sum(-1))
    return (x*y).sum(-1) / np.where(norm == 0, 1, norm)


def write(path, fields, records):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(records)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(records, expected):
    keys = list(records)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate IDs")
    if set(keys) - set(expected):
        raise ValueError("split violation or unknown keys")
    if set(expected) - set(keys):
        raise ValueError("missing keys")
