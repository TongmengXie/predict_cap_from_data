import json
from pathlib import Path

import numpy as np

P = json.loads(Path(__file__).with_name("protocol.json").read_text())


def stream(seed, kind, name):
    return np.random.default_rng([seed, P["worlds"].index(kind), P["streams"].index(name)])


def rows(rng, order, n, reliability=None, challenge=False):
    y = rng.choice([-1, 1], n)
    p = np.full(10, .5) if challenge else rng.uniform(*P["ordinary"], 10)
    p[0] = P["stable"]
    if reliability is not None:
        p[1] = reliability
    if challenge:
        p[1] = 0
    x = y[:, None] * np.where(rng.random((n, 10)) < p, 1, -1)
    z = x[:, 1].copy()
    if len(order) == 11:
        u = rng.choice([-1, 1], n)
        x[:, 1] = u
        x = np.column_stack((x, u * z))
    return np.column_stack((x[:, order], y)).astype(np.int8), z


def generate(seed, kind):
    composite = kind == "composite"
    order = stream(seed, kind, "roles").permutation(10 + composite)
    hidden = sorted(order.tolist().index(i) for i in ([1, 10] if composite else [1]))
    truth = dict(program=hidden + [len(order)], stable=order.tolist().index(0))
    data = {}
    for split in ("histories", "iid", "shift"):
        rng = stream(seed, kind, split)
        count = P["extra"] if split == "histories" else P["targets_per_regime"]
        data[split] = np.stack([rows(rng, order, P["rows"],
                                    rng.uniform(*P["shift"]) if split == "shift" else None)[0]
                                for _ in range(count)])
    for split in ("past", "test"):
        data[split] = rows(stream(seed, kind, split), order, P["challenge"], challenge=True)[0]
    return data, truth


def design(data):
    x = data[:, :-1].astype(float)
    if x.shape[1] == 11:
        i, j = np.triu_indices(11, 1)
        x = np.column_stack((x, x[:, i] * x[:, j]))
    return x * data[:, -1:]


def correctness(weights, challenge):
    return (np.sign(weights @ challenge.T) + 1) / 2


def diagnostic(kind):
    results = []
    for seed in range(200000, 200010):
        order = stream(seed, kind, "roles").permutation(10 + (kind == "composite"))
        rng = stream(seed, kind, "diagnostic")
        challenge = design(rows(rng, order, 1024, challenge=True)[0])
        def scores(p):
            rng = stream(seed, kind, "diagnostic")
            rows(rng, order, 1024, challenge=True)
            w = np.stack([design(rows(rng, order, 64, p)[0]).sum(0) for _ in range(32)])
            return correctness(w, challenge).mean(1)
        results.append([scores(.5), scores(.99)])
    return np.array(results)
