"""Discovery receives anonymous arrays, scalar outcomes and historical feedback only."""
from time import perf_counter, process_time

import numpy as np

from common import corr, expression, grammar


def statistic(data, program):
    if program == "expert":
        return (data[..., :-1] * data[..., -1:]).mean(1).max(1)
    if not program:
        return np.zeros(len(data))
    return expression(data, program).mean(1)


def predict(histories, scores, target, program):
    x = statistic(histories, program)
    dx = x - x.mean()
    slope = dx @ (scores - scores.mean()) / (dx @ dx) if dx.any() else 0
    return np.clip(scores.mean() + slope * (statistic(target, program) - x.mean()), 0, 1)


def fitness(method, i, p, x, y, credits, errors):
    if method == "error":
        return abs(errors[:, i].mean())
    values = expression(x, p)
    if method in ("outcome", "extra"):
        return abs(corr(values.mean(1), y))
    if method == "hybrid":
        return abs(corr(values.mean(1), y)) + abs(corr(values, credits[:, 0]).mean())
    return abs(corr(values, credits[:, ("guided", "shuffled", "zero").index(method)]).mean())


def walk(space, evaluate, mode, seed):
    start, cpu = perf_counter(), process_time()
    rng = np.random.default_rng(seed)
    order = iter(rng.permutation(len(space)).tolist())
    seen, top, trace = set(), [], []
    limit = len(space) if mode == "all" else min(128, len(space))
    for k in range(limit):
        idx = None
        if mode == "all":
            idx = k
        elif mode == "evolution" and k >= 16 and rng.random() >= .25:
            parent = set(space[top[rng.integers(4)][1]])
            options = [i for i, p in enumerate(space) if i not in seen
                       and len(parent.difference(p)) <= 1 and len(set(p) - parent) <= 1]
            if options:
                idx = options[rng.integers(len(options))]
        if idx is None:
            idx = next(i for i in order if i not in seen)
        seen.add(idx)
        score = float(evaluate(idx, space[idx]))
        # Grammar indices already encode length, then lexical order.
        top = sorted(top + [(-score, idx)])[:4]
        trace.append((idx, score, top[0][1], perf_counter() - start, process_time() - cpu))
    return trace


def oracle(histories, scores, targets, program):
    return {h: predict(histories[:h], scores[:h], targets, program) for h in (6, 16)}


def discover(histories, scores, targets, credits, errors, seeds):
    programs, traces, forecasts = [], [], []
    for h in (6, 16):
        for degree in (3, 2):
            space = grammar(histories.shape[-1], degree)

            def save(method, mode, budget, rep, program, path=(), calibration=h):
                key = (h, degree, method, mode, budget, rep)
                programs.append(dict(key=key, program=program, count=len(path),
                                     seconds=path[-1][3] if path else 0,
                                     cpu=path[-1][4] if path else 0))
                forecasts.append(predict(histories[:calibration], scores[:calibration],
                                         targets, program))

            for method in ("outcome", "guided", "shuffled", "error", "zero", "hybrid", "extra"):
                if method == "extra" and h != 6:
                    continue
                n = len(scores) if method == "extra" else h

                def evaluate(i, p):
                    return fitness(method, i, p, histories[:n], scores[:n], credits[:h], errors[:h])

                def run(mode, rep):
                    path = walk(space, evaluate, mode, seeds[rep])
                    traces.extend((h, degree, method, mode, rep, step, *entry)
                                  for step, entry in enumerate(path, 1))
                    return path

                path = run("all", 0)
                winner = space[path[-1][2]]
                save(method, "all", 0, 0, winner, path, n)
                if method == "extra":
                    save("extra6", "all", 0, 0, winner, path)
                if method in ("zero", "hybrid", "extra"):
                    continue
                for rep in range(len(seeds)):
                    pair = {mode: run(mode, rep) for mode in ("uniform", "evolution")}
                    cutoff = min(t[63][3] for t in pair.values())
                    for mode, t in pair.items():
                        for budget in (16, 64, 128):
                            prefix = t[:budget]
                            save(method, mode, budget, rep, space[prefix[-1][2]], prefix)
                        if method == "guided" and degree == 3:
                            prefix = [r for r in t if r[3] <= cutoff] or t[:1]
                            save(method, mode, "time", rep, space[prefix[-1][2]], prefix)
        save_baselines = [("mean", ()), ("expert", "expert")]
        for method, p in save_baselines:
            programs.append(dict(key=(h, 0, method, "all", 0, 0), program=p,
                                 count=0, seconds=0, cpu=0))
            forecasts.append(predict(histories[:h], scores[:h], targets, p))
    return programs, traces, np.stack(forecasts)
