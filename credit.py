from time import process_time

import numpy as np
from common import corr, expression, grammar
from generator import design, correctness


def deletions(contributions, challenge):
    return correctness(contributions.sum(0) - contributions, challenge).mean(1)


def feedback(histories, past, shuffle_seed):
    rng = np.random.default_rng(shuffle_seed)
    start = process_time()
    challenge = design(past)
    setup = process_time() - start
    costs, outcomes, credits, correct = [], [], [], []
    for i, data in enumerate(histories):
        start = process_time()
        contributions = design(data)
        hits = correctness(contributions.sum(0), challenge)
        outcomes.append(hits.mean())
        costs.append((i, "full", 1, len(past), len(data),
                      process_time() - start + (setup if i == 0 else 0)))
        if i < 16:
            correct.append(hits)
            start = process_time()
            real = outcomes[-1] - deletions(contributions, challenge)
            costs.append((i, "delete", len(data), len(data)*len(past), len(data),
                          process_time() - start))
            credits.append((real, rng.permutation(real), np.zeros_like(real)))
    start = process_time()
    signed = np.array([corr(expression(past, p), np.array(correct))
                       for p in grammar(past.shape[1])]).T
    costs.append((0, "error_summary", 0, 0, 0, process_time() - start))
    return np.array(outcomes), np.array(credits), signed, costs
