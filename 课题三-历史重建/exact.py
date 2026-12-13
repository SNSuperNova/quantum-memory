"""3A. Random queries plus a separate complete age profile."""
import numpy as np
from memory import SEEDS, interval, paired, read, save, write

PER_SEED = 8000
LENGTHS = (16, 32, 64, 128)


def predictions(bits, wrong):
    n, length = bits.shape
    time = np.arange(length)
    # A single phase counts signed steps, independent of their order.
    passive = ((2 * bits.astype(np.int16) - 1).sum(axis=1) % 257)
    majority = (passive > 0) & (passive <= 128)
    state = write(bits[:, :, None], time % 16, 16)
    decoded = read(state)[:, :, 0]
    timed = decoded[:, time % 16]
    # Fresh address per time as a non-compressed positive control.
    full = read(write(bits[:, :, None], time, length))[:, :, 0]
    register = bits[:, -80:].copy()
    return {
        "time_only": (0, np.zeros_like(bits)),
        "sum_only": (9, np.broadcast_to(majority[:, None], bits.shape)),
        "phase16": (80, timed),
        "shuffled": (80, decoded[np.arange(n)[:, None], wrong % 16]),
        "shift80": (80, np.pad(register, ((0, 0), (max(length - 80, 0), 0)))),
        "full": (5 * length, full),
    }


def run():
    summary, ages, paired_rows, seeds = [], [], [], []
    for length in LENGTHS:
        age_hits = {}
        queries = {}
        costs = {}
        for seed in SEEDS:
            rng = np.random.default_rng([seed, length])
            bits = rng.integers(2, size=(PER_SEED, length), dtype=np.int8)
            # Query choice is independent of all writes. A nonzero shift permutes the times.
            wrong = (np.arange(length) + rng.integers(1, length, (PER_SEED, 1))) % length
            answers = predictions(bits, wrong)
            target = rng.integers(length, size=PER_SEED)
            index = np.arange(PER_SEED)
            for method, (cost, pred) in answers.items():
                correct = pred == bits
                selected = correct[index, target]
                age_hits[method] = age_hits.get(method, 0) + correct.sum(axis=0)[::-1]
                queries.setdefault(method, []).append(selected)
                costs[method] = cost
                seeds.append(dict(length=length, seed=seed, method=method,
                                  queries=PER_SEED, hits=selected.sum()))
        outcomes = {k: np.concatenate(v) for k, v in queries.items()}
        for method, hits in outcomes.items():
            n = len(hits)
            summary.append(dict(length=length, method=method, storage_bits=costs[method],
                                queries=n, hits=hits.sum(), **interval(hits.sum(), n)))
            for age, k in enumerate(age_hits[method]):
                ages.append(dict(length=length, method=method, age=age, trials=n, hits=k,
                                 **interval(k, n)))
        for control in ("shuffled", "time_only", "sum_only", "shift80"):
            paired_rows.append(dict(length=length, control=control, trials=n,
                                    **paired(outcomes["phase16"], outcomes[control])))
        print(length, {k: round(float(v.mean()), 5) for k, v in outcomes.items()})
    save("exact.csv", summary)
    save("by_age.csv", ages)
    save("exact_pairs.csv", paired_rows)
    save("exact_seeds.csv", seeds)


if __name__ == "__main__":
    run()
