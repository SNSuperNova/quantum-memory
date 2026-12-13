"""Eight oscillators, three hidden targets. Run with Python and NumPy."""
import csv
import hashlib
import json
import math
import platform
from itertools import combinations
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (20261213, 20261214, 20261215, 20261216, 20261217)
BASE_TRIALS = 20_000
SWEEP_TRIALS = 4_000
TIMES = (0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DRIFT = (0.001, 0.005, 0.01)
DIFFUSION = (1, 3, 6)
N = 8
TARGETS = np.array(list(combinations(range(N), 3)))
MASKS = np.zeros((len(TARGETS), N), dtype=bool)
MASKS[np.arange(len(TARGETS))[:, None], TARGETS] = True
TAU = 2 * np.pi


def decode(phasors, *, reset=False):
    """Score all triples with no access to labels, offsets, or trial history."""
    a, b, c = TARGETS.T
    triples = phasors[:, a] + phasors[:, b] + phasors[:, c]
    if not reset:
        # Hypothetically undo a quarter-turn delay, then measure global alignment.
        triples = phasors.sum(axis=1, keepdims=True) + (1j - 1) * triples
    return np.abs(triples).argmax(axis=1)


def prepare(rng, count):
    truth = rng.integers(len(TARGETS), size=count)
    chosen = MASKS[truth]
    before = np.exp(1j * rng.uniform(0, TAU, (count, N)))
    common = np.exp(1j * rng.uniform(0, TAU, (count, 1)))
    # During the write interval the unpaused units advance a quarter period.
    advance = np.where(chosen, 1, 1j)
    written = {
        "A": before * advance,
        "B": common * advance,
        "C": np.where(chosen, common, before * 1j),
        "D": before * 1j,
    }
    return truth, before, written


def score(truth, before, written, rotation):
    observations = {name: phases * rotation for name, phases in written.items()}
    # A+ is the only readout with a separate pre-stimulus reference.
    observations["A+"] = observations["A"] * before.conj()
    for group, observed in observations.items():
        guessed = decode(observed, reset=(group == "C"))
        yield group, int(np.count_nonzero(guessed == truth))


def run_seed(seed):
    baseline, sweep, offsets, diffusion = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    clean = prepare(baseline, BASE_TRIALS)
    for group, hits in score(*clean, 1):
        yield ("baseline", 0, 0, 0, group, seed, BASE_TRIALS, hits)

    sample = prepare(sweep, SWEEP_TRIALS)
    shape = (SWEEP_TRIALS, N)
    # Per-unit frequency error is fixed for a trial. Brownian increments are fresh.
    rates = offsets.normal(size=shape)
    walk = np.zeros(shape)
    previous = 0
    conditions = [(0, 0)] + [(s, 0) for s in DRIFT] + [(0, s) for s in DIFFUSION]
    for t in TIMES:
        walk += math.sqrt(t - previous) * diffusion.normal(size=shape)
        previous = t
        for drift, noise in conditions:
            theta = TAU * (t % 1 + drift * t * rates) + np.deg2rad(noise) * walk
            for group, hits in score(*sample, np.exp(1j * theta)):
                yield ("sweep", t, drift, noise, group, seed, SWEEP_TRIALS, hits)


def wilson(hits, count):
    z = 1.959963984540054
    p = hits / count
    center = (hits + z**2 / 2) / (count + z**2)
    width = z * math.sqrt(count * p * (1 - p) + z**2 / 4) / (count + z**2)
    return max(0, center - width), min(1, center + width)


def write_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def run():
    DATA.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        rows.extend(run_seed(seed))
        print(f"Seed {seed} complete", flush=True)

    keys = ["stage", "cycles", "frequency_sd_fraction", "phase_sd_deg_sqrt_cycle", "group"]
    write_table(DATA / "by_seed.csv", keys + ["seed", "trials", "hits"], rows)
    totals = {}
    for *key, seed, trials, hits in rows:
        n, k = totals.get(tuple(key), (0, 0))
        totals[tuple(key)] = (n + trials, k + hits)
    summary = []
    for key, (n, k) in totals.items():
        row = (*key, n, k, k / n, *wilson(k, n))
        summary.append(row)
        if key[0] == "baseline":
            print(row)
    write_table(DATA / "accuracy.csv", keys + ["trials", "hits", "accuracy", "lo95", "hi95"], summary)
    metadata = {
        "python": platform.python_version(), "numpy": np.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rng": "PCG64", "seeds": SEEDS, "oscillators": N, "selected": 3,
        "baseline_trials_per_seed": BASE_TRIALS, "sweep_trials_per_seed": SWEEP_TRIALS,
        "pause_cycles": 0.25, "wait_cycles": TIMES,
        "frequency_sd_fraction": DRIFT, "phase_sd_deg_sqrt_cycle": DIFFUSION,
        "interval": "Wilson 95%, pointwise", "chance": 1 / len(TARGETS),
        "sweep": "Post-write only. Same trials and standardized noise across conditions and times.",
    }
    (DATA / "parameters.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
