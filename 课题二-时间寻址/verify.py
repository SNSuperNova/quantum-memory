"""Cross-check archived measurements using independent counting and error bounds."""
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PARAMS = json.loads((DATA / "parameters.json").read_text(encoding="utf-8"))
TIMES = np.arange(105)


def read(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_windows(row, probability):
    reliable = np.asarray(probability) >= .95
    failures = np.flatnonzero(~reliable)
    bounds = np.r_[-1, failures, 105]
    lengths = np.diff(bounds) - 1
    best = np.argmax(lengths)
    prefix = int(bounds[1])
    starts = str(bounds[best] + 1) if lengths[best] else ""
    mean_n = max([0] + [n for n in range(1, 106)
                        if math.fsum(probability[:n]) >= .95 * n - 1e-12])
    assert (int(row["prefix95_n"]), row["longest95_start_s"],
            int(row["longest95_n"]), int(row["mean_prefix95_n"])) == (
                prefix, starts, lengths[best], mean_n)


def check_addresses():
    addresses = read("addresses.csv")
    assert len(addresses) == 106
    for t, row in enumerate(addresses):
        assert list(map(int, row.values())) == [t, t % 3, t % 5, t % 7, t % 105]
    assert len({(t % 3, t % 5, t % 7) for t in range(105)}) == 105
    single = read("precision_by_time.csv")
    summary = read("precision.csv")
    known = read("known_window.csv")
    assert len(single) == 105 * len(summary)
    assert [int(r["levels"]) for r in summary] == PARAMS["levels_per_channel"]
    for row, window in zip(summary, known, strict=True):
        q = int(row["levels"])
        assert int(window["levels"]) == q
        # Odd denominators exclude exact half-sector ties.
        keys = [tuple(round(t * q / p) % q for p in (3, 5, 7)) for t in range(105)]
        freq = Counter(keys)
        size = math.prod(min(q, p) for p in (3, 5, 7))
        assert int(row["distinct"]) == len(freq) == size
        assert np.isclose(float(row["accuracy"]), size / 105)
        assert np.isclose(float(row["repeat_fraction"]), 1 - size / 105)
        assert np.isclose(float(row["ambiguous_fraction"]),
                          sum(freq[k] > 1 for k in keys) / 105)
        repeat = [keys.index(k) != t for t, k in enumerate(keys)]
        assert row["first_repeat_s"] == (str(repeat.index(True)) if any(repeat) else "")
        indices = [i for i, k in enumerate(keys) if freq[k] > 1]
        assert row["first_ambiguous_s"] == (str(indices[0]) if indices else "")
        verify_windows(row, [1 / freq[k] for k in keys])
        subset = [x for x in single if int(x["levels"]) == q]
        assert len(subset) == 105
        for t, x in enumerate(subset):
            assert int(x["t"]) == t and tuple(int(x[n]) for n in ("q3","q5","q7")) == keys[t]
            assert int(x["candidates"]) == freq[keys[t]]
            assert float(x["accuracy"]) == 1 / freq[keys[t]]
            assert int(x["repeated"]) == repeat[t]
        valid = [(n, -start) for n in range(1, 106) for start in range(106 - n)
                 if 20 * len(set(keys[start:start+n])) >= 19 * n]
        assert int(window["unique_prefix_n"]) == (repeat.index(True) if any(repeat) else 105)
        assert int(window["mean_prefix95_n"]) == max(n for n, s in valid if s == 0)
        assert (int(window["best_mean95_n"]), -int(window["best_start_s"])) == max(valid)
    print("All addresses, sector counts, collisions and search windows verified.")


def check_reference():
    # 1/3 - 3/5 + 2/7 = 2/105. The inverse of 2 modulo 105 is 53.
    phase = TIMES[:, None] * [35, 21, 15]
    for offset in TIMES:
        assert np.array_equal((53 * (((phase + offset) % 105) @ [1, -3, 2])) % 105, TIMES)
    origin = read("origin.csv")
    assert len(origin) == 3
    for row, (task, count, total) in zip(origin, [
        ("common_angle_elapsed", 105**2, 105**2),
        ("hidden_epoch_absolute", 105, 105**2),
        ("hidden_epoch_interval", 105**3, 105**3),
    ]):
        assert row["task"] == task
        assert (int(row["correct"]), int(row["total"])) == (count, total)
        assert float(row["accuracy"]) == count / total
    print("Common-angle cancellation, epoch ambiguity and interval recovery verified.")


def check_read_noise():
    rows = read("read_noise.csv")
    assert [int(r["bound_deg"]) for r in rows] == PARAMS["uniform_read_noise_bounds_deg"]
    for row in rows:
        width = int(row["bound_deg"])
        # For widths <= 60 degrees each channel can move at most one residue.
        middle = [min(1, 180 / (p * width)) for p in (3, 5, 7)]
        branches = [[(1-p)/2, p, (1-p)/2] for p in middle]
        repeat = math.prod(1 - math.prod(v) for v in product(*branches))
        correct = math.prod(middle)
        assert np.isclose(float(row["accuracy"]), correct)
        assert np.isclose(float(row["expected_repeat_fraction"]), repeat)
        assert row["first_possible_error_s"] == ("0" if correct < 1 else "")
        assert int(row["longest95_n"]) == (105 if correct >= .95 else 0)
    print("Reading-noise probabilities verified.")


def check_drift():
    summary = read("drift.csv")
    by_seed = read("drift_by_seed.csv")
    by_time = read("drift_by_time.csv")
    pairs = [(m, a) for m in ("constant", "linear") for a in PARAMS["fractional_error_bounds"]]
    assert [(r["model"], float(r["bound"])) for r in summary] == pairs
    assert len(by_time) == 105 * len(pairs)
    assert len(by_seed) == len(PARAMS["seeds"]) * len(pairs)
    max_gap = 0
    for row in summary:
        def same_condition(item):
            return all(row[k] == item[k] for k in ("model", "bound"))

        seeds = list(filter(same_condition, by_seed))
        data = list(filter(same_condition, by_time))
        assert [int(s["seed"]) for s in seeds] == PARAMS["seeds"]
        assert [int(x["t"]) for x in data] == list(range(105))
        gain = TIMES if row["model"] == "constant" else TIMES**2 / 208
        width = float(row["bound"])
        assert gain[-1] * width < 2.5
        for seed in seeds:
            # A trajectory succeeds iff its largest time error is below half a second.
            # This check uses neither phase wrapping nor the CRT decoder.
            assert int(seed["trials"]) == PARAMS["trials_per_seed"]
            rng = np.random.Generator(np.random.PCG64(int(seed["seed"])))
            amplitudes = np.abs(rng.uniform(-1, 1, (int(seed["trials"]), 3))).max(axis=1)
            hits = (amplitudes[:, None] * width * gain < .5).sum(axis=0)
            assert np.array_equal(hits, [int(seed[f"hits_{t}"]) for t in TIMES])
        n = sum(int(s["trials"]) for s in seeds)
        assert n == int(row["trials"])
        assert np.isclose(sum(int(s["repeats"]) for s in seeds) / (105*n),
                          float(row["repeat_fraction"]))
        p = np.array([float(x["accuracy"]) for x in data])
        exact = np.array([min(1, 1/(2*w))**3 if w else 1 for w in width*gain])
        for t, x in enumerate(data):
            total = sum(int(s[f"hits_{t}"]) for s in seeds)
            assert int(x["trials"]) == n and total == int(x["hits"])
            assert total / n == p[t] and np.isclose(float(x["expected_accuracy"]), exact[t])
        assert np.isclose(p.mean(), float(row["accuracy"]))
        assert np.isclose(exact.mean(), float(row["expected_accuracy"]))
        verify_windows(row, exact)
        assert np.count_nonzero(p >= .95) == int(row["observed_prefix95_n"])
        for rates, field in [(p, "first_observed_error_s"), (exact, "first_possible_error_s")]:
            assert np.all(np.diff(rates) <= 0)
            assert next((str(i) for i, v in enumerate(rates) if v < 1), "") == row[field]
        max_gap = max(max_gap, np.max(np.abs(p - exact)))
    print(f"All 1,260 time points verified. Max empirical gap: {100 * max_gap:.4f} pp.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    assert hashlib.sha256((ROOT / "experiment.py").read_bytes()).hexdigest() == PARAMS["source_sha256"]
    check_addresses()
    check_reference()
    check_read_noise()
    check_drift()
