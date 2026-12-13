"""Integer-second time addressing with three classical oscillators."""
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
PERIODS = np.array([3, 5, 7])
N = math.lcm(*map(int, PERIODS))
T = np.arange(N)
STEPS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64)
BOUNDS = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
NOISE_DEG = (5, 15, 25, 26, 27, 28, 30, 36, 45, 60)
SEEDS = (27181, 27182, 27183, 27184, 27185)
TRIALS = 10_000
THRESHOLD = 0.95


def save(name, header, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header.split())
        writer.writerows(rows)


def decode(residues):
    """Single-snapshot decoder, no time, trajectory or true frequencies supplied."""
    return (np.asarray(residues) @ np.array([70, 21, 15])) % N


def windows(p):
    """Fixed decoder. Report counts of integer timestamps; an empty run has no start."""
    good = p >= THRESHOLD
    edges = np.diff(np.r_[0, good.astype(int), 0])
    starts = np.flatnonzero(edges == 1)
    lengths = np.flatnonzero(edges == -1) - starts
    best = np.argmax(lengths) if lengths.size else None
    prefix = int(np.cumprod(good).sum())
    averages = np.cumsum(p) / (T + 1)
    mean_prefix = int(np.max(np.where(averages >= THRESHOLD - 1e-12, T + 1, 0)))
    if best is None:
        return prefix, "", 0, mean_prefix
    return prefix, int(starts[best]), int(lengths[best]), mean_prefix


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else ""


def quantize(residues, levels):
    # Round to nearest sector on the circle using exact integer arithmetic.
    return ((2 * levels * residues + PERIODS) // (2 * PERIODS)) % levels


def restricted_windows(codes):
    """A known search window allows the lookup table to exclude outside candidates."""
    keys = list(map(tuple, codes))
    no_collision = 0
    prefix_mean = 0
    best_start, best_length = 0, 0
    for start in range(N):
        seen = set()
        for length, key in enumerate(keys[start:], 1):
            seen.add(key)
            if start == 0 and len(seen) == length:
                no_collision = length
            # Each distinct code contributes one expected hit over the window.
            if len(seen) >= THRESHOLD * length:
                if start == 0:
                    prefix_mean = length
                if length > best_length:
                    best_start, best_length = start, length
    return no_collision, prefix_mean, best_start, best_length


def precision_study():
    seconds = np.arange(N + 1)
    exact = seconds[:, None] % PERIODS
    save("addresses.csv", "t r3 r5 r7 decoded",
         ((t, *r, decoded) for t, r, decoded in zip(seconds, exact, decode(exact))))
    results, samples, restricted = [], [], []
    for levels in STEPS:
        codes = quantize(exact[:N], levels)
        restricted.append((levels, *restricted_windows(codes)))
        # Uniform tie breaking evaluated exactly, without favoring early times.
        lookup = {}
        for t, code in enumerate(codes):
            lookup.setdefault(tuple(code), []).append(t)
        sizes = np.array([len(lookup[tuple(code)]) for code in codes])
        repeats = [t != lookup[tuple(code)][0] for t, code in enumerate(codes)]
        p = 1 / sizes
        for t, code in enumerate(codes):
            samples.append((levels, t, *code, sizes[t], p[t], int(repeats[t])))
        results.append((levels, len(lookup), np.mean(repeats), np.mean(sizes > 1),
                        first(repeats), first(sizes > 1), p.mean(), *windows(p)))
    save("precision.csv",
         "levels distinct repeat_fraction ambiguous_fraction first_repeat_s "
         "first_ambiguous_s accuracy prefix95_n longest95_start_s longest95_n mean_prefix95_n",
         results)
    save("precision_by_time.csv", "levels t q3 q5 q7 candidates accuracy repeated", samples)
    save("known_window.csv",
         "levels unique_prefix_n mean_prefix95_n best_start_s best_mean95_n", restricted)


def origin_study():
    # Angles in 1/105 turns. Pairwise differences cancel any shared angular offset.
    phases = T[:, None] * (N // PERIODS) % N
    pairs = (phases[:, :2] - phases[:, 1:]) % N
    lookup = {tuple(pair): t for t, pair in enumerate(pairs)}
    shared_hits = 0
    for angle in T:
        shifted = (phases + angle) % N
        relative = (shifted[:, :2] - shifted[:, 1:]) % N
        shared_hits += sum(lookup[tuple(pair)] == t for t, pair in enumerate(relative))

    # A hidden time shift is different from a common angular rotation.
    # k is the hidden clock reading at external time zero.
    joint = np.zeros((N, N), dtype=int)
    interval_hits = 0
    for k in T:
        observed = (T + k)[:, None] % PERIODS
        joint[T, decode(observed)] += 1
        for start in T:
            delta = (observed[(start + T) % N] - observed[start]) % PERIODS
            interval_hits += np.count_nonzero(decode(delta) == T)
    # At each observed address, pick the most frequent possible external time.
    best_absolute = int(joint.max(axis=0).sum())
    save("origin.csv", "task correct total accuracy", [
        ("common_angle_elapsed", shared_hits, N**2, shared_hits / N**2),
        ("hidden_epoch_absolute", best_absolute, N**2, best_absolute / N**2),
        ("hidden_epoch_interval", interval_hits, N**3, interval_hits / N**3),
    ])


def noise_study():
    """Integrate independent uniform reading noise exactly over the angular bins."""
    rows = []
    for width in NOISE_DEG:
        probabilities = np.ones(N)
        for period in PERIODS:
            step = 360 / period
            offset = (T + period // 2) % period - period // 2
            left = np.maximum(-width, (offset - .5) * step)
            right = np.minimum(width, (offset + .5) * step)
            probabilities *= np.maximum(0, right - left) / (2 * width)
        # Each address sees the same error probabilities in cyclic order across 105 reads.
        # Its probability of never appearing equals the expected fraction of repeats.
        repeats = np.prod(1 - probabilities)
        p = probabilities[0]
        rows.append((width, p, repeats, 0 if p < 1 else "", N if p >= THRESHOLD else 0))
    save("read_noise.csv",
         "bound_deg accuracy expected_repeat_fraction first_possible_error_s longest95_n", rows)


def phase_gain(model):
    # Integral of the fractional frequency error, in seconds per unit amplitude.
    if model == "constant":
        return T
    if model == "linear":
        return T**2 / (2 * T[-1])
    raise ValueError(model)


def exact_probability(gain, bound):
    max_delay = gain * bound
    if max_delay.max() >= PERIODS.min() - 0.5:
        raise ValueError("A full wrap can restore the correct residue outside this range.")
    return (0.5 / np.maximum(0.5, max_delay)) ** 3


def trajectories(gain, errors):
    # Convert physical phases to the nearest nominal second in each channel.
    seconds = T[None, :, None] + gain[None, :, None] * errors[:, None, :]
    turns = (seconds / PERIODS) % 1
    residues = np.floor(turns * PERIODS + 0.5).astype(int) % PERIODS
    return decode(residues)


def drift_study():
    summary, by_time, by_seed = [], [], []
    for model in ("constant", "linear"):
        gain = phase_gain(model)
        for bound in BOUNDS:
            hits = np.zeros(N, dtype=np.int64)
            repeat_count = 0
            for seed in SEEDS:
                # Pair the standardized trajectories across all error strengths and models.
                rng = np.random.default_rng(seed)
                errors = rng.uniform(-1, 1, (TRIALS, 3)) * bound
                decoded = trajectories(gain, errors)
                counts = np.count_nonzero(decoded == T, axis=0)
                repeats = int(np.count_nonzero(np.diff(np.sort(decoded, axis=1), axis=1) == 0))
                by_seed.append((model, bound, seed, TRIALS, repeats, *counts))
                hits += counts
                repeat_count += repeats
            total = TRIALS * len(SEEDS)
            measured = hits / total
            expected = exact_probability(gain, bound)
            summary.append((model, bound, total, repeat_count / (total * N),
                            first(gain * bound > 0.5), first(hits < total),
                            expected.mean(), measured.mean(), *windows(expected),
                            windows(measured)[0]))
            for t in T:
                by_time.append((model, bound, t, hits[t], total, measured[t], expected[t]))
            print(f"{model} {bound:.2%}: mean={measured.mean():.4%}, n95={windows(expected)[0]}",
                  flush=True)
    save("drift.csv",
         "model bound trials repeat_fraction first_possible_error_s first_observed_error_s "
         "expected_accuracy accuracy prefix95_n longest95_start_s longest95_n mean_prefix95_n "
         "observed_prefix95_n", summary)
    save("drift_by_time.csv", "model bound t hits trials accuracy expected_accuracy", by_time)
    save("drift_by_seed.csv", "model bound seed trials repeats " +
         " ".join(f"hits_{t}" for t in T), by_seed)


def run():
    DATA.mkdir(exist_ok=True)
    precision_study()
    origin_study()
    noise_study()
    drift_study()
    params = {
        "periods_seconds": PERIODS.tolist(), "sampling_seconds": 1,
        "window_samples": N, "boundary_probe_s": N, "accuracy_threshold": THRESHOLD,
        "levels_per_channel": STEPS, "fractional_error_bounds": BOUNDS,
        "uniform_read_noise_bounds_deg": NOISE_DEG,
        "models": {"constant": "epsilon", "linear": "epsilon * t / 104"},
        "epsilon": "independent uniform [-bound, bound] per channel, fixed per trajectory",
        "seeds": SEEDS, "trials_per_seed": TRIALS, "rng": "PCG64",
        "python": platform.python_version(), "numpy": np.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (DATA / "parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
