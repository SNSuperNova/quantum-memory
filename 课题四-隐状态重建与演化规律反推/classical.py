"""Three small, fully specified synthetic black boxes."""
import numpy as np

from common import CHAOS_BITS, CHAOS_N, HORIZON, LIMIT, PREFIXES, save, stream


def toy_sequences():
    """Exactly 1024 possible starting positions on a toy modular clock."""
    x = np.arange(1024)
    states = []
    for _ in range(128):
        states.append(x)
        x = (109*x + 77) % 1024
    return np.column_stack(states)


def clock_study():
    states = toy_sequences()
    summary = []
    for channel, observed in (("high", states // 512), ("low", states % 2)):
        for k in PREFIXES:
            # Partition the finite toy world by equality of the observed prefixes.
            _, first, labels, sizes = np.unique(observed[:, :k], axis=0, return_index=True,
                                                return_inverse=True, return_counts=True)
            candidates = sizes[labels]
            guess = observed[first[labels], k:k+16]
            correct = guess == observed[:, k:k+16]
            summary.append(dict(channel=channel, seen=k, addresses=len(sizes),
                                mean_candidates=candidates.mean(), largest=candidates.max(),
                                unique=int((candidates == 1).sum()), recovered=len(first),
                                next_bit_accuracy=correct.mean(),
                                next_block_accuracy=correct.all(axis=1).mean()))
    save("clock", summary)


def chaos_study():
    # Odd numerators make the finite binary simulation exact throughout the test horizon.
    start = 2 * stream(5).integers(0, 2**51, size=CHAOS_N) + 1
    t = np.arange(4 + HORIZON)
    real = ((start[:, None] << t) & (2**52-1)) / 2**52
    summary, curves, traces = [], [], []
    for bits in CHAOS_BITS:
        readings = np.floor(real[:, :4] * 2**bits).astype(int)
        # Each subsequent reading supplies one new least significant bit.
        code = readings[:, 0].copy()
        for word in readings[:, 1:].T:
            code = 2*code + word % 2
        width = 2.**(-bits-3)
        estimate = (code + .5) * width
        prediction = (estimate[:, None] * 2.**t[4:]) % 1
        distances = np.abs((prediction - real[:, 4:] + .5) % 1 - .5)
        failed = distances > LIMIT
        first = np.where(failed.any(axis=1), failed.argmax(axis=1)+1, HORIZON+1)
        summary.append(dict(bits=bits, width=width, trials=CHAOS_N,
                            first_earliest=first.min(), first_p10=np.quantile(first,.1),
                            first_median=np.median(first), first_p90=np.quantile(first,.9),
                            censored=(first > HORIZON).sum()))
        for step in range(1, HORIZON+1):
            curves.append(dict(bits=bits, step=step, still_within=(first > step).sum(),
                               median_error=np.median(distances[:, step-1])))
        for i, word in enumerate(readings):
            traces.append(dict(bits=bits, trial=i, y0=word[0], y1=word[1], y2=word[2], y3=word[3],
                               numerator=start[i], interval_index=code[i], first_error=first[i]))
    save("chaos", summary)
    save("chaos_steps", curves)
    save("chaos_trials", traces)


def wave(f, phi, t):
    return np.cos(2*np.pi*f*t + phi)


def fit_wave(t, y, f):
    theta = 2*np.pi*f*t
    design = np.column_stack([np.cos(theta), -np.sin(theta)])
    a, b = np.linalg.lstsq(design, y, rcond=None)[0]
    return np.arctan2(b, a)


def oscillator_study():
    truth_f, truth_phi = 1.25, np.pi/6
    rows, probes = [], []
    for hz in (4, 8, 16):
        t = np.arange(32)/hz
        y = wave(truth_f, truth_phi, t)
        candidates = []
        for f in np.arange(1, 32)/4:
            phi = fit_wave(t[:16], y[:16], f)
            errors = np.abs(wave(f, phi, t) - y)
            match = errors[:16].max() < 1e-10
            rows.append(dict(hz=hz, f=f, phi=phi, train_max=errors[:16].max(),
                             test_max=errors[16:].max(), match=int(match)))
            if match:
                candidates.append((f, phi))
        if hz == 4:
            # Pick a new measurement using only the competing predictions.
            grid = np.arange(1, 32)/128
            predictions = np.column_stack([wave(f, phi, grid) for f, phi in candidates])
            separation = np.diff(np.sort(predictions, axis=1), axis=1).min(axis=1)
            best = np.argmax(separation.round(12))
            for i, when in enumerate(grid):
                for j, (f, phi) in enumerate(candidates):
                    probes.append(dict(t=when, f=f, phi=phi, prediction=predictions[i,j],
                                       gap=separation[i], chosen=int(i == best),
                                       observed=wave(truth_f, truth_phi, when) if i == best else ""))
    save("oscillators", rows)
    save("probes", probes)


if __name__ == "__main__":
    clock_study()
    chaos_study()
    oscillator_study()
