"""Independent preparations of equatorial qubits. Sampling uses the Born probabilities."""
from math import comb

import numpy as np

from common import BUDGETS, ROUNDS, SHOTS, STEPS, THRESHOLD, angle_error, save, stream


def discriminate(counts, half):
    axes = 2 * counts / half - 1
    radius = np.hypot(axes[:, 0], axes[:, 1])
    angle = np.arctan2(axes[:, 1], axes[:, 0])
    return radius > THRESHOLD, radius, angle


def false_alarm(half):
    # A fresh uniform phase per shot gives fair, independent binary counts.
    probability = np.array([comb(half, k) / 2**half for k in range(half + 1)])
    square = (2 * np.arange(half + 1) / half - 1)**2
    outside = np.add.outer(square, square) > THRESHOLD**2
    return np.outer(probability, probability)[outside].sum()


def phase_experiment():
    trials, results = [], []
    for n in BUDGETS:
        half = n // 2
        for basis in ("ZZ", "XY"):
            counts_by_group = []
            for fixed in (True, False):
                # The reader sees only two counts. ZZ uses the same split and test as XY.
                phi = stream(1, n, int(fixed)).uniform(
                    0, 2*np.pi, (ROUNDS, 1 if fixed else n))
                rng = stream(2, n, int(fixed), int(basis == "XY"))
                if basis == "ZZ":
                    counts = rng.binomial(half, .5, (ROUNDS, 2))
                else:
                    angles = np.broadcast_to(phi, (ROUNDS, n))
                    expectations = np.column_stack((np.cos(angles[:, :half]),
                                                    np.sin(angles[:, half:])))
                    plus = rng.random(expectations.shape) < (1 + expectations) / 2
                    counts = plus.reshape(ROUNDS, 2, half).sum(axis=2)
                pred, radius, estimate = discriminate(counts, half)
                counts_by_group.append(int(pred.sum()))
                if fixed and basis == "XY":
                    # If both sample means vanish, atan2(0,0) conventionally returns 0.
                    errors = angle_error(estimate, phi[:, 0])
                    stats = dict(median_deg=np.median(errors), p90_deg=np.quantile(errors, .9),
                                 zero_radius=int((radius == 0).sum()))
                elif fixed:
                    stats = dict(median_deg="", p90_deg="", zero_radius="")
                for j in range(ROUNDS):
                    report_angle = fixed and basis == "XY"
                    trials.append(dict(budget=n, basis=basis, fixed=int(fixed), trial=j,
                                       plus_a=counts[j, 0], plus_b=counts[j, 1],
                                       radius=radius[j], predicted_fixed=int(pred[j]),
                                       true_phi=phi[j, 0] if fixed else "",
                                       estimate=estimate[j] if report_angle else "",
                                       error_deg=errors[j] if report_angle else ""))
            tp, fp = counts_by_group
            results.append(dict(budget=n, basis=basis, rounds_per_group=ROUNDS,
                                true_positive=tp, false_positive=fp,
                                accuracy=(tp + ROUNDS - fp) / (2*ROUNDS),
                                false_positive_rate=fp / ROUNDS, exact_fpr=false_alarm(half),
                                **stats))
    save("phase_trials", trials)
    save("phase_summary", results)


def probabilities(theta):
    return (1 + np.stack([np.cos(theta), np.sin(theta)], axis=-1)) / 2


def fit(counts, degree):
    # Only training observations enter unwrapping, least squares and model selection.
    t = np.arange(len(counts))
    xy = 2*counts / SHOTS - 1
    angle = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    design = np.column_stack([np.ones_like(t), t, .5*t*t])[:, :degree+1]
    coef = np.linalg.lstsq(design, angle, rcond=None)[0]
    rss = np.sum((design @ coef - angle)**2)
    bic = len(t) * np.log(max(rss / len(t), 1e-30)) + len(coef) * np.log(len(t))
    return np.pad(coef, (0, 3-len(coef))), bic


def dynamics():
    records, fits, summary = [], [], []
    t = np.arange(STEPS)
    split = STEPS // 2
    design = np.column_stack([np.ones(STEPS), t, .5*t*t])
    truth = stream(3)
    start = truth.uniform(-np.pi, np.pi, ROUNDS)
    velocity = truth.uniform(.25, .65, ROUNDS)
    acceleration = truth.choice([-1, 1], ROUNDS) * .012
    for drift in (False, True):
        rng = stream(4, int(drift))
        scenario = "drift" if drift else "constant"
        for j in range(ROUNDS):
            actual = [start[j], velocity[j], acceleration[j] if drift else 0.]
            p = probabilities(design @ actual)
            counts = rng.binomial(SHOTS, p)
            for i in t:
                records.append(dict(scenario=scenario, trial=j, t=i, train=int(i < split),
                                    plus_x=counts[i, 0], plus_y=counts[i, 1]))
            candidates = [fit(counts[:split], degree) for degree in (1, 2)]
            selected = int(candidates[1][1] < candidates[0][1])
            for model, index in (("linear", 0), ("quadratic", 1), ("selected", selected)):
                coef, bic = candidates[index]
                predicted = probabilities(design @ coef)
                residual = predicted - counts / SHOTS
                fits.append(dict(scenario=scenario, trial=j, model=model, degree=index+1,
                                 phi=actual[0], omega=actual[1], alpha=actual[2],
                                 phi_hat=coef[0], omega_hat=coef[1], alpha_hat=coef[2],
                                 phi_error_deg=angle_error(coef[0], actual[0]),
                                 omega_error=abs(coef[1]-actual[1]),
                                 alpha_error=abs(coef[2]-actual[2]), bic=bic,
                                 train_mse=np.mean(residual[:split]**2),
                                 test_mse=np.mean(residual[split:]**2),
                                 truth_mse=np.mean((predicted[split:] - p[split:])**2),
                                 null_mse=np.mean((.5 - counts[split:]/SHOTS)**2)))
        for model in ("linear", "quadratic", "selected"):
            group = [r for r in fits if r["model"] == model and r["scenario"] == scenario]
            row = dict(scenario=scenario, model=model, trials=len(group),
                       linear_count=sum(r["degree"] == 1 for r in group))
            for field in ("phi_error_deg", "omega_error", "alpha_error"):
                row[field + "_median"] = np.median([r[field] for r in group])
            for field in ("train", "test", "truth", "null"):
                row[field + "_rmse"] = np.sqrt(np.mean([r[field+"_mse"] for r in group]))
            summary.append(row)
    save("evolution_observations", records)
    save("evolution_fits", fits)
    save("evolution_summary", summary)


if __name__ == "__main__":
    phase_experiment()
    dynamics()
