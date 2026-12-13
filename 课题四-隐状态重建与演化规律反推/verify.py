"""Check conclusions against counts, exact binary dynamics and held-out predictions."""
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
import hashlib
import json
import math

import numpy as np

from common import (DATA, ROOT, BUDGETS, CHAOS_BITS, CHAOS_N, HORIZON, PREFIXES,
                    ROUNDS, SHOTS, STEPS, read, stream)


def table(name):
    return read(DATA / (name + ".csv"))


def check_phase():
    raw, stats = table("phase_trials"), table("phase_summary")
    assert len(raw) == len(BUDGETS)*4*ROUNDS and len(stats) == 2*len(BUDGETS)
    for stat in stats:
        n, basis = int(stat["budget"]), stat["basis"]
        half = n//2
        positive = [0, 0]
        errors = []
        for fixed in (0, 1):
            subset = [r for r in raw if int(r["budget"]) == n and r["basis"] == basis
                      and int(r["fixed"]) == fixed]
            assert [int(r["trial"]) for r in subset] == list(range(ROUNDS))
            for row in subset:
                a, b = int(row["plus_a"]), int(row["plus_b"])
                assert 0 <= a <= half and 0 <= b <= half
                x, y = 2*a-half, 2*b-half
                pred = 4*(x*x+y*y) > half*half
                assert pred == int(row["predicted_fixed"])
                positive[fixed] += pred
                if basis == "XY" and fixed:
                    diff = math.atan2(y, x) - float(row["true_phi"])
                    err = abs(math.degrees(math.remainder(diff, 2*math.pi)))
                    assert np.isclose(err, float(row["error_deg"]))
                    errors.append(err)
        fp, tp = positive
        assert (fp, tp) == (int(stat["false_positive"]), int(stat["true_positive"]))
        assert float(stat["accuracy"]) == (tp+ROUNDS-fp)/(2*ROUNDS)
        assert float(stat["false_positive_rate"]) == fp/ROUNDS
        if errors:
            assert np.isclose(np.median(errors), float(stat["median_deg"]))
            assert np.isclose(np.quantile(errors, .9), float(stat["p90_deg"]))
        # Independent integer binomial sum, including the strict threshold.
        weights = [math.comb(half, i) for i in range(half+1)]
        d = [(2*i-half)**2 for i in range(half+1)]
        num = sum(weights[i]*sum(w for w,v in zip(weights,d) if 4*(u+v)>half**2)
                  for i,u in enumerate(d))
        assert math.isclose(num / 2**n, float(stat["exact_fpr"]), rel_tol=1e-12)
    print("All classification counts, circular errors and exact false alarms verified.")


def check_forecasts():
    observations = defaultdict(list)
    for r in table("evolution_observations"):
        assert int(r["train"]) == (int(r["t"]) < STEPS//2)
        observations[r["scenario"], r["trial"]].append([int(r["plus_x"]), int(r["plus_y"])])
    assert len(observations) == 2*ROUNDS
    fitted = table("evolution_fits")
    t = np.arange(STEPS)
    split = STEPS//2
    for key, group in groupby(fitted, lambda r:(r["scenario"], r["trial"])):
        rows = list(group)
        obs = np.array(observations[key])/SHOTS
        z = (2*obs[:, 0]-1) + 1j*(2*obs[:, 1]-1)
        angles = np.unwrap(np.angle(z[:split]))
        for row in rows:
            degree = int(row["degree"])
            # Polynomial fit uses training times only, independently of the experiment solver.
            coef = np.polyfit(t[:split], angles, degree)
            estimated = np.polyval(coef, t)
            assert np.allclose(coef[::-1], [float(row["phi_hat"]), float(row["omega_hat"]),
                                            .5*float(row["alpha_hat"])][:degree+1])
            rss = np.sum((estimated[:split]-angles)**2)
            assert np.isclose(float(row["bic"]), split*math.log(rss/split)+(degree+1)*math.log(split))
            actual = float(row["phi"])+float(row["omega"])*t+float(row["alpha"])*t*t/2
            for name, target in [("test",z), ("truth",np.exp(1j*actual))]:
                err = np.abs((np.exp(1j*estimated)-target)[split:])**2
                assert np.isclose(err.mean()/8, float(row[name+"_mse"]))
        assert rows[2]["degree"] == min(rows[:2], key=lambda r:float(r["bic"]))["degree"]
    for summary in table("evolution_summary"):
        group = [r for r in fitted if r["scenario"] == summary["scenario"] and
                 r["model"] == summary["model"]]
        assert len(group) == ROUNDS
        assert sum(int(r["degree"])==1 for r in group) == int(summary["linear_count"])
        for field in ("train", "test", "truth", "null"):
            assert np.isclose(np.mean([float(r[field+"_mse"]) for r in group]),
                              float(summary[field+"_rmse"])**2)
        for field in ("omega_error", "alpha_error", "phi_error_deg"):
            assert np.isclose(np.median([float(r[field]) for r in group]),
                              float(summary[field+"_median"]))
    print("Refitted the 400 trajectories using their first halves; verified held-out RMSE.")


def check_clock():
    paths = []
    for start in range(1024):
        path = [start]
        for _ in range(127):
            path.append((109*path[-1]+77)%1024)
        paths.append(path)
    states = np.array(paths)
    records = table("clock")
    assert len(records) == 2*len(PREFIXES)
    for r in records:
        k = int(r["seen"])
        series = states//512 if r["channel"]=="high" else states%2
        groups = defaultdict(list)
        for i, row in enumerate(series):
            groups[bytes(row[:k].tolist())].append(i)
        assert len(groups) == int(r["addresses"]) == int(r["recovered"])
        assert sum(len(g)==1 for g in groups.values()) == int(r["unique"])
        assert max(map(len,groups.values())) == int(r["largest"])
        assert sum(len(g)**2 for g in groups.values())/1024 == float(r["mean_candidates"])
        matches = [series[i,k:k+16] == series[g[0],k:k+16] for g in groups.values() for i in g]
        assert np.mean(matches) == float(r["next_bit_accuracy"])
        assert np.all(matches,axis=1).mean() == float(r["next_block_accuracy"])
    return states//512


def check_histories(series):
    # The invertible Walsh transform has equal outputs iff the signed bucket sums match.
    independent = stream(6).integers(2, size=(8192,128), dtype=np.int8)
    for row in table("history"):
        data = independent if row["source"] == "independent" else series
        prefix = row["task"] == "prefix16"
        def keys(arr):
            return arr[:, :16] if prefix else arr.reshape(-1,8,16).sum(axis=1)
        match = defaultdict(list)
        for i, key in enumerate(keys(series)):
            match[tuple(key)].append(i)
        groups = [match.get(tuple(k), []) for k in keys(data)]
        assert sum(bool(g) for g in groups) == int(row["compatible"])
        assert sum(len(g) == 1 for g in groups) == int(row["unique"])
        width = 112 if prefix else 128
        truth = data[:, -width:]
        plain = np.zeros_like(truth) if prefix else np.tile(keys(data)>4, (1,8))
        assert np.mean(plain == truth) == float(row["plain_bit_accuracy"])
        assert (plain == truth).all(axis=1).sum() == int(row["plain_exact"])
        predictions = np.array([series[g[0],-width:] if g else np.zeros(width) for g in groups])
        assert np.mean(predictions == truth) == float(row["replay_bit_zero_fallback"])
        assert sum(bool(g) and np.array_equal(x,y) for g,x,y in zip(groups,predictions,truth)) == int(row["replay_exact"])
    print("Toy states, held-out clock and memory replay controls verified.")


def check_order_loss():
    from history import final_state, phase_memory
    memory = phase_memory()
    # Move the only 1 from the first write to the second write at address 0.
    inputs = np.zeros((2, 128), dtype=np.int8)
    inputs[0, 0] = inputs[1, 16] = 1
    early = final_state(memory, inputs[:, :16])
    full = final_state(memory, inputs)
    assert not np.array_equal(early[0], early[1])
    assert np.array_equal(full[0], full[1])
    # Eight writes yield nine possible signed sums at each of 16 addresses.
    assert np.array_equal(memory.WALSH @ memory.WALSH.T, 16*np.eye(16))
    assert len({(2*k-8) % memory.MOD for k in range(9)}) == 9
    assert math.gcd(16, memory.MOD) == 1
    optimal_bits = sum(math.comb(8, k)*max(k, 8-k) for k in range(9)) / (8*2**8)
    print(f"Order-loss example verified. Fair-input optimal bit accuracy: {optimal_bits:.8f}, "
          f"exact sequence recovery at most {9**16/2**128:.6g}.")


def check_chaos():
    # Reconstruct the binary intervals and advance both paths with integer arithmetic.
    trials = table("chaos_trials")
    for summary, bits in zip(table("chaos"), CHAOS_BITS, strict=True):
        assert int(summary["bits"]) == bits
        rows = [r for r in trials if int(r["bits"])==bits]
        assert len(rows) == CHAOS_N
        true = np.array([int(r["numerator"]) for r in rows])
        idx = np.array([int(r["interval_index"]) for r in rows])
        width = 2**(52-bits-3)
        assert np.all(true//width == idx)
        modulus = 2**52
        for j in range(4):
            assert np.array_equal(true//2**(52-bits), [int(r[f"y{j}"]) for r in rows])
            true = (2*true)%modulus
        predicted = ((idx*width + width//2)*16) % modulus
        first = np.full(CHAOS_N, HORIZON+1)
        for j in range(1, HORIZON+1):
            delta = np.abs(predicted-true)
            crossed = 10*np.minimum(delta, modulus-delta) > modulus
            first[crossed] = np.minimum(j, first[crossed])
            predicted, true = 2*predicted%modulus, 2*true%modulus
        assert np.array_equal(first,[int(r["first_error"]) for r in rows])
        assert np.median(first) == float(summary["first_median"])
        assert Fraction(width,modulus) == float(summary["width"])
        assert first.min() == bits-2
    print("All 24576 chaotic trajectories checked using integer iteration.")


def check_aliases():
    candidates = table("oscillators")
    for hz in [4,8,16]:
        t = np.arange(32)/hz
        truth = np.cos(2*np.pi*1.25*t+np.pi/6)
        for row in [r for r in candidates if int(r["hz"]) == hz]:
            freq = float(row["f"])
            expected = (freq % hz) in (1.25, hz-1.25)
            assert int(row["match"]) == expected
            phase = float(row["phi"])
            assert np.allclose(np.cos(2*np.pi*freq*t+phase),truth,atol=1e-10,rtol=0) == expected
    probes = table("probes")
    chosen = [r for r in probes if int(r["chosen"])]
    assert len(chosen) == 4
    gaps = []
    for j in range(1,32):
        values = sorted(float(r["prediction"]) for r in probes if float(r["t"]) == j/128)
        gaps.append(min(np.diff(values)))
    assert np.isclose(max(gaps),float(chosen[0]["gap"]))
    assert np.isclose(min(np.diff(sorted(float(r["prediction"]) for r in chosen))),max(gaps))
    assert [float(r["f"]) for r in chosen if np.isclose(float(r["observed"]),float(r["prediction"]))] == [1.25]
    print("All frequency aliases and the best additional probe verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    info = json.loads((DATA/"parameters.json").read_text(encoding="utf-8"))
    for path, digest in info["sha256"].items():
        assert hashlib.sha256((ROOT.parent/path).read_bytes()).hexdigest() == digest
    check_phase()
    check_forecasts()
    check_histories(check_clock())
    check_order_loss()
    check_chaos()
    check_aliases()
