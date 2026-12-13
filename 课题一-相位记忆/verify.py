"""Exact four-phase enumeration and independent checks on saved results."""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import two_qubits as q

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_all_delays():
    # One base-4 digit per unit. Enumerate every possible initial vector once.
    weights = 4 ** np.arange(8)
    codes = np.arange(4**8)
    initial = (codes[:, None] // weights) % 4
    triples = list(combinations(range(8), 3))
    for triple in triples:
        advance = np.ones(8, dtype=int)
        advance[list(triple)] = 0
        final = ((initial + advance) % 4) @ weights
        assert (np.bincount(final, minlength=len(codes)) == 1).all()
    print(f"Uniform final states for every triple: {len(triples) * len(codes):,} cases.")


def read(name):
    with (DATA / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def check_tables():
    p = json.loads((DATA / "parameters.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT / "experiment.py").read_bytes()).hexdigest() == p["source_sha256"]
    counts = {}
    for row in read("by_seed.csv"):
        key = tuple(row[k] for k in ("stage", "cycles", "frequency_sd_fraction",
                                      "phase_sd_deg_sqrt_cycle", "group"))
        seed = int(row["seed"])
        assert seed not in counts.setdefault(key, {})
        counts[key][seed] = (int(row["trials"]), int(row["hits"]))

    table = read("accuracy.csv")
    cells = 1 + len(p["wait_cycles"]) * (1 + len(p["frequency_sd_fraction"])
                                          + len(p["phase_sd_deg_sqrt_cycle"]))
    assert len(table) == len(counts) == 5 * cells
    for row in table:
        key = tuple(row[k] for k in ("stage", "cycles", "frequency_sd_fraction",
                                      "phase_sd_deg_sqrt_cycle", "group"))
        sample = counts.pop(key)
        assert set(sample) == set(p["seeds"])
        n, k = np.sum(list(sample.values()), axis=0)
        assert (n, k) == (int(row["trials"]), int(row["hits"]))
        assert 0 <= k <= n and k / n == float(row["accuracy"])
        if key[2:4] == ("0", "0") and key[4] in ("B", "C", "A+"):
            assert n == k
    assert [r["hits"] for r in table if r["group"] == "B"] == [
        r["hits"] for r in table if r["group"] == "A+"]
    print(f"Verified {len(table)} pooled rows against per-seed counts.")


def check_quantum():
    rows = read("two_qubits.csv")
    assert len(rows) == 48
    for prep in ("product", "bell"):
        for phase in ("shared", "independent"):
            shared = phase == "shared"
            states = q.operations(q.ensemble(prep, shared))
            if not shared:
                assert np.allclose(states["free"], states["pause_S"])
            visibility = (1 if prep == "bell" else 0.5) * shared
            for op, rho in states.items():
                assert np.allclose(rho, rho.conj().T)
                assert np.isclose(np.trace(rho), 1)
                assert np.linalg.eigvalsh(rho).min() > -1e-12
                expected = {"XX": visibility * (op == "free"),
                            "YX": visibility * (op == "pause_S"),
                            "IX": float(op == "reset_S_plus")}
                subset = [r for r in rows if (r["preparation"], r["phase"], r["operation"])
                          == (prep, phase, op)]
                assert {r["observable"] for r in subset} == set(expected)
                for row in subset:
                    label = row["observable"]
                    assert np.isclose(np.trace(rho @ q.OBS[label]), expected[label])
                    assert np.isclose(float(row["exact_mean"]), expected[label])
                    measured = 2 * int(row["plus_count"]) / int(row["shots"]) - 1
                    assert np.isclose(measured, float(row["sample_mean"]))
    print("Verified all 16 density matrices and 48 observable means.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    check_all_delays()
    check_tables()
    check_quantum()
