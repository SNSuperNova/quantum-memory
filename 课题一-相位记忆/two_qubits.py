"""Small phase-reference control: qubit R is the reference, S is the signal."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "two_qubits.csv"
SHOTS = 20_000
SEED = 314159
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
QUARTER = np.diag([1, 1j])
FREE = np.kron(QUARTER, QUARTER)
PAUSE = np.kron(QUARTER, I)
OBS = {"XX": np.kron(X, X), "YX": np.kron(Y, X), "IX": np.kron(I, X)}


def projector(ket):
    return np.outer(ket, ket.conj())


def ensemble(preparation, shared):
    # For these states the four roots of unity integrate the phase average exactly.
    roots = (1, 1j, -1, -1j)
    pairs = [(r, r) for r in roots] if shared else list(product(roots, repeat=2))
    states = []
    for r, s in pairs:
        if preparation == "product":
            ket = np.kron([1, r], [1, s]) / 2
        else:
            ket = np.array([0, s, r, 0]) / np.sqrt(2)
        states.append(projector(ket))
    return np.mean(states, axis=0)


def operations(rho):
    free = FREE @ rho @ FREE.conj().T
    # Z measurement on S with the result discarded removes coherences between S=0 and S=1.
    same_s = np.equal.outer([0, 1, 0, 1], [0, 1, 0, 1])
    ref = np.trace(free.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    return {
        "free": free,
        "pause_S": PAUSE @ rho @ PAUSE.conj().T,
        "measure_Z_S": free * same_s,
        "reset_S_plus": np.kron(ref, projector(np.array([1, 1]) / np.sqrt(2))),
    }


def run():
    rng = np.random.default_rng(SEED)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["preparation", "phase", "operation", "observable", "seed",
                         "shots", "plus_count", "sample_mean", "exact_mean"])
        for prep, phase in product(("product", "bell"), ("independent", "shared")):
            rho = ensemble(prep, phase == "shared")
            for name, state in operations(rho).items():
                for label, obs in OBS.items():
                    mean = np.trace(state @ obs).real
                    p = np.clip((1 + mean) / 2, 0, 1)
                    plus = rng.binomial(SHOTS, p)
                    writer.writerow([prep, phase, name, label, SEED, SHOTS, plus,
                                     round(2 * plus / SHOTS - 1, 6), round(mean, 12)])
    print(OUT)


if __name__ == "__main__":
    run()
