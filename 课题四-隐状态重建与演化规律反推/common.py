"""Shared experiment settings. All generator streams are local to a task."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 20261213
ROUNDS = 200
BUDGETS = (16, 64, 256, 1024)
THRESHOLD = .5
SHOTS = 256
STEPS = 32
CHAOS_BITS = (4, 8, 12, 16, 20, 24)
CHAOS_N = 4096
HORIZON = 36
LIMIT = .1
PREFIXES = tuple(range(1, 21)) + (24, 32)


def stream(*key):
    return np.random.Generator(np.random.PCG64([SEED, *key]))


def save(name, rows):
    DATA.mkdir(exist_ok=True)
    with (DATA / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def angle_error(estimate, truth):
    return np.degrees(np.abs((estimate - truth + np.pi) % (2*np.pi) - np.pi))
