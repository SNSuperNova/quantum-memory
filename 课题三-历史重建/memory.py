"""Finite phase memory. Writers consume inputs; readers only see the final residues."""
from pathlib import Path
import csv
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (3611, 3612, 3613, 3614, 3615)
CYCLE = 105
LENGTH = 315
MOD = 17
WIDTH = 16
WALSH = np.ones((1, 1), dtype=np.int16)
while len(WALSH) < WIDTH:
    WALSH = np.block([[WALSH, WALSH], [WALSH, -WALSH]])
INV = pow(WIDTH, -1, MOD)


def save(name, rows):
    DATA.mkdir(exist_ok=True)
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(k, n):
    if n == 0:
        return {"rate": "", "lo": "", "hi": ""}
    z = 1.95996398454
    p = k / n
    center = (k + z*z/2) / (n + z*z)
    half = z * np.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return {"rate": p, "lo": max(0., center-half), "hi": min(1., center+half)}


def paired(a, b):
    diff = a.astype(float) - b
    margin = 1.95996398454 * diff.std(ddof=1) / np.sqrt(len(diff))
    center = diff.mean()
    return dict(gain=center, lo=center-margin, hi=center+margin,
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))


def write(bits, address, slots):
    """Each incoming bit rotates 16 phases by one signed step, modulo 17."""
    n, ticks, fields = bits.shape
    state = np.zeros((n, slots // WIDTH, fields, WIDTH), np.int16)
    for t in range(ticks):
        block, code = divmod(int(address[t]), WIDTH)
        turn = 2 * bits[:, t, :, None].astype(np.int16) - 1
        state[:, block] += turn * WALSH[code]
    # Modular addition commutes with reduction. No intermediate state is retained.
    return (state % MOD).astype(np.uint8)


def read(state):
    """Demodulate each address. For at most 8 writes, the signed sum is exact."""
    sums = (state.astype(np.int16) @ WALSH.T * INV + 8) % MOD - 8
    values = (sums > 0).transpose(0, 1, 3, 2)
    return values.reshape(len(state), -1, state.shape[2]).astype(np.int8)


def clock_address(t):
    return (70 * (t % 3) + 21 * (t % 5) + 15 * (t % 7)) % CYCLE


def event_state(categories, details, with_round):
    # Each round occupies seven blocks of 16 codes, with seven unused codes.
    t = np.arange(LENGTH)
    address = clock_address(t)
    if with_round:
        address += 112 * (t // CYCLE)
    category_bits = (categories[:, :, None] >> np.arange(4)) & 1
    fields = np.concatenate((category_bits, details[:, :, None]), axis=2)
    return write(fields, address, 336 if with_round else 112)


def read_events(state):
    """Expand only the final state, including aliasing if all rounds use one bank."""
    decoded = read(state).reshape(len(state), -1, 112, 5)
    codes = decoded[:, :, :CYCLE].reshape(len(state), -1, 5)
    if codes.shape[1] == CYCLE:
        codes = np.tile(codes, (1, 3, 1))
    categories = (codes[:, :, :4] @ np.array([1, 2, 4, 8], np.int8))
    return categories, codes[:, :, 4]
