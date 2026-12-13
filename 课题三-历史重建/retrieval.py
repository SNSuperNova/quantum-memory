"""3B/3C event generation, readout, and evaluation. One query per independent sequence."""
from dataclasses import dataclass
import numpy as np
from memory import SEEDS, LENGTH, CYCLE, event_state, interval, read_events

PER_SEED = 1600
MISSING = -1
OFFSETS = (0, 1, 2, 4, 8, 16, 32, 52, 53, 105)
RADII = (0, 1, 2, 4, 8, 16, 32, 64, 105)
MODES = ("none", "before", "after", "unordered", "ordered", "swapped", "blind")


def generate(seed):
    events, hidden, query, masks = [np.random.default_rng(r) for r in
                                   np.random.SeedSequence([seed, 315]).spawn(4)]
    n = PER_SEED
    cat = events.integers(16, size=(n, LENGTH), dtype=np.int8)
    detail = hidden.integers(2, size=cat.shape, dtype=np.int8)
    mirror = np.zeros_like(cat, dtype=bool)
    # Per round, three reversed triplet pairs and one exact repeat. Another
    # four central categories recur across rounds. Hidden bits are never copied.
    for cycle in range(3):
        for block in range(4):
            start = cycle * CYCLE + 24 * block
            a = cat[:, start:start+3]
            if block < 3:
                a[:, 2] = (a[:, 0] + events.integers(1, 16, size=n)) % 16
                mirror[:, [start+1, start+9]] = True
            cat[:, start+8:start+11] = a[:, ::-1] if block < 3 else a
            cat[:, start+13] = cat[:, 24 * block + 13]
    rows = np.arange(n)
    ix = (np.arange(LENGTH) + events.integers(LENGTH, size=(n, 1))) % LENGTH
    cat = cat[rows[:, None], ix]
    mirror = mirror[rows[:, None], ix]
    target = query.integers(LENGTH, size=n)
    sign = query.permutation(np.tile([-1, 1], n // 2))
    return (cat, detail, target, sign, mirror[rows, target],
            masks.random((n, 2)), masks.integers(1, 16, size=(n, 2)))


def bank_readouts(categories, details):
    outputs = {}
    for bank, with_round in (("folded", False), ("rounds", True)):
        state = event_state(categories, details, with_round)
        # This transient projection is a cache of the final state's readout.
        # No source events, targets or intermediate snapshots enter read_events.
        outputs[bank] = read_events(state)
    return outputs


def make_hints(categories, targets, randoms, alternatives, level=0, damage="mask"):
    n = len(targets)
    neighbors = targets[:, None] + [-1, 1]
    valid = (neighbors >= 0) & (neighbors < LENGTH)
    hints = categories[np.arange(n)[:, None], neighbors.clip(0, LENGTH-1)].copy()
    altered = randoms < level
    if damage == "mask":
        valid &= ~altered
    elif damage == "replace":
        hints = np.where(altered, (hints + alternatives) % 16, hints)
    else:
        raise ValueError(damage)
    return np.where(valid, hints, MISSING).astype(np.int8)


@dataclass
class Result:
    first: np.ndarray
    top: np.ndarray
    guess: np.ndarray
    ties: np.ndarray
    candidates: np.ndarray
    reads: np.ndarray


def retrieve(cache, approximate, category, hints, radius, mode, *, matched_budget=True):
    """Access only decoded final-state features and the supplied cues."""
    # Stable sorting will resolve score ties by distance, then earlier time.
    steps = np.arange(1, radius+1, dtype=np.int16)
    offsets = np.r_[0, np.column_stack((-steps, steps)).ravel()]
    slots = approximate[:, None].astype(np.int16) + offsets
    valid = (slots >= 0) & (slots < LENGTH)
    counts = valid.sum(axis=1)
    n = len(approximate)
    rows = np.arange(n)[:, None]
    index = slots.clip(0, LENGTH - 1)
    if mode == "blind":
        scores = np.zeros_like(slots, dtype=np.int8)
        reads = np.zeros(n, dtype=int)
    else:
        cats, details = cache
        center = cats[rows, index]
        reads = counts
        if matched_budget or mode != "none":
            # In paired 3C controls read the same halo even if its order is ignored.
            left = cats[rows, (index-1).clip(0)]
            right = cats[rows, (index+1).clip(max=LENGTH-1)]
            left[index == 0] = -2
            right[index == LENGTH-1] = -2
            lo = np.maximum(0, approximate-radius)
            hi = np.minimum(LENGTH-1, approximate+radius)
            reads = np.where(counts, counts + (lo > 0).astype(int) + (hi < LENGTH-1), 0)
        scores = 3 * (center == category[:, None]).astype(np.int8)
        if mode != "none":
            pre, post = hints[:, 0:1], hints[:, 1:2]
            if mode == "before":
                post = MISSING
            if mode == "after":
                pre = MISSING
            if mode == "swapped":
                pre, post = post, pre
            direct = (left == pre).astype(np.int8) + (right == post)
            if mode == "unordered":
                reverse = (right == pre).astype(np.int8) + (left == post)
                direct = np.maximum(direct, reverse)
            scores += direct
    scores[~valid] = -1
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    top = np.where(valid[rows, rank], slots[rows, rank], -1)
    first = top[:, 0]
    ties = ((scores == scores[rows, rank[:, :1]]) & valid).sum(axis=1)
    guess = np.zeros(n, dtype=np.int8)
    if mode != "blind":
        guess = np.where(first >= 0, details[np.arange(n), first.clip(0)], 0)
    return Result(first, top, guess, ties, counts, reads)


def evaluate(result, targets, approximate, radius, categories, truth):
    n = len(targets)
    rows = np.arange(n)
    chosen = result.first
    answered = chosen >= 0
    delta = np.where(answered, np.abs(chosen - targets), LENGTH)
    same = answered & (categories[rows, chosen.clip(0)] == categories[rows, targets])
    return {
        "edge": (approximate < radius) | (approximate + radius >= LENGTH),
        "covered": np.abs(approximate-targets) <= radius,
        "answered": answered, "candidates": result.candidates, "reads": result.reads,
        "ties": result.ties, "ambiguous": result.ties > 1,
        "top3": (result.top == targets[:, None]).any(axis=1),
        "exact": delta == 0, "tol1": delta <= 1, "tol2": delta <= 2, "tol5": delta <= 5,
        "wrong_same": same & (delta > 0), "alias105": same & (delta == CYCLE),
        "detail": result.guess == truth, "error": delta,
    }


def summarize(scores, subset=None):
    s = scores if subset is None else {k: v[subset] for k, v in scores.items()}
    n = len(s["exact"])
    if not n:
        return None
    out = dict(n=n, answered=int(s["answered"].sum()))
    errors = s["error"][s["answered"]]
    out["median_s"] = float(np.median(errors)) if errors.size else ""
    for key in ("covered", "candidates", "reads", "ties", "ambiguous", "top3", "wrong_same",
                "alias105", "exact", "tol1", "tol2", "tol5", "detail"):
        out[key] = s[key].mean()
    for key in ("exact", "detail"):
        bounds = interval(s[key].sum(), n)
        out[key+"_lo"], out[key+"_hi"] = bounds["lo"], bounds["hi"]
    correct = s["exact"]
    k = int(np.count_nonzero(s["detail"] & correct))
    out["exact_n"] = int(correct.sum())
    out["detail_hits"] = int(s["detail"].sum())
    out["detail_when_exact_hits"] = k
    for field, val in interval(k, out["exact_n"]).items():
        out["conditional_" + field] = val
    return out
