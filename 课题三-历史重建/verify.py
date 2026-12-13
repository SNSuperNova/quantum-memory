"""Independent algebraic, ranking and archive checks for the three stages."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from exact import LENGTHS, PER_SEED as EXACT_N
from memory import DATA, SEEDS, event_state, read_events, read, write
from retrieval import MODES, OFFSETS, RADII, PER_SEED, generate
from search import PRIMARY_ERROR, PRIMARY_RADIUS, DAMAGE, MEASURES


def table(name):
    with (DATA / (name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def exact_checks():
    simple = np.array([[0, 1], [1, 0]], dtype=np.int8)
    passive = (simple * 2 - 1).sum(axis=1) % 257
    assert passive[0] == passive[1]
    coded = write(simple[:, :, None], np.arange(2), 16)
    assert not np.array_equal(*coded)
    assert np.array_equal(read(coded)[:, :2, 0], simple)
    words = ((np.arange(65536)[:, None] >> np.arange(16)) & 1).astype(np.int8)
    phases = write(words[:, :, None], np.arange(16), 16)
    assert np.array_equal(read(phases)[:, :, 0], words)
    summary, age, seeds = table("exact"), table("by_age"), table("exact_seeds")
    assert len(summary) == 6 * len(LENGTHS) and len(age) == 6 * sum(LENGTHS)
    for length in LENGTHS:
        counts = {r["method"]: np.zeros(length, dtype=int)
                  for r in summary if int(r["length"]) == length}
        for seed in SEEDS:
            rng = np.random.default_rng([seed, length])
            bits = rng.integers(2, size=(EXACT_N, length), dtype=np.int8)
            shift = rng.integers(1, length, (EXACT_N, 1))
            query = rng.integers(length, size=EXACT_N)
            # Direct majority by residue class, with no modular phase arithmetic.
            majority = bits.reshape(EXACT_N, -1, 16).mean(axis=1) > .5
            i = np.arange(EXACT_N)
            t = np.arange(length)
            control = {
                "time_only": np.zeros_like(bits),
                "sum_only": bits.mean(axis=1, keepdims=True) > .5,
                "phase16": majority[:, t % 16],
                "shuffled": majority[i[:, None], (t + shift) % 16],
                "shift80": bits * (t >= length-80),
                "full": bits,
            }
            for method, guess in control.items():
                right = guess == bits
                counts[method] += right.sum(axis=0)[::-1]
                r = next(r for r in seeds if r["method"] == method and
                         int(r["length"]) == length and int(r["seed"]) == seed)
                assert int(r["hits"]) == right[i, query].sum()
        for name, row_hits in counts.items():
            def matches(r):
                return int(r["length"]) == length and r["method"] == name
            row = next(filter(matches, summary))
            assert int(row["hits"]) == sum(int(r["hits"]) for r in filter(matches, seeds))
            assert float(row["rate"]) == int(row["hits"])/int(row["queries"])
            assert np.array_equal(row_hits, [int(r["hits"]) for r in filter(matches, age)])
    print("3A: 01 vs 10, all 65536 words, all age and query counts verified.")


def context_checks():
    # Recompute primary outcomes without using the main retrieval or scoring code.
    cats, details, target, signs, *_ = [
        np.concatenate(v) for v in zip(*(generate(s) for s in SEEDS))]
    n = len(target)
    assert np.count_nonzero(signs == 1) == n/2
    ix = np.arange(n)
    truth = details[ix, target]
    queries = target + signs*PRIMARY_ERROR
    summary = table("context")
    checked = {}
    for bank in ("folded", "rounds"):
        if bank == "folded":
            def vote(words):
                a, b, c = np.split(words, 3, axis=1)
                return np.tile((a & b) | (b & c) | (a & c), (1, 3))
            visible, values = vote(cats), vote(details)
        else:
            visible, values = cats, details
        state = event_state(cats, details, bank == "rounds")
        assert state.min() >= 0 and state.max() < 17
        decoded_cat, decoded_bits = read_events(state)
        assert np.array_equal(visible, decoded_cat) and np.array_equal(values, decoded_bits)
        # Sort all candidate times in ascending order, using distance as secondary key.
        slots = queries[:, None] + np.arange(-PRIMARY_RADIUS, PRIMARY_RADIUS+1)
        valid = (slots >= 0) & (slots < 315)
        row = ix[:, None]
        padded = np.pad(visible, ((0, 0), (1, 1)), constant_values=-2)
        pos = slots.clip(0, 314)
        central = visible[row, pos] == cats[ix, target][:, None]
        a, b = padded[row, pos], padded[row, pos+2]
        prompts = np.pad(cats, ((0, 0), (1, 1)), constant_values=-1)
        u, v = prompts[ix, target][:, None], prompts[ix, target+2][:, None]
        direct = (a == u).astype(int) + (b == v)
        reversed_score = (a == v).astype(int) + (b == u)
        for mode, bonus in [
            ("none", 0), ("before", a == u), ("after", b == v), ("ordered", direct),
            ("swapped", reversed_score), ("unordered", np.maximum(direct, reversed_score)),
            ("blind", 0),
        ]:
            main = np.zeros_like(central, int) if mode == "blind" else central * 3 + bonus
            cost = np.where(valid, -main * 100 + np.abs(slots-queries[:, None]), 9999)
            order = np.argsort(cost, kind="stable")[:, :3]
            top = slots[row, order]
            selected = top[:, 0]
            hit = selected == target
            answer = np.zeros_like(truth) if mode == "blind" else values[ix, selected]
            r = next(x for x in summary if x["bank"] == bank and x["mode"] == mode
                     and x["subset"] == "all")
            assert hit.sum() == int(r["exact_n"])
            assert (answer == truth).sum() == int(r["detail_hits"])
            assert np.count_nonzero(hit & (answer == truth)) == int(r["detail_when_exact_hits"])
            assert np.isclose((top == target[:, None]).any(axis=1).mean(), float(r["top3"]))
            checked[bank, mode] = {"exact": hit, "detail": answer == truth}
    for r in table("context_pairs"):
        bank, other, metric = r["bank"], r["control"], r["metric"]
        if other.startswith("folded_"):
            mode = other.removeprefix("folded_")
            left, right = checked["rounds", mode], checked["folded", mode]
        else:
            left, right = checked[bank, "ordered"], checked[bank, other]
        d = left[metric].astype(int) - right[metric]
        assert np.isclose(float(r["gain"]), d.mean())
        assert np.isclose(float(r["hi"]), d.mean()+1.95996398454*d.std(ddof=1)/np.sqrt(n))
    print("3B/C: independent majority, full readout and 14 primary rankings verified.")


def check_archive():
    ties = table("ties")
    for r in table("context"):
        if r["subset"] == "all":
            hist = [t for t in ties if t["bank"] == r["bank"] and t["mode"] == r["mode"]]
            assert sum(int(t["n"]) for t in hist) == int(r["n"])
            assert sum(int(t["exact_hits"]) for t in hist) == int(r["exact_n"])
            assert np.isclose(sum(int(t["n"])*int(t["equal_best"]) for t in hist)
                              / int(r["n"]), float(r["ties"]))
    records = table("search")
    curves = {}
    for r in records:
        key = (r["bank"], r["mode"], int(r["radius"]))
        e = int(r["error"])
        curves.setdefault(key, {})[e] = r
        assert int(r["n"]) == len(SEEDS)*PER_SEED
        if r["mode"] == "none":
            assert float(r["reads"]) == float(r["candidates"])
        assert int(float(r["covered"])) == (e <= key[2])
        assert 0 <= float(r["exact"]) <= float(r["top3"]) <= float(r["covered"])
        assert float(r["exact"]) <= float(r["tol1"]) <= float(r["tol2"]) <= float(r["tol5"])
        if r["bank"] == "rounds":
            assert int(r["exact_n"]) == int(r["detail_when_exact_hits"])
    assert len(curves) == 4*len(RADII)
    for curve in curves.values():
        assert set(OFFSETS) <= curve.keys()
    windows = table("windows")
    assert len(windows) == len(curves)*len(MEASURES)
    for r in windows:
        curve = curves[r["bank"], r["mode"], int(r["radius"])]
        stop = int(r["first_below"])
        assert all(float(curve[i][r["metric"]]) >= .95 for i in range(stop))
        assert float(curve[stop][r["metric"]]) < .95
        assert r["last95"] == (str(stop-1) if stop else "")
    edges = table("boundaries")
    for key, curve in curves.items():
        for e, r in curve.items():
            parts = [v for v in edges if (v["bank"], v["mode"], int(v["radius"])) == key
                     and int(v["error"]) == e]
            for field in ("n", "exact_n", "detail_hits", "answered"):
                assert sum(int(v[field]) for v in parts) == int(r[field])
    assert all(int(r["correct"]) == (210 if int(r["error"]) <= 52 else 0)
               for r in table("known_address"))
    damage = table("damage")
    assert len(damage) == len(DAMAGE)*4
    for bank, kind in product(("rounds","folded"), ("mask","replace")):
        runs = [r for r in damage if r["bank"] == bank and r["kind"] == kind]
        assert all(float(r["changed_fraction"]) <= float(s["changed_fraction"])
                   for r, s in zip(runs, runs[1:]))
        base = curves[bank, "ordered", PRIMARY_RADIUS][PRIMARY_ERROR]
        for field in ("exact_n", "detail_hits"):
            assert runs[0][field] == base[field]
            if kind == "mask":
                assert runs[-1][field] == curves[bank, "none", PRIMARY_RADIUS][PRIMARY_ERROR][field]
    print(f"Validated {len(records)} search conditions, {len(windows)} windows, "
          f"{len(edges)} boundary rows and {len(damage)} prompt conditions.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for name, digest in json.loads((DATA / "parameters.json").read_text())["sha256"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest
    exact_checks()
    context_checks()
    check_archive()
