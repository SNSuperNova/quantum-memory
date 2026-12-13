"""Run the paired retrieval experiment and the known-address boundary control."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

import exact
from memory import DATA, SEEDS, CYCLE, LENGTH, event_state, paired, read_events, save
from retrieval import (MODES, OFFSETS, PER_SEED, RADII, bank_readouts, evaluate, generate,
                       make_hints, retrieve, summarize)

PRIMARY_ERROR, PRIMARY_RADIUS = 8, 16
DAMAGE = tuple(sorted({i/100 for i in [0, 5, *range(10, 31), 40, 50, 60, 70,
                                      75, 80, *range(90, 101)]}))
MEASURES = ("exact", "tol1", "tol2", "tol5")


def known_address():
    # Hide the epoch of a target in the middle cycle. Each direction has an adjacent alias.
    targets = np.repeat(np.arange(CYCLE, 2*CYCLE), 2)
    signs = np.tile([-1, 1], CYCLE)
    candidates = targets[:, None] % CYCLE + CYCLE * np.arange(3)
    rows = []
    for error in range(CYCLE + 1):
        approximate = targets + signs * error
        best = np.abs(candidates - approximate[:, None]).argmin(axis=1)
        selected = candidates[np.arange(len(targets)), best]
        rows.append(dict(error=error, n=len(targets), correct=(selected == targets).sum()))
    save("known_address.csv", rows)


def diversity_check(cat, bits, target, sign, randoms, alternatives):
    """Use the same event times and hidden bits while merging observable categories."""
    rows = []
    idx = np.arange(len(target))
    q = target + sign * PRIMARY_ERROR
    for classes in (2, 4, 8, 16):
        labels = cat % classes
        state = event_state(labels, bits, with_round=True)
        cache = read_events(state)
        hints = make_hints(labels, target, randoms, alternatives)
        for mode in ("none", "unordered", "ordered", "swapped"):
            result = retrieve(cache, q, labels[idx, target], hints, PRIMARY_RADIUS, mode)
            scores = evaluate(result, target, q, PRIMARY_RADIUS, labels, bits[idx, target])
            rows.append(dict(classes=classes, mode=mode, **summarize(scores)))
    save("diversity.csv", rows)


def window_summary(curves):
    rows = []
    for (bank, mode, radius), curve in curves.items():
        for key in MEASURES:
            e = 0
            while e in curve and curve[e][key] >= .95:
                e += 1
            assert e in curve, "missing first subthreshold measurement"
            rows.append(dict(bank=bank, mode=mode, radius=radius, metric=key,
                             last95=e-1 if e else "", first_below=e,
                             last_rate=curve[e-1][key] if e else "", below_rate=curve[e][key]))
    save("windows.csv", rows)


def run():
    cat, bits, target, sign, mirror, randoms, alternatives = [
        np.concatenate(parts) for parts in zip(*(generate(s) for s in SEEDS))]
    n = len(target)
    ix = np.arange(n)
    labels, truth = cat[ix, target], bits[ix, target]
    hints = make_hints(cat, target, randoms, alternatives)
    caches = bank_readouts(cat, bits)
    grid, edges, curves = [], [], {}
    primary, conditions, comparisons, damage, by_seed = {}, [], [], [], []
    ties = []

    def trial(bank, mode, error, radius, prompt, matched_budget=True):
        q = target + error * sign
        result = retrieve(None if mode == "blind" else caches[bank], q, labels,
                          prompt, radius, mode, matched_budget=matched_budget)
        return evaluate(result, target, q, radius, cat, truth)

    def measure(bank, mode, error, radius):
        scores = trial(bank, mode, error, radius, hints, matched_budget=False)
        tag = dict(bank=bank, mode=mode, error=error, radius=radius)
        summary = summarize(scores)
        grid.append({**tag, **summary})
        curves.setdefault((bank, mode, radius), {})[error] = summary
        for name, subset in (("edge", scores["edge"]), ("inside", ~scores["edge"])):
            partial = summarize(scores, subset)
            if partial:
                edges.append({**tag, "subset": name, **partial})

    for bank in caches:
        for mode in ("none", "ordered"):
            for radius in RADII:
                for e in OFFSETS:
                    measure(bank, mode, e, radius)
            print(f"Coarse search: {bank} {mode}", flush=True)
    for (bank, mode, radius), curve in curves.items():
        # At radius + 6 even the closest possible answer misses the 5 s tolerance.
        for e in range(radius + 7):
            if e not in curve:
                measure(bank, mode, e, radius)
            if curve[e]["tol5"] < .95:
                break
    save("search.csv", grid)
    save("boundaries.csv", edges)
    window_summary(curves)
    print(f"Scored {len(grid)} time/radius conditions.", flush=True)

    for bank in caches:
        for mode in MODES:
            scores = trial(bank, mode, PRIMARY_ERROR, PRIMARY_RADIUS, hints)
            primary[bank, mode] = scores
            for count in np.unique(scores["ties"]):
                mask = scores["ties"] == count
                ties.append(dict(bank=bank, mode=mode, equal_best=count,
                                 n=mask.sum(), exact_hits=scores["exact"][mask].sum()))
            for subset, mask in (("all", None), ("reversed_pairs", mirror),
                                 ("edge", scores["edge"]), ("inside", ~scores["edge"])):
                conditions.append(dict(bank=bank, mode=mode, subset=subset,
                                       **summarize(scores, mask)))
            for i, seed in enumerate(SEEDS):
                subset = slice(i * PER_SEED, (i+1) * PER_SEED)
                by_seed.append(dict(bank=bank, mode=mode, seed=seed, **summarize(scores, subset)))
        for kind in ("mask", "replace"):
            for level in DAMAGE:
                qh = make_hints(cat, target, randoms, alternatives, level, kind)
                scores = trial(bank, "ordered", PRIMARY_ERROR, PRIMARY_RADIUS, qh)
                damage.append(dict(bank=bank, kind=kind, level=level,
                                   changed_fraction=np.sum(qh != hints) / np.sum(hints >= 0),
                                   **summarize(scores)))
                for metric in ("exact", "detail"):
                    damage[-1].update({metric+"_delta_"+k: v for k, v in paired(
                        scores[metric], primary[bank, "none"][metric]).items()})

    for bank in caches:
        for other in MODES:
            if other == "ordered":
                continue
            for metric in ("exact", "detail"):
                comparisons.append(dict(bank=bank, control=other, metric=metric, n=n,
                    **paired(primary[bank, "ordered"][metric], primary[bank, other][metric])))
    for mode in ("none", "ordered"):
        for metric in ("exact", "detail"):
            comparisons.append(dict(bank="rounds", control="folded_"+mode, metric=metric, n=n,
                **paired(primary["rounds", mode][metric], primary["folded", mode][metric])))

    save("context.csv", conditions)
    save("ties.csv", ties)
    save("context_pairs.csv", comparisons)
    save("context_seeds.csv", by_seed)
    save("damage.csv", damage)
    diversity_check(cat, bits, target, sign, randoms, alternatives)
    known_address()
    metadata = {
        "seeds": SEEDS, "rng": "PCG64", "python": platform.python_version(), "numpy": np.__version__,
        "n_per_seed": PER_SEED, "sequence_length": LENGTH, "period": CYCLE,
        "exact_stage": {"lengths": exact.LENGTHS, "n_per_seed": exact.PER_SEED,
                        "time_codes": 16, "storage_bits": 80, "phase_levels": 17},
        "categories": 16, "hidden_bits": 1, "coarse_errors": OFFSETS, "radii": RADII,
        "primary_error": PRIMARY_ERROR, "primary_radius": PRIMARY_RADIUS,
        "damage_levels": DAMAGE, "modes": MODES, "states_per_phase": 17,
        "logical_storage_bits": {"folded": 2800, "rounds": 8402, "blind": 0},
        "clock": "external integer tick; 2 extra round bits for three banks",
        "sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("memory.py", "exact.py", "retrieval.py", "search.py")},
    }
    (DATA / "parameters.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
