"""Reuse the previous phase memory, with a separate known-rule replay control."""
import hashlib
import importlib.util
import json
import platform

import numpy as np

import common as c
from classical import toy_sequences

STUDIES = c.ROOT.parent
PRIOR = [STUDIES / "课题一-相位记忆/data/accuracy.csv",
         STUDIES / "课题二-时间寻址/data/origin.csv",
         STUDIES / "课题三-历史重建/memory.py"]
RANDOM_N = 8192


def phase_memory():
    spec = importlib.util.spec_from_file_location("prior_memory", PRIOR[2])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def previous_controls():
    first = {r["group"]: r for r in c.read(PRIOR[0]) if r["stage"] == "baseline"}
    second = {r["task"]: r for r in c.read(PRIOR[1])}
    rows = []
    for study, group, k, n in [
        (1, "A", 1853, 100000), (1, "A+", 100000, 100000),
        (2, "common_angle_elapsed", 11025, 11025), (2, "hidden_epoch_absolute", 105, 11025),
        (2, "hidden_epoch_interval", 1157625, 1157625)
    ]:
        if study == 1:
            counts = int(first[group]["hits"]), int(first[group]["trials"])
        else:
            counts = int(second[group]["correct"]), int(second[group]["total"])
        if counts != (k, n):
            raise ValueError(f"Prior data changed: {study}, {group}")
        rows.append(dict(study=study, task=group, hits=k, total=n, rate=k/n))
    c.save("previous_controls", rows)


def final_state(memory, bits):
    return memory.write(bits[:, :, None], np.arange(bits.shape[1]) % 16, 16)


def match(keys, catalog):
    # All sequences obeying the public recurrence are candidates. No true index
    # or simulator random generator is available to the reader.
    groups = {}
    for j, k in enumerate(catalog):
        groups.setdefault(k.tobytes(), []).append(j)
    return [groups.get(k.tobytes(), []) for k in keys]


def history_study():
    memory = phase_memory()
    universe = (toy_sequences() // 512).astype(np.int8)
    catalog = final_state(memory, universe)
    random_bits = c.stream(6).integers(2, size=(RANDOM_N, 128), dtype=np.int8)
    summary = []
    for source, inputs in (("toy", universe), ("independent", random_bits)):
        state = final_state(memory, inputs)
        majority = np.tile(memory.read(state)[:, :, 0], (1, 8))
        for task in ("all128", "prefix16"):
            if task == "all128":
                groups = match(state, catalog)
                truth = inputs
                plain = majority
            else:
                # Only 16 inputs written. No access to any of the following 112 bits.
                prefix = memory.read(final_state(memory, inputs[:, :16]))[:, :, 0]
                groups = match(prefix, universe[:, :16])
                truth = inputs[:, 16:]
                plain = np.zeros_like(truth)
            n = len(groups)
            sizes = np.array([len(g) for g in groups])
            # Remain silent on incompatible data. Report forced scores separately.
            output = np.zeros_like(truth)
            for i, group in enumerate(groups):
                if group:
                    output[i] = universe[group[0], -truth.shape[1]:]
            summary.append(dict(source=source, task=task, sequences=n, width=truth.shape[1],
                                compatible=int((sizes > 0).sum()), unique=int((sizes == 1).sum()),
                                max_candidates=int(sizes.max()),
                                plain_bit_accuracy=np.mean(plain == truth),
                                plain_exact=int((plain == truth).all(axis=1).sum()),
                                replay_exact=int(((output == truth).all(axis=1) & (sizes > 0)).sum()),
                                replay_bit_zero_fallback=np.mean(output == truth)))
    c.save("history", summary)


def manifest():
    paths = [c.ROOT / name for name in ("common.py", "quantum.py", "classical.py", "history.py")]
    info = {
        "python": platform.python_version(), "numpy": np.__version__, "seed": c.SEED,
        "rng": "PCG64([seed, experiment, ...])",
        "phase": {"shots": c.BUDGETS, "rounds_per_class": c.ROUNDS, "threshold": c.THRESHOLD},
        "evolution": {"shots_per_axis_time": c.SHOTS, "times": c.STEPS,
                      "fit_first": c.STEPS//2, "rounds_per_law": c.ROUNDS,
                      "omega": [.25,.65], "alpha": [-.012,0,.012]},
        "clock": {"size": 1024, "prefixes": c.PREFIXES, "holdout": 16},
        "chaos": {"precision": c.CHAOS_BITS, "trials": c.CHAOS_N, "horizon": c.HORIZON,
                  "limit": c.LIMIT, "observations": 4},
        "oscillator": {"hz": 1.25, "phase": "pi/6", "sampling_hz": [4,8,16],
                       "train": 16, "test": 16, "probe_seconds": "j/128, j=1..31"},
        "history": {"independent": RANDOM_N, "bits":128, "state_bits":80},
        "sha256": {path.relative_to(STUDIES).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in paths + PRIOR},
    }
    (c.DATA / "parameters.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    previous_controls()
    history_study()
    manifest()
