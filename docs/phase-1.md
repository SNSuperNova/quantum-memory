# Phase 1 report: What survives in the final state?

[Project home](../README.md) · [简体中文](phase-1.zh-CN.md) · 13 December 2026

**Scope.** Four computational studies of memory, timing, and inference. The data are synthetic. The quantum experiments simulate preparations and measurements on a classical computer. No human participants, biological data, or quantum hardware are involved.

## Main finding

A timestamp tells a reader where to look. It cannot tell the reader what was erased. Context helps when a record survives but its location is uncertain. A known rule can reconstruct a much longer sequence from a short description, but only when that rule applies.

Consider the [16-address memory](../课题三-历史重建/memory.py). Each address accumulates signed contributions. In the following pair, every other bit is zero:

| History | Step 1 | Step 17 | State after step 16 | State after step 128 |
| --- | ---: | ---: | --- | --- |
| A | 1 | 0 | Different from B | Identical to B |
| B | 0 | 1 | Different from A | Identical to A |

Steps 1 and 17 use the same address. Swapping their contributions leaves the sum unchanged. Given only the final state, any reader must return the same answer distribution for both histories. It cannot always answer “What happened at step 1?” correctly. This is a counterexample for this write rule, not a universal limit on other memory designs. [Executable check](../课题四-隐状态重建与演化规律反推/verify.py)

## Evidence from four studies

### 1. A phase difference needs a reference

Three of eight oscillators were paused for a quarter cycle. With independent uniform initial phases, shifting some phases by a constant leaves the joint distribution unchanged. A final snapshot alone cannot identify the paused triple better than chance, 1/56. The simulation returned 1,853 hits in 100,000 trials (1.853%, 95% Wilson interval 1.771% to 1.938%). A shared start or a separate pre-pause reading gave 100,000 hits in 100,000 noiseless trials each. The extra snapshot is external information.

The two-qubit control also distinguishes pausing from measuring. For a shared-phase product state, the expected YX correlation was 0.5 after a controlled pause and 0 after a Z measurement with its outcome discarded. These operations are not interchangeable in this setup. [Study 1](../课题一-相位记忆/实验报告.md) · [Counts](../课题一-相位记忆/data/accuracy.csv) · [Qubit results](../课题一-相位记忆/data/two_qubits.csv)

### 2. A clock can repeat without remembering an event

Three clocks with periods of 3, 5, and 7 seconds have 105 distinct joint readings at whole seconds before repeating. Exact readings identify elapsed time modulo 105 seconds. An unknown common angular offset can be canceled using relative phases. An unknown, uniformly distributed shift of the external time origin makes each of 105 absolute times equally plausible.

A second reading can recover an interval. An external timestamp can calibrate the origin. Counting cycles is still necessary for longer ranges. None of these operations stores the event itself. [Study 2](../课题二-时间寻址/实验报告.md) · [Origin controls](../课题二-时间寻址/data/origin.csv)

### 3. Context can locate a surviving record

Each of 8,000 synthetic histories contains 315 events, one per second. Each event has one of 16 categories and an independent hidden bit. One query per history supplies the correct category and a time displaced by eight seconds in either direction. A search radius of 16 seconds always includes the target. The main comparison stores the three cycles separately.

| Cues given to the reader | Exact event, first choice | Correct hidden bit |
| --- | ---: | ---: |
| Time and category | 35.45% | 67.50% |
| Add both neighboring categories, ignore order | 94.46% | 97.11% |
| Preserve neighbor order | 98.46% | 99.05% |
| Reverse the two cues | 30.66% | 64.59% |

The paired improvement over time and category alone was 63.01 percentage points (approximate 95% interval: 61.95 to 64.07). Preserving order added 4.00 points over unordered neighbors. The generator deliberately includes repeated and reversed fragments. The effect size depends on that design.

Two caveats matter. A wrong record can have the right bit by chance. And when all three cycles shared addresses, ordered-context retrieval fell to 1,850/8,000 (23.13%). [Study 3](../课题三-历史重建/实验报告.md) · [Paired comparisons](../课题三-历史重建/data/context_pairs.csv) · [Generator and ranking](../课题三-历史重建/retrieval.py)

### 4. Changing the observation can resolve ambiguity

Four candidate waves at 1.25, 2.75, 5.25, and 6.75 Hz agree at **every** point on a 4 Hz sampling grid. After fitting 16 samples and checking the next 16, the observer ranked 31 possible probe times by the smallest separation between any two candidates' predictions. It chose 0.1875 seconds without looking at the new reading. A noiseless measurement of −0.41271 then isolated 1.25 Hz. This assumes the same starting state can be reproduced and the model belongs to the candidate set.

![Four waves coincide at 0, 0.25 and 0.5 seconds, but separate at 0.1875 seconds. The plot labels are in Chinese.](../课题四-隐状态重建与演化规律反推/候选频率与补测.png)

Three related tests separate estimation, prediction, and recall:

- **Phase estimation.** Fixed and independently randomized phases give identical Z statistics. With the same total budget split between X and Y on fresh preparations, median fixed-phase error fell from 11.16° at 16 shots to 1.44° at 1,024. At 64 shots there were no false alarms in 200 random-phase trials, yet the exact false-alarm probability is about 1.88%. [Counts and exact probabilities](../课题四-隐状态重建与演化规律反推/data/phase_summary.csv)
- **Model selection.** On 200 paired trajectories per law, the first 16 times selected between constant angular velocity and slow drift. The model family was correct in 377/400 cases. This is not a forecast accuracy. On drifting paths, probability RMSE against the next 16 observed frequencies was 48.55 percentage points for a forced constant rate and 7.66 for the selected model. [Forecast errors](../课题四-隐状态重建与演化规律反推/data/evolution_summary.csv)
- **Rule-based replay.** The final memory state uniquely identified all 1,024 histories permitted by one known recurrence. They require only 10 bits to index given the rule. Of 8,192 independent random sequences, 129 had a 16-bit prefix matching exactly one candidate seed. None of those candidates predicted all 112 unseen bits. A unique match inside a catalog does not validate the catalog. [Replay controls](../课题四-隐状态重建与演化规律反推/data/history.csv)

[Study 4](../课题四-隐状态重建与演化规律反推/实验报告.md) also covers a predictable low bit with 512 possible initial states, and how initial precision limits prediction in a doubling map.

## Supplementary controls

These are exploratory follow-ups to Study 3, not part of its original verification suite. The code below reproduces them without writing files.

**Does the phase code improve retrieval?** Replacing the losslessly decoded, cycle-separated memory with the original event array left every first choice and hidden-bit answer unchanged. This is expected: the ranker sees identical inputs. The phase representation uses 8,402 logical bits versus 1,575 for direct storage, excluding the temporary decoded cache. The comparison isolates the value of context. It does not show a compression advantage.

**Can the reader request fewer cues?** The fixed policy always asks for both neighbors. The early-stop policy starts with the center category and asks for the preceding category only if several candidates tie on content. If a tie remains, it asks for the following category. Ties are counted before the distance tie-break. Each attempted request counts once, even at a sequence boundary.

| Condition, 8,000 queries per row | Fixed: exact hits | Early stop: exact hits | Requests out of 16,000 | Fewer requests |
| --- | ---: | ---: | ---: | ---: |
| Original seeds, correct cues | 7,877 | 7,877 | 8,314 | 48.04% |
| New seeds, correct cues | 7,868 | 7,868 | 8,187 | 48.83% |
| New seeds, 10% replacement probability per neighbor | 7,624 | 7,622 | 8,656 | 45.90% |
| New seeds, categories repeat every eight steps | 226 | 226 | 16,000 | 0% |

With reliable cues and a covered target, the true event always matches all available cues. Once it is the only best match, another correct cue cannot displace it. With corrupted cues, the policies disagreed on 95 first choices despite a net difference of only two hits. Under exact repetition the eight-step time error points to a similar event, and neither policy resolves the resulting ties reliably.

The last three rows reuse the same seeds. They are paired variations, not independent replications. Requests measure access to external cues, not array reads, runtime, tokens, or monetary cost. The rule is hand-written, not learned.

<details>
<summary>Reproduce the supplementary controls in Python</summary>

Run from the Study 3 directory with assertions enabled. Each row prints the number of queries, category-only hits, fixed-policy hits, early-stop hits, cue requests, and first choices that differ between policies.

```python
import numpy as np
from memory import SEEDS, event_state, read_events
from retrieval import generate, make_hints, retrieve

def compare(seeds, repeat=False, noise=0):
    # Rows, category hits, full-context hits, early-stop hits, requests, changed picks
    totals = np.zeros(6, dtype=int)
    for seed in seeds:
        c, d, target, sign, _, masks, alt = generate(seed)
        if repeat:
            c = c[:, np.arange(c.shape[1]) % 8]
        decoded = read_events(event_state(c, d, True))
        assert np.array_equal(decoded[0], c) and np.array_equal(decoded[1], d)
        hints = make_hints(c, target, masks, alt, noise, "replace")
        n = len(target)
        args = (target + 8 * sign, c[np.arange(n), target])
        raw = retrieve((c, d), *args, hints, 16, "ordered")
        full = retrieve(decoded, *args, hints, 16, "ordered")
        assert np.array_equal(raw.first, full.first)
        assert np.array_equal(raw.guess, full.guess)

        visible = np.full_like(hints, -1)
        base = retrieve(decoded, *args, visible, 16, "none")
        ask_left = base.ties > 1
        visible[ask_left, 0] = hints[ask_left, 0]
        left = retrieve(decoded, *args, visible, 16, "ordered")
        ask_right = left.ties > 1
        visible[ask_right, 1] = hints[ask_right, 1]
        stop = retrieve(decoded, *args, visible, 16, "ordered")
        totals += [n, (base.first == target).sum(), (full.first == target).sum(),
                   (stop.first == target).sum(), ask_left.sum() + ask_right.sum(),
                   (stop.first != full.first).sum()]
    return totals

extra = range(7810, 7815)
print("original", compare(SEEDS))
print("new", compare(extra))
print("noise", compare(extra, noise=0.10))
print("repeat", compare(extra, repeat=True))
```

</details>

## What this means for machine learning

| Research question | Next comparison | What to measure |
| --- | --- | --- |
| Can a reader learn which clue to request next? | Fixed order, random order, the tie rule, and a learned policy on unseen sequences | Accuracy at equal acquisition cost, requests, and latency |
| Can approximate time improve long-term retrieval? | Content-only retrieval versus time windows and ordered context on natural event logs or conversations | Exact retrieval, answer correctness, and refusal when evidence is missing |
| Can a learned rule plus recorded exceptions save space? | Raw storage, a conventional compressor, and rule-based replay on held-out histories | Total bytes including model, index, and exceptions, plus reconstruction error |

Related work: [EDDI on acquiring informative features](https://proceedings.mlr.press/v97/ma19c.html), [LongMemEval on long-term conversational memory](https://arxiv.org/abs/2410.10813), and [capacity analysis of vector symbolic architectures](https://arxiv.org/abs/2301.10352). These are research references, not independent validations of these experiments.

The strongest evidence here consists of exact arguments and finite enumerations under explicit assumptions. The percentages describe particular generators and readers. No result establishes an advantage over trained models on real data, a physical hidden seed for quantum outcomes, or a biological account of memory.

## Reproduction

Start with the [read-only verification commands](../README.md#verify-the-supplied-results). For regeneration, work in a separate copy and run each row from its own study directory, in order. Prefix each filename with `python -B`. Generated files replace earlier outputs.

| Study and parameter manifest | Script order |
| --- | --- |
| [1. Phase references](../课题一-相位记忆/data/parameters.json) | `experiment.py` → `two_qubits.py` → `verify.py` |
| [2. Time addresses](../课题二-时间寻址/data/parameters.json) | `experiment.py` → `verify.py` |
| [3. Event retrieval](../课题三-历史重建/data/parameters.json) | `exact.py` → `search.py` → `verify.py` |
| [4. Hidden states](../课题四-隐状态重建与演化规律反推/data/parameters.json) | `quantum.py` → `classical.py` → `history.py` → `verify.py` |

Reference environment: Python 3.14.0 and NumPy 2.3.5. Optionally run `python -B plot.py` after each study with Pillow 12.2.0 and Microsoft YaHei fonts. Repeating a fixed-seed run checks reproducibility, not generalization to new data.
