# Quantum Memory

**English** · [简体中文](README.zh-CN.md) · [Phase 1 report](docs/phase-1.md)

How much of a system's past can we recover from its present state? This repository explores that question with classical oscillators, finite memory models, and simulated qubit measurements. All experiments run on a classical computer.

Consider two histories of 128 bits. One contains a single 1 at step 1, the other at step 17. In our 16-address memory, both steps write to the same address. After 16 steps the states differ. After 128 steps they are identical. **Even a perfect timestamp cannot recover the order that the memory discarded.**

The four studies ask when a reference, a better measurement, or a known rule can resolve that ambiguity. They use synthetic data and explicit models. They do not demonstrate a quantum advantage or a mechanism for biological memory.

## Four experiments

The [English report](docs/phase-1.md) covers all four studies. The detailed study reports, figures, and [research outline](量子记忆研究提纲.md) are in Chinese.

| Study | What changes? | Result under the tested conditions |
| --- | --- | --- |
| [1. Phase references](课题一-相位记忆/实验报告.md) | Can we identify which three of eight oscillators paused? | With independent uniform starting phases, the final snapshot gives no advantage over guessing (1 in 56). A pre-pause reading makes all 100,000 noiseless trials identifiable. |
| [2. Time addresses](课题二-时间寻址/实验报告.md) | How long does a clock reading identify a unique second? | Periods of 3, 5, and 7 seconds distinguish seconds 0 through 104. The address repeats at second 105. |
| [3. Event retrieval](课题三-历史重建/实验报告.md) | Can neighboring events correct an inaccurate time cue? | With separate storage for each cycle, adding two ordered neighbors raised exact retrieval from 35.45% to 98.46% across 8,000 queries. |
| [4. Hidden states](课题四-隐状态重建与演化规律反推/实验报告.md) | Can a different sample distinguish competing models? | Four frequencies agree at every 4 Hz sample. One additional, noiseless reading at 0.1875 s separates them within the candidate set. |

**What explains the retrieval gain?** Directly searching the original records returned the same event as searching the decoded, cycle-separated memory on every query. The latter used 8,402 logical bits versus 1,575 for the records. This result supports using context, not a storage advantage for the phase code. See the [supplementary controls](docs/phase-1.md#supplementary-controls).

## Verify the supplied results

Run these commands from the repository root, preferably in a fresh virtual environment. The reference run used Python 3.14.0 and NumPy 2.3.5. The checks use the supplied data and do not regenerate it. Keep Python assertions enabled.

```sh
python -m pip install numpy==2.3.5
python -B "课题一-相位记忆/verify.py"
python -B "课题二-时间寻址/verify.py"
python -B "课题三-历史重建/verify.py"
python -B "课题四-隐状态重建与演化规律反推/verify.py"
```

Each directory contains a study report, scripts, and a `data/` directory with CSV results and a `parameters.json` manifest. Keep the directories together: Study 4 reads data from Studies 1 and 2 and imports the memory model from Study 3.

**If a Study 4 checksum fails on a fresh checkout**, check the line endings of [accuracy.csv](课题一-相位记忆/data/accuracy.csv) and [origin.csv](课题二-时间寻址/data/origin.csv). Their recorded hashes use CRLF. Git may check them out as LF. For a separate checkout with the expected endings, use `git clone -c core.autocrlf=true <repository-url>`. Investigate any remaining mismatch before regenerating data.

## Reproduce the experiments

The [reproduction guide](docs/phase-1.md#reproduction) lists the scripts in execution order. Run them in a separate working copy: the generators overwrite files with the same names. Only plotting requires Pillow 12.2.0 and the Microsoft YaHei fonts used in the reference run.

The next research question is whether a system can learn **when to ask for another observation**. The current early-stop test uses a fixed rule. It counts requests for information, not elapsed time or compute savings.
