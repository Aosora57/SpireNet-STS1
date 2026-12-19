# Ironclad 4M evaluation

[中文](README.md) · [Overview](../../README.en.md) · [Compare seeds](https://ahzyang.github.io/SpireNet-STS1/?lang=en#compare) · [Manifest](../../config/releases.json) · [Resume training](../../TEAM_GUIDE.en.md)

## Audit the rows

From the root with Python 3.10 or newer, run `python scripts/verify_results.py`. It recomputes statistics from seed, win, floor and truncation records and checks step counts, updates and weight digests against the manifest. No download or game simulation is required.

| EMA environment steps | A0 wins / mean floor / caps | A10 wins / mean floor / caps |
|---|---:|---:|
| [3,800,085,888](3800085888.json) | 487 / 50.60 / 4 | 442 / 48.56 / 0 |
| [3,900,011,904](3900011904.json) | 481 / 50.55 / 2 | 435 / 47.89 / 0 |
| [4,000,093,568](4000093568.json) | 489 / 50.57 / 1 | 441 / 48.38 / 0 |

Each cell covers 512 games. Rows in `traces0` and `traces10` contain `[seed, final floor, final act, win, truncated, decisions]`. Every policy played seeds 62,000,000–62,000,511 in batches of 128. Ironclad, three acts, greedy legal moves, stall sampling off, up to 4,096 decisions. All games count toward the win rate and mean floor.

The checkpoints come from one training trajectory. These seeds were reused for progress checks and model selection. On A10, 3.8B and 4.0B both won 402 games, only 3.8B won 40, only 4.0B won 39, and both lost 31. One net win cannot establish superiority on unseen seeds. On A0 the 4.0B policy had the highest score.

## Run the policy

Complete [setup](../../README.en.md#quickstart). Activate `source .venv/bin/activate` on Linux or replace `python` with `.\.venv\Scripts\python.exe` in PowerShell. A full panel takes longer than one run.

```bash
python scripts/download.py --kind policy --steps 3800085888
python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 0 --greedy --n 512 --batch 128 --threads 4 --out results/course-38-a0
python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 512 --batch 128 --threads 4 --out results/course-38-a10
```

### Check a separate block

After selecting 3.8B, we ran seeds 78,900,000–78,900,127 on Windows x64. The offset is 5,900,000 from the test start of 73,000,000. These seeds did not affect this selection. Possible overlap with all historical training environments has not been audited.

```bash
python -m spire1.evaluate downloads/policy-3800085888.pt --panel test --offset 5900000 --asc 10 --n 128 --batch 16 --greedy --threads 2 --out results/recheck-38
```

[All 128 results](recheck-a10.json) show 109 wins, 19 losses, zero caps, mean floor 48.66 and 85.16% on A10. We used CPython 3.12.14, PyTorch 2.15.0 and NumPy 2.5.5. Close decisions can change with platform, thread count or batch size.

### Inspect one disagreement

On course offset 4, seed 62,000,004, 3.8B won and 4.0B stopped on floor 50. Passing two policies compares the second against the first. Use this run to inspect decisions.

```bash
python scripts/download.py --kind policy --steps 4000093568
python -m spire1.evaluate downloads/policy-3800085888.pt downloads/policy-4000093568.pt --panel course --offset 4 --asc 10 --greedy --n 1 --threads 2 --out results/seed-62000004
```

`summary.json` includes SHA-256, totals and differences. Each policy also produces a `.jsonl` file with `path`, `card_offers` and `actions`. Reusing the same output directory updates files of the same name.

## One recorded Steam run

[Floor summary](steam-a10.json) for A10, seed `3I5MLEF4R0` (decimal `277343935992060`). The 3.8B policy made 836 decisions, converted into 894 commands including UI actions. All 895 projected run and combat states matched. The game showed victory on floor 50, the simulator counted settlement as floor 51.

The summary contains first and last HP on each floor, deck differences, relics and gold. An upgrade removes the old card and adds the new one. Raw game states and saves are omitted, so this summary alone cannot rerun the original audit. With the [Windows bridge](../../docs/windows.en.md), use `.\SpireNet.cmd --protocol --seed 277343935992060` for an offline command check.
