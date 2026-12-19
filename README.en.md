[![SpireNet · Ironclad](docs/assets/spire.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=en)

# SpireNet-STS1 · Slay the Spire AI

[中文](README.md) · [Interactive results](https://ahzyang.github.io/SpireNet-STS1/?lang=en) · [Download weights](https://github.com/ahzyang/SpireNet-STS1/releases/tag/ironclad-4m-20261220) · [Agent instructions](AGENTS.md)

One 4.26M-parameter Transformer plays the Ironclad in the **original Slay the Spire**. It picks routes, handles events, shops and campfires, drafts cards and plays combat. The default demo uses a local CPU. No Steam installation, API key or GPU is needed for simulation.

Download a 17 MB policy, [inspect paired seeds](https://ahzyang.github.io/SpireNet-STS1/?lang=en#compare), [export moves](benchmarks/ironclad/README.en.md) or [resume PPO training from an earlier checkpoint](TEAM_GUIDE.en.md). After checkpoint selection, the policy won **109 of 128** three-act A10 simulations on a separate set of seeds.

<a id="quickstart"></a>

## Try one run

[Download and extract the ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/ironclad-4m-20261220.zip) or clone the repository. Run the following from the project root. Setup needs network access to install pinned dependencies, compile the simulator and verify the policy.

**Windows x64** with [uv](https://docs.astral.sh/uv/getting-started/installation/) or CPython 3.12. The [Windows bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220/SpireNet-Windows-x64.zip) includes the compiled simulator and featured policy, so only the Python environment needs setup. Double-click `SpireNet.cmd` for the Chinese menu, or use PowerShell for a non-interactive run.

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

**Linux x86-64** with g++, OpenMP and either uv or CPython 3.10 with development headers and venv.

```bash
bash setup-linux.sh
.venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

The JSON field `episode` points to the route, card choices and action history in `results/demo/`. Use `--seed random` for another game. Exit code 0 means the simulation finished. The `status` field reports `won`, `lost` or `truncated`.

To use the interactive Windows menu, double-click `SpireNet.cmd` and enter `5` to switch to English. For optional Steam playback, choose 3 to set up a separate copy, then 4 to play. With the game focused, F1–F4 change speed, F5 pauses or resumes, F6 advances a single command and F7 toggles a pause at card rewards. The game overlay uses Simplified Chinese. [Windows setup and troubleshooting](docs/windows.en.md)

## Results and limits

| Training steps | A0 wins | A10 wins | Mean floor on A10 |
|---:|---:|---:|---:|
| [3,800,085,888](benchmarks/ironclad/3800085888.json) | 487 / 512 | **442 / 512 (86.33%)** | 48.56 |
| [3,900,011,904](benchmarks/ironclad/3900011904.json) | 481 / 512 | 435 / 512 (84.96%) | 47.89 |
| [4,000,093,568](benchmarks/ironclad/4000093568.json) | 489 / 512 | 441 / 512 (86.13%) | 48.38 |

Same training run, greedy actions, Acts I–III, no Heart, 4,096 decisions per game. These are simulator results. Seeds 62,000,000–62,000,511 were used during development and checkpoint selection. On a [separate block of 128 A10 seeds](benchmarks/ironclad/recheck-a10.json), the featured policy won 109 games (85.16%). Use `python scripts/verify_results.py` to audit the published rows with the standard library.

The three new checkpoints are inference policies. For the previous resumable checkpoint, use the project interpreter and a fresh run name.

```bash
python scripts/download.py --kind resume
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

The optional [Windows Steam bridge](docs/windows.en.md#steam) requires your own Steam copy of V2.3.4, ModTheSpire and BaseMod. It uses a private sandbox. The [interactive page](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run) includes one recorded game. It does not launch Steam.

## How it works

[The simulator](spire1/env.py) supplies 1,761 observable values and a 146-action legality mask. The [entity encoder](spire1/structured.py) and [Transformer](spire1/model.py) score actions with one network. Benchmark games use greedy selection without tree search. Training uses [PPO and EMA](spire1/train.py), a [curriculum](spire1/course.py) and [asynchronous sampling](spire1/async_pair.py). The 4M policy has 4,262,070 parameters. Experimental 19M student code is separate. The [Steam bridge](scripts/live.py) stops on a mismatch in checked run or combat fields.

See the [evaluation protocol](benchmarks/ironclad/README.en.md), [early 452M experiment](docs/async-452m.en.md) and [release manifest](config/releases.json). The three featured policies exclude optimizer state. Use `python scripts/download.py --kind policy --steps 4000093568` for the 4.0B comparison.

This independent project adapts modules from [SpireNet for the sequel](https://github.com/YuuLuo/spirenet) and trains a new policy on [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed). See [attribution](NOTICE.en.md), [training notes](TEAM_GUIDE.en.md) and the [survey of other agents](docs/related.en.md).
