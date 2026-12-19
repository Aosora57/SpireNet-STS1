# SpireNet-STS1 for automation

[简体中文](AGENTS.zh-CN.md)

Run commands from the repository root. The default task is a local CPU simulation of the Ironclad in Slay the Spire 1. No API keys, game installation, Steam, GPU allocation or server access are needed.

## Pick the smallest entry point

- **Inspect results only** with `python scripts/verify_results.py`. Python 3.10+ standard library is sufficient. This recomputes aggregate metrics from the published rows without loading any model.
- **Build the static viewer** with `python scripts/build_showcase.py`. Open `build/site/index.html` locally. Use `?lang=en#run` or `?lang=zh#compare` to select the language and section. All chart data and art are embedded. Edit `showcase/` and `docs/assets/` to change the source.
- **Run a model** using the non-interactive commands below. Initial setup needs network access. Reuse the project virtual environment on subsequent calls. Skip setup if a compatible build and the requested file are already present.

Windows x64 with uv or Python 3.12, in PowerShell

```powershell
.\setup-windows.cmd --no-pause
if ($LASTEXITCODE -ne 0) { throw "Setup failed" }
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

Linux x86-64 with g++, OpenMP and uv or Python 3.10 with development headers and venv

```bash
bash setup-linux.sh && .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

The Linux installer selects CPU PyTorch. Use a separate checkout for a GPU training environment. For direct CLI calls below, `python` means `.venv/bin/python` on Linux or `.\.venv\Scripts\python.exe` on Windows.

## Machine-readable output

Use `--lang en` for an English text summary or enter `5` in the Windows menu to switch languages. `python scripts/play.py --json` prints a single JSON object to stdout. Parse it only on exit code 0. Keys are `status` (won, lost, truncated), `samples` (training steps), `asc`, `seed`, `floor`, `decisions`, `hp` and `episode` (UTF-8 JSON path relative to the root). Inspect `path`, `actions`, `card_offers` and `sha256` inside that file. Each simulation gets a fresh filename. On error, read stderr. A loss is a valid completed simulation.

- For another policy add `--steps 4000093568 --download`. This permits downloading a missing model. Without `--download` the demo stays offline. The versioned [manifest](config/releases.json) contains asset names, byte sizes and SHA-256 values. A corrupt existing file is never silently replaced.
- For batch evaluation use `python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 8 --out results/agent-a10`. Choose a fresh output directory to keep prior results. Report the mode, seed block, sample count and truncations. [Protocol and full panels](benchmarks/ironclad/README.en.md).
- The published 3.8B, 3.9B and 4.0B policies are inference exports. For an explicitly requested training run, `python scripts/download.py --kind resume` selects `resume-452535040.pt`. Follow [TEAM_GUIDE.en.md](TEAM_GUIDE.en.md) and use a new run name. The GPU runner expects assigned Linux devices.
- Steam playback is optional and user-initiated. F5 can intentionally pause playback until human input. Only `--watch` in the demo CLI launches a game. For a Windows protocol check without opening the game, install the bridge with `python scripts/bootstrap.py --bridge` and use `python scripts/play.py --protocol --seed 277343935992060`. [Windows instructions](docs/windows.en.md#steam).

## Changes and verification

The model and training code live in `spire1/`. Entry points and data verification live in `scripts/`. Run `python -m unittest discover -s tests -q` and `python scripts/verify_results.py` after relevant changes. Some tests need Linux, an optional Steam sandbox or reference assets. Keep private game files, raw traces, local paths and credentials out of commits. Model files belong in GitHub Releases.
