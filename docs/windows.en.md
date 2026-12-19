# Windows setup and live playback

[中文](windows.md) · [Overview](../README.en.md) · [Release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/ironclad-4m-20261220) · [Benchmark protocol](../benchmarks/ironclad/README.en.md)

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) or 64-bit CPython 3.12 on Windows x64. Extract the [Windows bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220/SpireNet-Windows-x64.zip) into a new folder such as `D:\SpireNet`. Open the folder that contains `SpireNet.cmd`, `scripts` and `config`. For a browser-only tour, open the included `SpireNet-explorer.html` and choose English.

Double-click `SpireNet.cmd`. On first run, `setup-windows.cmd` creates `.venv`, installs pinned NumPy, PyTorch and pybind11 with uv or pip, audits the published scores and checks the featured policy. Internet access is required for setup. The quick bundle includes the three native components and the 3.8B policy. Source distributions also need the pinned simulator, build inputs and portable compiler (about 191 MB for the compiler archive). As each file compiles, its name appears in the terminal.

Compare `Get-FileHash .\SpireNet-Windows-x64.zip -Algorithm SHA256` with `SHA256SUMS.txt` from the same release. `BUNDLE-SHA256.txt` in the extracted folder lists the extra components. `REVISION.txt` identifies the source commit.

| Option | Action | Result |
|---|---|---|
| 5 | Switch the current menu between Chinese and English. | Enter 5 once for English. The Steam overlay is in Chinese. |
| 1 | Simulate one run. Select 1, 2 or 3 for 3.8B, 3.9B or 4.0B. Enter `17` or `A17` for Ascension 17. | Uses a random seed, downloads the selected policy if absent and writes to `results/demo/`. |
| 2 | Audit the published results. | To bypass setup, run `python scripts/verify_results.py` with Python 3.10 or newer. |
| 3 | Configure optional Steam playback. | Reads your Steam library and builds `steam/sandbox/`. |
| 4 | Watch the agent in Steam. | Complete option 3 first. Select a policy, ascension and initial speed. |
| 0 | Exit. | No run starts. |

## PowerShell and automation

Run these commands from the project root. With arguments the launcher runs without waiting for input. A nonzero exit code indicates an error.

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --seed 62000000 --asc 10 --lang en
.\SpireNet.cmd --seed random --asc 17 --json
.\SpireNet.cmd --steps 4000093568 --download --asc 0 --seed 62000001 --json
.\SpireNet.cmd --help
```

`--seed` accepts a decimal integer from 1 through 281474976710655 or `random`. The CLI default is 62000000. `--download` permits a missing policy to be fetched. `--json` is for simulation. Read the single JSON object on success. `status` is `won`, `lost` or `truncated` and `episode` points to a fresh file for each run. See the [agent guide](../AGENTS.md).

### Check the command protocol offline

The first command needs the network once to fetch the pinned toolkit. The second checks the conversion from policy decisions to game commands between two local simulators. It works without Steam.

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge
.\SpireNet.cmd --protocol --seed 277343935992060 --asc 10
```

The reference run with seed `3I5MLEF4R0` took 836 decisions and 894 commands. Check weights, hashes and dependency versions if your result differs. The output is saved in `results/offline-*.json`. Report protocol checks separately from greedy benchmark games.

<a id="steam"></a>

## Steam playback

1. Install Slay the Spire 1 V2.3.4, [ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445) and [BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019) in the same Steam library. Setup checks the versions.
2. Keep spaces out of the project and interpreter paths. CommunicationMod splits the command on whitespace. The Steam library path may contain spaces.
3. Choose 3. Press Enter for `C:\Program Files (x86)\Steam\steamapps` or supply the folder ending in `steamapps`. The first command below is an alternative. It fetches pinned CommunicationMod and ECJ and creates a private game copy, recorder and test profile.
4. Leave Steam running, close the ordinary game and choose 4, or run the second command. The defaults are A10 and 3× speed. The test window closes at the end.

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge --game --steamapps "D:\SteamLibrary\steamapps"
.\SpireNet.cmd --watch --seed random --asc 10 --speed 3
```

### Controls

Focus the game window. It starts with a 1600 × 900 canvas, adjusts frame pacing to refresh rate and load, and remembers size and position in `results/4M-window.properties`. Drag the border or double-click the title bar. The agent uses a separate pointer.

| Key | Action |
|---|---|
| F1 to F4 | Choose target speed from 1× through 4×. Rendering, inference and communication affect actual speed. |
| F5 | Pause or resume. When a command is pending you can inspect the next move. |
| F6 | Advance one command and pause after the reply. This may be a target selection or confirmation. |
| F7 | Toggle automatic pauses at card rewards. Press F5 to continue. |

When upgrading, extract into a new folder and repeat option 3. After a Git update with an existing sandbox, refresh the toolkit with `python scripts/bootstrap.py --bridge` in the project environment before option 4.

After 12 turns with no new low for enemy HP the live driver may sample an action to break a stall. It stops on a state mismatch and caps each fight at 100 turns and each run at 4,096 decisions. **The sandbox profile resets.** Keep saves outside `steam/sandbox/` and never link it to the original game. See `results/4M实战记录.csv` and `results/online-*.audit.json`. Incomplete audits are marked separately. Keep raw logs and configuration local.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No Python 3.12 | Install uv and reopen the terminal, or verify `py -3.12 --version`. Extract to a fresh folder if an incompatible environment exists. |
| Download or hash error | Retry. Keep a copy of an incorrect file and move it aside for inspection. Place manual downloads under `downloads/` with unchanged names and rerun verification. See [models](../config/releases.json) and [sources](../config/sources.json). |
| Missing `sts_env` or `sts_replay.exe` | Run `.\setup-windows.cmd --no-pause --rebuild`. Use the project interpreter. Set `$env:JOBS = '1'` first if memory is low. |
| Steam library or version error | Check both `common\SlayTheSpire` and `workshop\content\646570`. See `vendor/toolkit/sts.config.json`. Configure a fresh directory when changing libraries. |
| A live run reports DIFF | Keep the log. Run `--protocol` with the same model and decimal seed. Share the version, seed, first mismatch and a redacted summary. Keep private files local. |
| No local setup available | Open the [online explorer](https://ahzyang.github.io/SpireNet-STS1/?lang=en) or download the [standalone HTML](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220/SpireNet-explorer.html). |
