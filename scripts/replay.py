"""Check a saved episode offline. Only --watch launches the private Steam game copy."""

import argparse
import os
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "vendor/toolkit"
SANDBOX = ROOT / "steam/sandbox"
os.environ.update(
    STS_CONFIG=str(TOOL / "sts.config.json"),
    STS_ENV_BUILD=str(ROOT / "build"),
    STS_REPLAY_EXE=str(ROOT / "build/sts_replay.exe"),
    PYTHONUTF8="1",
)
sys.path[:0] = [str(ROOT / "build"), str(TOOL), str(TOOL / "bindings")]
from sts_rl.replay import resimulate, check, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="?", type=Path, default=ROOT / "results/demo.json")
    p.add_argument("--index", type=int, default=0, help="Zero-based episode in a JSONL panel")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--delay", type=float, default=0.35)
    p.add_argument("--log", action="store_true")
    p.add_argument("--sim-only", action="store_true")
    a = p.parse_args()
    if a.watch and a.sim_only:
        p.error("choose --watch or --sim-only")
    if a.run.suffix == ".jsonl":
        with a.run.open(encoding="utf8") as f:
            run = json.loads(next(x for j, x in enumerate(f) if j == a.index))
    else:
        run = json.loads(a.run.read_text("utf8"))
    ep = resimulate(run, log=print if a.log else None)
    diffs = check(run, ep)
    if diffs or ep["actions"] != run["actions"]:
        raise RuntimeError(f"episode mismatch: {diffs}")
    print(summary(ep), flush=True)
    if a.sim_only:
        return 0
    from oracle import launch
    from verify import env_replay, playback

    if launch.TRUTH_ROOT.resolve() != SANDBOX.resolve() or SANDBOX.is_symlink():
        raise RuntimeError("Refusing to use a path outside the private copy")
    print("Game and mod files verified:", len(launch.verify_target()), flush=True)
    # Exercise the launcher config without starting Java or resetting any profile.
    with tempfile.TemporaryDirectory() as tmp:
        with (
            patch.object(launch, "appdata_dir", return_value=Path(tmp)),
            patch.object(launch, "write_display_config"),
        ):
            cfg = launch.write_communication_mod_config(["--port", "5555", "--token", "dryrun"])
            first = cfg.read_text("ascii").splitlines()[0].removeprefix("command=")
            if not json.loads('"' + first + '"').startswith(Path(sys.executable).as_posix() + " -I -u "):
                raise RuntimeError("launcher command did not round-trip")
    cm = env_replay.convert(run, check_module=True)
    if (
        cm["stop"] != "env_done"
        or len(cm["env_map"]) != len(ep["actions"])
        or len(cm["commands"]) != len(cm["sim"])
    ):
        raise RuntimeError(f"conversion stopped: {cm['stop']}")
    out = ROOT / "results" / f"{a.run.stem}-{a.index}.game.json"
    out.write_text(json.dumps(cm, separators=(",", ":")), encoding="utf8")
    print(
        f"{len(cm['env_map'])} actions converted into {len(cm['commands'])} commands. Profile {cm['profile']}.",
        flush=True,
    )
    if not a.watch:
        print("Offline verification complete. No game window started.")
        return 0
    trace = ROOT / "results" / ("live-" + str(time.time_ns()) + ".jsonl")
    return playback.main([str(out), "--delay", str(a.delay), "--out", str(trace)])


if __name__ == "__main__":
    sys.exit(main())
