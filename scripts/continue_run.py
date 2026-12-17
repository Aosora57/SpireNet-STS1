"""Resume a released STS1 S36 checkpoint under a fresh local run name."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def recipe(gpus, mode):
    args = [
        "--s36",
        "--size",
        "4m-ref",
        "--campaign",
        "--seed",
        "431",
        "--threads",
        "4",
        "--save_every",
        "2",
    ]
    if not gpus:
        return args + [
            "--device",
            "cpu",
            "--envs",
            "16",
            "--horizon",
            "8",
            "--batch",
            "128",
            "--micro",
            "64",
        ]
    args += [
        "--async",
        "--bf16",
        "--graphs",
        "--graph-step",
        "--bf16-residual",
        "--envs",
        "304",
        "--horizon",
        "256",
        "--batch",
        "8192",
    ]
    if len(gpus) == 1:
        return args + ["--micro", "128", "--compact-step"]
    args += [
        "--async-pair",
        "--fast-rollout",
        "--packed-save",
        "--profile-rollout",
        "--micro",
        "512" if mode in ("m", "n") else "384" if mode in ("i", "l") else "256",
    ]
    if mode != "e":
        args += ["--bucket-step"]
    share = {"j": 25, "k": 40, "l": 35, "n": 25}.get(mode)
    if share:
        args += ["--assist-actor", "--shard-percent", str(share)]
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Use resume-*.pt or latest.pt, not policy-*.pt")
    p.add_argument("--run", required=True, help="New local run directory under checkpoints/")
    p.add_argument("--updates", type=int, default=1)
    p.add_argument(
        "--gpus", help="One or two assigned Linux GPU indices, e.g. 0,1. Default is a CPU smoke test."
    )
    p.add_argument("--mode", choices=list("ehijklmn"), help="Two-GPU recipe, default l. See TEAM_GUIDE.md")
    a = p.parse_args()
    if a.updates < 1 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", a.run):
        p.error("Use a simple run name and a positive update count")
    ck = a.checkpoint.resolve(strict=True)
    out = ROOT / "checkpoints" / a.run
    if out.exists() and any(out.iterdir()) and (out / "latest.pt").resolve() != ck:
        p.error("A nonempty run may only continue its own latest.pt. Choose a fresh --run.")
    gpus = []
    if a.gpus is not None:
        if not sys.platform.startswith("linux") or not re.fullmatch(r"[0-9]+(,[0-9]+)?", a.gpus):
            p.error("Supply one or two physical Linux GPU indices")
        gpus = [int(i) for i in a.gpus.split(",")]
        if len(set(gpus)) != len(gpus):
            p.error("Duplicate device")
    if a.mode is None:
        a.mode = "l" if len(gpus) == 2 else "e"
    if a.mode != "e" and len(gpus) != 2:
        p.error("Two GPUs are required for the bucketed modes")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(2)
    start = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
    if not {"model", "ema", "optimizer", "rng", "course", "samples", "step"}.issubset(start):
        p.error("This is a policy export. Download the full resume checkpoint.")
    if start["args"]["size"] != "4m-ref" or not start["args"]["campaign"] or start["args"]["seed"] != 431:
        p.error("Expected the released S36 4M Ironclad course")
    base, step = start["samples"], start["step"]
    del start
    cmd = [sys.executable, "-u"]
    if gpus:
        os.environ["SPIRE_PUBLIC_GPUS"] = ",".join(map(str, gpus))
        cmd += [
            "scripts/gpu_job.py",
            "--cards",
            str(len(gpus)),
            "--idle-only",
            "--fixed",
            os.environ["SPIRE_PUBLIC_GPUS"],
            "--",
        ]
    else:
        cmd += ["-m", "spire1.train"]
    cmd += ["--resume", str(ck), "--run", a.run, "--updates", str(a.updates), *recipe(gpus, a.mode)]
    code = subprocess.call(cmd, cwd=ROOT)
    if code == 75:
        print("GPU unavailable or yielded. Check for a newer latest.pt before resuming.", file=sys.stderr)
    if code:
        sys.exit(code)
    final = torch.load(out / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
    expected = base + a.updates * (304 * 256 if gpus else 16 * 8)
    if final["samples"] != expected or final["step"] != step + a.updates:
        raise RuntimeError("Unexpected progress. Inspect the latest checkpoint.")
    print(f"Verified {base:,} -> {expected:,} environment steps, checkpoint {out / 'latest.pt'}")


if __name__ == "__main__":
    main()
