"""Bounded GPU allocation for a single long STS1 course. Run via tmux under nice.
The evaluator can request a checkpointed stage switch using DRAIN.
"""

from pathlib import Path
import os, sys, subprocess, fcntl, time, json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from scripts.gpu_job import status
from scripts.gpu_pair import best_pair
from spire1.devices import ALLOWED, MAX_CARDS

BASE = ROOT / "longrun"


def training_limit(student, graphs):
    limit = min(MAX_CARDS, 2 if student or not graphs else len(ALLOWED))
    if (BASE / "ONE_GPU").exists():
        return 1
    cap = BASE / "MAX_CARDS"
    if cap.is_file():
        limit = min(limit, max(1, int(cap.read_text().strip())))
    return limit


def graph_flags(count, student, graphs, prefetch, single="original", dual=False):
    if not graphs:
        return []
    if student:
        return ["--graphs"]
    flags = ["--graphs", "--graph-step"]
    if count == 1 and single in ("compact", "residual"):
        flags.append("--compact-step")
        if single == "residual":
            flags.append("--bf16-residual")
    if count == 2 and prefetch:
        flags.append("--async-pair")
        if dual:
            flags.extend(["--bf16-residual", "--fast-rollout", "--packed-save"])
    return flags


def checkpoint(run):
    import torch

    last = run / "latest.pt"
    if not last.is_file():
        last = run / "initial.pt"
    ck = torch.load(last, weights_only=True, map_location="cpu", mmap=True) if last.exists() else None
    step = ck["step"] if ck else 0
    log = run / "train.jsonl"
    if log.exists():
        # The trainer appends metrics before replacing the checkpoint.
        with log.open("rb+") as f:
            f.seek(0, 2)
            if step == 0:
                f.truncate(0)
            elif f.tell():
                f.seek(max(0, f.tell() - 4096))
                lastline = f.read().splitlines()[-1]
                if not lastline.endswith(b"}") or json.loads(lastline)["update"] != step:
                    f.seek(0)
                    for i in range(1, step + 1):
                        if json.loads(f.readline())["update"] != i:
                            raise RuntimeError("history mismatch")
                    f.truncate(f.tell())
    # Recover a snapshot if a GPU yield interrupted the few milliseconds between renames.
    if ck and step:
        p = ck["course"]["panel"]
        if p and not (run / f"panel-{p:06}.pt").exists() and not (run / f"panel-{p:06}.json").exists():
            part = run / f"panel-{p:06}.recover"
            torch.save(
                dict(
                    args=ck["args"],
                    ema=ck["ema"],
                    engine=ck["engine"],
                    step=step,
                    samples=ck["samples"],
                    active_s=ck["course"]["clock"],
                    focus=ck["course"]["focus"],
                    kick_factor=(
                        1.0
                        if ck.get("kick_release") is None
                        else max(0.0, 1.0 - (step - ck["kick_release"]) / ck["args"]["fade"])
                    ),
                    panel=p,
                ),
                part,
            )
            part.replace(run / f"panel-{p:06}.pt")
    return last if ck else None, step


def launch(student):
    run = ROOT / "checkpoints" / ("course19" if student else "course4")
    run.mkdir(exist_ok=True)
    cooldown = {}
    # Keep single-GPU memory pressure from slowing down subsequent multi-GPU slices.
    micro_by_count = {1: 64 if student else 128, 2: 64 if student else 256, 3: 256}
    fails = 0
    graphs = True
    prefetch = True
    single_enabled = True
    dual_enabled = True
    while not (run / "DRAIN").exists():
        if (BASE / "PAUSE").is_file():
            time.sleep(20)
            continue
        if (ROOT / "checkpoints" / "course4" / "DRAIN").exists() and not student:
            break
        cooldown = {k: v for k, v in cooldown.items() if v > time.monotonic()}
        try:
            cards = [
                v
                for v in status().values()
                if v["index"] in ALLOWED
                and v["index"] not in cooldown
                and v["free"] >= 15000
                and len(v["pids"]) <= 1
                and v["load"] < 75
            ]
        except (OSError, subprocess.SubprocessError):
            time.sleep(20)
            continue
        if not cards:
            time.sleep(15)
            continue
        limit = training_limit(student, graphs)
        count = min(len(cards), limit)
        if count == 2 and not best_pair(cards):
            print("No compatible GPU pair. Using one card until the next check.", flush=True)
            count = 1
        micro = micro_by_count[count]
        resume, step = checkpoint(run)
        # Refresh the assignment after a slice. Shorter first slice to check health.
        steps = (32 if student else 96) if step else (8 if student else 32)
        if count < limit:
            steps = min(steps, 16)
        cmd = [
            sys.executable,
            "-u",
            "scripts/gpu_job.py",
            "--cards",
            str(count),
            *(["--fixed", ",".join(map(str, ALLOWED))] if count == 3 else []),
            "--",
            "--run",
            run.name,
            "--campaign",
            "--async",
            "--bf16",
            "--threads",
            "4",
            "--seed",
            "432" if student else "431",
            "--envs",
            "304",
            "--horizon",
            "256",
            "--batch",
            "8192",
            "--micro",
            str(micro),
            "--updates",
            str(steps),
            "--save_every",
            "2",
        ]
        # Re-read the single-GPU preference only between checkpointed slices.
        pref = BASE / "single_mode"
        single = pref.read_text().strip() if single_enabled and pref.is_file() else "original"
        choice = BASE / "dual_mode"
        dual = (
            dual_enabled
            and bool(resume)
            and choice.is_file()
            and choice.read_text().strip() == "buffered_io"
        )
        cmd += graph_flags(count, student, graphs, prefetch, single, dual)
        if student:
            cmd += ["--s49", "--teacher", "longrun/teacher.pt", "--size", "19m-ref"]
            if json.loads((BASE / "transition.json").read_text())["focus"]:
                cmd += ["--focus10"]
        else:
            cmd += ["--s36", "--size", "4m-ref", "--init-policy", "checkpoints/size4ctrl/policy.pt"]
        if resume:
            cmd += ["--resume", str(resume.relative_to(ROOT))]
        env = dict(os.environ, SPIRE_AVOID=",".join(map(str, cooldown)))
        print(
            time.strftime("%F %T"),
            run.name,
            "step",
            step,
            "requesting",
            count,
            "cards",
            "skip",
            list(cooldown),
            "micro",
            micro,
            flush=True,
        )
        lines = []
        with subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as job:
            for raw in job.stdout:
                print(raw, end="", flush=True)
                lines.append(raw)
                if len(lines) > 50:
                    lines.pop(0)
                if raw.startswith("Yielding GPU"):
                    cooldown[int(raw.split()[2])] = time.monotonic() + 600
            code = job.wait()
        if code == 0:
            fails = 0
            continue
        if code == 75:
            time.sleep(6)
            continue
        fails += 1
        msg = "".join(lines).lower()
        if (
            ("--async-pair" in cmd or "--compact-step" in cmd)
            and "non-finite" not in msg
            and any(
                reason in msg
                for reason in ("out of memory", "capture", "cuda graph", "does not fit the short graph")
            )
        ):
            # Reuse the last complete checkpoint, without relaxing resource limits.
            if "--packed-save" in cmd:
                dual_enabled = False
                print("Retry with the previous async pair and synchronous checkpoints", flush=True)
            elif "--compact-step" in cmd:
                single_enabled = False
                print("Retry with the original single-GPU BF16 pipeline", flush=True)
            else:
                prefetch = False
                print("Retry with the previous dual-GPU pipeline", flush=True)
        elif "out of memory" in msg and micro > 32:
            micro_by_count[count] = micro // 2
            print("retry with smaller microbatch", micro_by_count[count], flush=True)
        elif graphs and ("capture" in msg or "cuda graph" in msg) and "non-finite" not in msg:
            graphs = False
        elif "non-finite" in msg or fails >= 4:
            (BASE / "failed.txt").write_text(
                time.strftime("%F %T") + " " + run.name + " " + str(code) + "\n" + "".join(lines[-10:])
            )
            raise RuntimeError("trainer failed; preserved last committed checkpoint")
        time.sleep(15)
    print(time.strftime("%F %T"), run.name, "drained", flush=True)


def main():
    os.chdir(ROOT)
    BASE.mkdir(exist_ok=True)
    with (BASE / "train.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(False)
        if (BASE / "transition.json").is_file() and (BASE / "teacher.pt").is_file():
            launch(True)


if __name__ == "__main__":
    main()
