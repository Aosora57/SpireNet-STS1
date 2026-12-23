"""Independent fixed-seed A10 evaluation for the local AMD 19M recipe.

No training and no teacher release. Only --watch or --drain runs CPU inference.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics as stats
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training19 as base

INTERVAL = 10_000_000
SEEDS = list(range(62_000_000, 62_000_512))
HISTORY = ROOT / "results" / "a10_combo_1h_656m"
DEST = "a10_670m_to_1b"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    if not path.is_file():
        return
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def atomic(path, data, encoding="utf-8"):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data.encode(encoding))
    tmp.replace(path)


def store_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue(), "utf-8-sig")


def schedule(start, target, speed):
    """Use absolute boundaries even when the most recent rollout overshot one."""
    for mark in range((start // INTERVAL + 1) * INTERVAL, target + 1, INTERVAL):
        actual = math.ceil(mark / base.ROWS) * base.ROWS
        yield dict(target=mark, actual=actual, rounds=(actual-start)//base.ROWS,
                   hours_from_start=round((actual-start)/speed/3600, 3))


def wilson(k, n):
    p, z = k / n, 1.959964
    c = 1 + z*z/n
    m = (p + z*z/(2*n))/c
    d = (z/c) * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return round(100*(m-d), 3), round(100*(m+d), 3)


def panel(folder, expected_sha, expected_samples, engine):
    info = read(folder / "summary.json")
    key, = info["models"]
    model = info["models"][key]
    if (model["sha256"] != expected_sha or model["samples"] != expected_samples
            or info["engine"] != engine or info["asc"] != 10 or info["hero"] != "ironclad"
            or info["final_act"] or info["mode"] != "greedy" or info["cap"] != 4096
            or info["start"] != SEEDS[0] or model["n"] != len(SEEDS)):
        raise ValueError(f"Incompatible evaluation in {folder}")
    eps = list(records(folder / (key + ".jsonl")))
    if [e["seed"] for e in eps] != SEEDS or any(
        e["ascension"] != 10 or e["final_act"] or e["policy"] != key
        or e["steps"] != len(e["actions"]) or e["steps"] > 4096 for e in eps
    ):
        raise ValueError(f"Seed or trajectory mismatch in {folder}")
    wins = [int(e["won"] and not e["truncated"]) for e in eps]
    n, w = len(eps), sum(wins)
    cut = sum(e["truncated"] for e in eps)
    if model["wins"] != w or cut != model["cuts"]:
        raise ValueError("Evaluation counts disagree with individual games")
    low, high = wilson(w, n)
    act2 = sum(e["act"] >= 2 for e in eps)
    act3 = sum(e["act"] >= 3 for e in eps)
    bosses = Counter(r["encounter"] for e in eps for r in e["path"]
                     if r["room"] == "BOSS" and r["fought"])
    deaths = Counter(e["death"]["encounter"] for e in eps
                     if e["lost"] and not e["truncated"] and e["death"] and e["death"]["room"] == "BOSS")
    boss_rows = [dict(steps=expected_samples, boss=k, encounters=v, deaths=deaths[k],
                      death_pct=round(100*deaths[k]/v, 3)) for k, v in sorted(bosses.items())]
    def mean(fn):
        return round(stats.mean(fn(e) for e in eps), 4)
    row = dict(steps=expected_samples, n=n, wins=w, win_pct=100*w/n,
               ci_low=low, ci_high=high, avg_floor=mean(lambda e: e["floor"]),
               act2_pct=100*act2/n, act3_pct=100*act3/n,
               win_given_act3_pct=round(100*w/act3, 4) if act3 else None,
               cuts=cut, cut_pct=100*cut/n, avg_decisions=mean(lambda e: e["steps"]),
               deck_size=mean(lambda e: len(e["deck"])), potions=mean(lambda e: e["potions_used"]),
               avg_relics=mean(lambda e: len(e["relics"])), sha256=expected_sha)
    return row, wins, boss_rows


def add_paired(row, wins, ref):
    gains = sum(a < b for a, b in zip(ref, wins))
    losses = sum(a > b for a, b in zip(ref, wins))
    n, k = gains + losses, min(gains, losses)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k+1)) / 2**n)
    row.update(new_wins=gains, lost_wins=losses, change_pp=100*(gains-losses)/len(wins),
               mcnemar_p=round(p, 6))


def train_rows(folders):
    """Row times reset on resume. active_s is cumulative across sessions."""
    previous = None
    for run in folders:
        for row in records(run / "train.jsonl"):
            if row["mix"] != {"10": 1.0}:
                raise ValueError("Non-A10 training rows")
            seconds = None
            if previous:
                if (row["steps"] != previous["steps"] + base.ROWS
                        or row["pre_step"] != previous["ema_steps"]):
                    raise ValueError("Non-contiguous training log")
                seconds = row["active_s"] - previous["active_s"]
            previous = row
            keys = ("steps", "update", "ema_steps", "trained_rows", "games", "wins", "cut",
                    "floor_mean", "loss", "policy", "critic", "entropy", "grad_norm", "approx_kl",
                    "max_kl", "kick_kl", "kick_v_mse", "kick_factor", "lr_scale", "kl_stop",
                    "learn_s", "collect_s", "wait_s", "lag_steps", "gpu_peak_mib", "gpu_alloc_retries")
            result = {k: row[k] for k in keys}
            result.update(kl_stop=int(row["kl_stop"]), actual_lr=stats.mean(row["mb_lr"]),
                          wall_step_s=round(base.ROWS/seconds, 2) if seconds and seconds > 0 else None,
                          trained_s=round(row["trained_rows"]/seconds, 2) if seconds and seconds > 0 else None)
            yield result


def prepare(run, src, verified):
    """Fork only on an explicit request. Never replace an existing folder."""
    import torch
    import amd19
    with base.locked(src / "training.lock"):
        if run.exists() or sha(src / "latest.pt") != verified["latest"]["sha256"]:
            raise ValueError("Used destination or source no longer matches verified history")
        ck = base.inspect(src / "latest.pt")
        ck["args"]["run"] = run.name
        run.mkdir()
        tmp = run / "initial.tmp"
        torch.save(ck, tmp)
        del ck
        step, updates, _ = amd19.read_state(tmp, run.name)
        if (step, updates) != (verified["latest"]["step"], verified["latest"]["optimizer"]):
            raise ValueError("Incorrect fork counters")
        tmp.replace(run / "latest.pt")
        (run / "DRAIN").touch()
        print("Prepared paused copy", run, step, updates)


def anchors(history):
    v = read(history / "verification.json")
    pre = read(history / "plan.json")
    src = ROOT / "checkpoints" / pre["run"]
    engine = base.META["engine"]
    before = panel(history / "before", v["source_ema"], pre["samples"], engine)
    after = panel(history / "after", v["latest"]["policy_sha256"], v["latest"]["samples"], engine)
    return src, v, before, after


def evaluate(snapshot, folder):
    args = [sys.executable, "-u", "-m", "spire1.evaluate", str(snapshot),
            "--panel", "course", "--asc", "10", "--greedy", "--n", "512",
            "--batch", "128", "--threads", "4", "--device", "cpu", "--cap", "4096",
            "--out", str(folder)]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cpu.log").open("a", encoding="utf-8") as f:
        subprocess.run(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def active(run):
    if not (run / "training.lock").exists():
        return False
    try:
        with base.locked(run / "training.lock"):
            return False
    except SystemExit:
        return True


def render(out, pending, samples, ref, train, plan, speed, target):
    points, bosses, paired = [], [], [dict(seed=s) for s in SEEDS]
    for point, wins, boss in samples:
        add_paired(point, wins, ref)
        points.append(point)
        bosses.extend(boss)
        for r, win in zip(paired, wins):
            r[str(point["steps"])] = win
    store_csv(out / "a10.csv", points)
    store_csv(out / "boss.csv", bosses)
    store_csv(out / "paired.csv", paired)
    store_csv(out / "training.csv", train)
    store_csv(out / "schedule.csv", plan)
    meta = dict(points=points, plan=plan, speed=speed, target=target,
                pending=pending, bosses=bosses, train=train)
    data = json.dumps(meta, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
    atomic(out / "index.html", template.replace("/*__DATA__*/", data))
    print("Rendered", out / "index.html", "points", len(points), "queued", len(pending), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default=DEST)
    p.add_argument("--history", type=Path, default=HISTORY)
    p.add_argument("--target", type=int, default=1_000_000_000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Create a separate paused checkpoint")
    mode.add_argument("--watch", action="store_true", help="Evaluate queued EMA files until trainer stops")
    mode.add_argument("--drain", action="store_true", help="Evaluate pending snapshots once")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", a.run):
        p.error("Invalid run name")
    src, v, before, after = anchors(a.history)
    speed = read(a.history / "stability.json")["all"]["sps"]
    start = after[0]["steps"]
    if a.target <= start or a.target % INTERVAL:
        p.error("Target must be a future 10M boundary")
    run = ROOT / "checkpoints" / a.run
    out = ROOT / "results" / a.run / "curve"
    if run == src:
        p.error("Use a separate run")
    plan = list(schedule(start, a.target, speed))
    if a.prepare:
        prepare(run, src, v)
    if (a.watch or a.drain) and not (run / "latest.pt").exists():
        p.error("No training run to evaluate")
    out.mkdir(exist_ok=True, parents=True)
    with base.locked(out / "curve.lock"):
        cache = {}
        last = None
        while True:
            busy = active(run)
            queue, samples = [], [before, after]
            for item in plan:
                stem = f"curve-{item['target']:010d}"
                snapshot = run / (stem + ".pt")
                folder = out / stem
                if not snapshot.is_file():
                    continue
                if not (folder / "summary.json").is_file():
                    queue.append((snapshot, folder))
                    continue
                key = (stem, snapshot.stat().st_mtime_ns)
                if key not in cache:
                    cache[key] = panel(folder, sha(snapshot), item["actual"], base.META["engine"])
                samples.append(cache[key])
            log = run / "train.jsonl"
            state = (len(samples), len(queue), log.stat().st_size if log.exists() else 0)
            if state != last:
                render(out, [s.name for s, _ in queue], samples, after[1],
                       list(train_rows([src, run])), plan, speed, a.target)
                last = state
            if queue and (a.watch or a.drain):
                print("Evaluating", queue[0][0], flush=True)
                evaluate(*queue[0])
                continue
            if not a.watch or not busy:
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
