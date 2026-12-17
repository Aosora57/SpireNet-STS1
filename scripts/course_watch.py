"""Fixed-seed development measurements, plateau test, stage hand-off and distillation release.
This process is CPU-only. All training is owned by course_train.py.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import time, sys, hashlib, json, shutil, traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.course_eval import atomic, evaluate, PANEL_VERSION, N

BASE = ROOT / "longrun"
MAIN = ROOT / "checkpoints/course4"
BIG = ROOT / "checkpoints/course19"


def compact(record):
    return {k: v for k, v in record.items() if not k.startswith("traces")}


def smooth(rows, asc="10"):
    return sum(r["dev"][asc]["wins"] for r in rows) / (N * len(rows))


def window(rows):
    """Three measurements at each endpoint, nine active hours apart."""
    if len(rows) < 21:
        return {"met": False, "reason": "collecting"}
    rr = rows[-21:]
    if any(not r["focus"] for r in rr):
        return {"met": False, "reason": "curriculum"}
    if any(
        r["panel"] != rr[0]["panel"] + i or r["n"] != N or r["version"] != PANEL_VERSION
        for i, r in enumerate(rr)
    ):
        return {"met": False, "reason": "nonconsecutive"}
    lo, hi = rr[:3], rr[-3:]
    spans = [b["active_s"] - a["active_s"] for a, b in zip(lo, hi)]
    if not all(abs(t - 32400) < 180 for t in spans):
        return {"met": False, "reason": "timing"}
    if any(r["dev"]["10"]["cuts"] > N * 0.01 for r in lo + hi):
        return {"met": False, "reason": "truncations"}
    before = smooth(lo)
    after = smooth(hi)
    # Both endpoint means must be nontrivial. Severe declines are not stable plateaus.
    gain = after - before
    peak = max(smooth(rr[i : i + 3]) for i in range(19))
    ok = min(before, after) >= 0.15 and abs(gain) < 0.01 and after >= peak - 0.02
    return dict(
        met=ok,
        reason="slow" if ok else "improving_or_unstable",
        old=before,
        new=after,
        gain_pp=gain * 100,
        peak=peak,
    )


def plateau(rows):
    if not rows or not rows[-1]["focus"]:
        return dict(ready=False, reason="curriculum")
    now = window(rows)
    prior = window(rows[:-1])
    return dict(**now, ready=now["met"] and prior["met"], prior=prior)


def read_rows(run):
    folder = BASE / run.name
    folder.mkdir(exist_ok=True)
    cached = folder / "history.json"
    rows = json.loads(cached.read_text()) if cached.exists() else []
    for p in sorted(run.glob("panel-*.json")):
        number = int(p.stem.split("-")[-1])
        if rows and number <= rows[-1]["panel"]:
            continue
        e = compact(json.loads(p.read_text()))
        assert e["version"] == PANEL_VERSION and e["panel"] == number and e["run"] == run.name
        rows.append(e)
        atomic(cached, rows)
    return rows


def freeze(run, row, name):
    path = run / ("panel-%06d.pt" % row["panel"])
    temp = BASE / (name + ".tmp")
    shutil.copyfile(path, temp)
    assert hashlib.sha256(temp.read_bytes()).hexdigest() == row["sha256"]
    temp.replace(BASE / (name + ".pt"))


def act(run, rows):
    if not rows:
        return
    row = rows[-1]
    report = dict(stage=run.name, last=row)
    if run == MAIN:
        test = plateau(rows)
        report["gate"] = test
        if test["ready"] and not (BASE / "transition.json").exists():
            teacher = max(rows[-3:], key=lambda r: (r["dev"]["10"]["wins"], r["dev"]["10"]["floor"]))
            freeze(MAIN, teacher, "teacher")
            atomic(
                BASE / "transition.json",
                dict(focus=True, teacher=teacher, teacher_rate=smooth(rows[-3:]), gate=test),
            )
        if (BASE / "transition.json").exists() and (BASE / "teacher.pt").exists():
            (MAIN / "DRAIN").touch(exist_ok=True)
    else:
        transition = json.loads((BASE / "transition.json").read_text())
        target = transition["teacher_rate"]
        eligible = len(rows) >= 3 and all(
            r["focus"] and r["dev"]["10"]["cuts"] <= N * 0.01 for r in rows[-3:]
        )
        rate = smooth(rows[-3:]) if eligible else 0.0
        report.update(target=target, student_rate=rate)
        if eligible and rate >= target - 0.01 and not (BIG / "KICK_RELEASE").exists():
            atomic(BASE / "release.json", dict(student=rate, target=target, panel=row["panel"]))
            (BIG / "KICK_RELEASE").touch()
        # Only an evaluation of the fully faded policy counts for completion.
        if (BIG / "KICK_RELEASE").exists() and row.get("kick_factor", 1.0) == 0 and rate >= target - 0.01:
            freeze(BIG, row, "student")
            atomic(BASE / "complete.json", report)
            (BIG / "DRAIN").touch()
    atomic(BASE / "last_eval.json", report)
    print(time.strftime("%F %T"), json.dumps(report), flush=True)


def next_panel(run):
    for path in sorted(run.glob("panel-*.pt")):
        if not path.with_suffix(".json").exists():
            return path
    return None


def main():
    import fcntl

    BASE.mkdir(exist_ok=True)
    lock = (BASE / "watch.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seen = None
    while True:
        try:
            if (BASE / "complete.json").exists():
                (BIG / "DRAIN").touch(exist_ok=True)
                return
            if (BASE / "transition.json").exists() and (BASE / "teacher.pt").exists():
                (MAIN / "DRAIN").touch(exist_ok=True)
            run = BIG if (MAIN / "DRAIN").exists() else MAIN
            pending = next_panel(run)
            if pending:
                print(time.strftime("%F %T"), "evaluating", pending.name, flush=True)
                evaluate(pending)
            keys = (run, len(list(run.glob("panel-*.json"))))
            if seen != keys:
                rows = read_rows(run)
                act(run, rows)
                seen = keys
            time.sleep(12)
        except Exception:
            traceback.print_exc()
            time.sleep(60)


if __name__ == "__main__":
    main()
