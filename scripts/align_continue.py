"""Bounded CPU continuation from the six sealed 2M checkpoints, with paired 4M evaluation."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.align_eval import (
    ARMS,
    OUT,
    SEEDS,
    audit,
    evaluate,
    read,
    sha,
    snapshot,
    summarize,
)
from spire1.align_train import (
    EXTENDED_END,
    ORIGINAL_END,
    PARENTS,
    PER,
    decode,
    location,
    trial_name,
)

RESULT = OUT / str(EXTENDED_END)
MANIFEST = RESULT / "parents.json"
PAIRS = (
    ("continued", "steady", "comparison.json"),
    ("continued", "tuned", "tuned_vs_base.json"),
    ("steady", "tuned", "tuned_vs_steady.json"),
)
# Non-overlapping CPU sets on the two 96-core CPUs. No CUDA contexts.
CORES = {"continued": (32, 64, 112), "steady": (48, 128, 160), "tuned": (0, 80, 176)}


def dump(path, data):
    part = path.with_suffix(".part")
    part.write_bytes(json.dumps(data, indent=2, allow_nan=False).encode())
    part.replace(path)


def verify_source(orig, eval_ck):
    assert orig["samples"] == eval_ck["samples"] == ORIGINAL_END
    assert orig["step"] == eval_ck["step"] == ORIGINAL_END // PER
    for k in ("engine", "args", "history", "elapsed"):
        assert orig[k] == eval_ck[k], k
    for k, v in orig["ema"].items():
        assert torch.equal(v, eval_ck["ema"][k]), k
        assert torch.isfinite(orig["model"][k]).all(), k
    groups = orig["optimizer"]["param_groups"]
    assert groups[0]["ema_steps"] == ORIGINAL_END // orig["args"]["batch"]
    assert len(groups) == 3 and orig["rng"].numel() > 0
    for state in orig["optimizer"]["state"].values():
        assert torch.isfinite(state["exp_avg"]).all() and torch.isfinite(state["exp_avg_sq"]).all()


def seal():
    prev = read(OUT / str(ORIGINAL_END) / "comparison.json")
    assert prev["steps"] == ORIGINAL_END and not prev["paired"]["different_resume_points"]
    manifest = {"step": ORIGINAL_END, "end": EXTENDED_END, "from": PARENTS, "parent_sha256": {}}
    for seed in SEEDS:
        for arm in ARMS:
            d = location(arm, seed)
            c = audit(arm, seed, ORIGINAL_END)
            assert sha(snapshot(arm, seed, ORIGINAL_END)) == prev["by_seed"][str(seed)][arm]["sha256"]
            path = d / f"full{ORIGINAL_END}.pt"
            if not path.exists():
                src = d / "latest.pt"
                part = path.with_suffix(".part")
                shutil.copyfile(src, part)
                assert sha(part) == sha(src)
                verify_source(decode(part), c)
                part.replace(path)
            verify_source(decode(path), c)
            manifest["parent_sha256"][d.name] = sha(path)
    if MANIFEST.exists():
        assert read(MANIFEST) == manifest
    else:
        dump(MANIFEST, manifest)
    print("sealed", len(manifest["parent_sha256"]), "complete step-2000000 states", flush=True)


def execute(arm, seed):
    core = CORES[arm][seed - SEEDS[0]]
    command = ["taskset", "-c", f"{core}-{core + 15}", sys.executable, "-u"]
    train = [
        "-m",
        "spire1.align_train",
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--threads",
        "16",
        "--device",
        "cpu",
        "--until",
        str(EXTENDED_END),
    ]
    score = ["scripts/align_continue.py", "--evaluate", arm, "--seed", str(seed)]
    file = ROOT / "logs" / (trial_name(arm, seed) + ".log")
    with file.open("a", encoding="utf8") as log:
        for args in (train, score):
            job = subprocess.run(
                command + args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
            if job.returncode:
                raise RuntimeError(f"process failed for {arm} {seed}: see {file.name}")
    return arm, seed


def verify():
    manifest = read(MANIFEST)
    assert manifest["from"] == PARENTS
    for seed in SEEDS:
        for arm, src in PARENTS.items():
            c = audit(arm, seed, EXTENDED_END)
            assert c["args"]["parent_hash"] == manifest["parent_sha256"][trial_name(src, seed)]
            assert all(row["device"] == "cpu" for row in c["history"])
            assert [
                r["step"] for r in c["history"] if r["step"] > ORIGINAL_END // PER and r["resumed"]
            ] == [ORIGINAL_END // PER + 1]
    for i, (left, right, name) in enumerate(PAIRS):
        summarize(EXTENDED_END, i < 2, (left, right), name)
        assert read(RESULT / name)["paired"]["different_resume_points"] == []
    print("complete", EXTENDED_END, flush=True)


def run():
    import fcntl

    RESULT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "logs" / "align_extension.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = time.monotonic()
    state = RESULT / "state.json"
    print("waiting for verified 2M comparison", flush=True)
    dump(state, {"phase": "waiting", "until": EXTENDED_END})
    try:
        while not (OUT / str(ORIGINAL_END) / "comparison.json").exists():
            if time.monotonic() - start > 4 * 3600:
                raise RuntimeError("2M comparison not available after 4 h")
            time.sleep(15)
        seal()
        completed = []
        dump(state, {"phase": "running", "verified": completed})
        with ThreadPoolExecutor(max_workers=9) as pool:
            jobs = [pool.submit(execute, a, s) for a in PARENTS for s in SEEDS]
            for item in as_completed(jobs):
                arm, seed = item.result()
                completed.append(trial_name(arm, seed))
                print("verified", arm, seed, flush=True)
                dump(state, {"phase": "running", "verified": completed})
        verify()
        dump(state, {"phase": "complete", "verified": completed})
    except Exception as e:
        dump(state, {"phase": "error", "details": str(e)})
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--run", action="store_true")
    choices.add_argument("--verify", action="store_true")
    choices.add_argument("--evaluate", choices=PARENTS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    torch.set_num_threads(8 if a.evaluate else 2)
    if a.run:
        run()
    elif a.evaluate:
        if a.seed is None:
            parser.error("--evaluate requires --seed")
        evaluate(a.evaluate, a.seed, EXTENDED_END)
    else:
        verify()


if __name__ == "__main__":
    main()
