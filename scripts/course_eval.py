"""Fixed CPU-only panels for each 30-minute training milestone. Independent of training RNG."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import hashlib, time, json, sys, multiprocessing
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
N = 512
CAP = 4096
SEED = 62_000_000
PANEL_VERSION = "A0+A10/512/62000000/cpu32/g1/v1"


def part(payload):
    import torch
    from spire1.evaluate import play
    from spire1.train import restore

    path, start, asc = payload
    torch.set_num_threads(4)
    net, ck = restore(path)
    assert not ck["args"]["text"] and ck["args"]["hero"] == "ironclad"
    eps = play(net, list(range(start, start + 128)), "ironclad", asc, cap=CAP, greedy=True, guard=False)
    return [(r["seed"], r["floor"], r["act"], int(r["won"]), int(r["truncated"]), r["steps"]) for r in eps]


def atomic(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def evaluate(path):
    import torch

    start = time.monotonic()
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if path.name.startswith("milestone-"):
        assert ck["samples"] // 100_000_000 == int(path.stem.split("-")[1])
    else:
        assert ck["panel"] == int(path.stem.split("-")[1])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    out = dict(
        version=PANEL_VERSION,
        run=ck["args"]["run"],
        step=ck["step"],
        samples=ck["samples"],
        panel=ck["panel"],
        active_s=ck["active_s"],
        kick_factor=ck.get("kick_factor", None),
        focus=ck["focus"],
        sha256=digest,
        seed=SEED,
        n=N,
        cap=CAP,
        mode="greedy",
        dev={},
    )
    jobs = [(path, SEED + i, asc) for asc in (0, 10) for i in range(0, N, 128)]
    # Low-priority workers. No CUDA contexts in the parent or child processes.
    with ProcessPoolExecutor(max_workers=int(os.environ.get("S49_EVAL_WORKERS", "8")), mp_context=multiprocessing.get_context("spawn")) as pool:
        chunks = list(pool.map(part, jobs))
    for a in (0, 10):
        rows = [r for j, chunk in zip(jobs, chunks) if j[2] == a for r in chunk]
        assert [r[0] for r in rows] == list(range(SEED, SEED + N))
        out["dev"][str(a)] = dict(
            wins=sum(r[3] for r in rows),
            rate=sum(r[3] for r in rows) / N,
            floor=sum(r[1] for r in rows) / N,
            best=max(r[1] for r in rows),
            act2=sum(r[2] >= 2 for r in rows),
            act3=sum(r[2] >= 3 for r in rows),
            cuts=sum(r[4] for r in rows),
            steps=sum(r[5] for r in rows),
        )
        out["traces" + str(a)] = rows
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    out["elapsed"] = round(time.monotonic() - start, 2)
    out["finished"] = time.time()
    atomic(path.with_suffix(".json"), out)
    print("validated", path.stem, out["samples"], out["dev"], out["elapsed"], flush=True)
    return out


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
