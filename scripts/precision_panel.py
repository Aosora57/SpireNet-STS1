"""Independent CPU evaluation of the first checkpoint for each precision variant."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, hashlib, json, multiprocessing, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.course_eval import part, atomic
from spire1.evaluate import paired

SEED = 64_520_000
N = 512
DIR = ROOT / "results" / "fpcheck"


def evaluate(tag):
    import torch

    path = ROOT / "checkpoints" / ("fpcheck_" + tag) / "policy.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["args"]["run"] == "fpcheck_" + tag and ck["samples"] == 111_599_616
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        chunks = list(pool.map(part, [(path, SEED + i, 0) for i in range(0, N, 128)]))
    rows = [
        dict(seed=s, floor=f, act=a, won=w, truncated=t, steps=m)
        for chunk in chunks
        for s, f, a, w, t, m in chunk
    ]
    assert [r["seed"] for r in rows] == list(range(SEED, SEED + N))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    summary = dict(
        run=tag,
        samples=ck["samples"],
        sha256=digest,
        ascension=0,
        seed=SEED,
        n=len(rows),
        mean_floor=sum(r["floor"] for r in rows) / N,
        wins=sum(r["won"] for r in rows),
        cuts=sum(r["truncated"] for r in rows),
        act3=sum(r["act"] == 3 for r in rows),
    )
    print(json.dumps(summary), flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    atomic(DIR / (tag + ".panel.json"), dict(summary, rows=rows))


def compare(tags):
    records = {tag: json.loads((DIR / (tag + ".panel.json")).read_bytes()) for tag in tags}
    for tag, record in records.items():
        rows = record["rows"]
        assert record["run"] == tag and record["samples"] == 111_599_616
        assert record["ascension"] == 0 and record["n"] == N and record["seed"] == SEED
        assert [r["seed"] for r in rows] == list(range(SEED, SEED + N))
        assert record["mean_floor"] == sum(r["floor"] for r in rows) / N
        assert record["wins"] == sum(r["won"] for r in rows)
        assert record["cuts"] == sum(r["truncated"] for r in rows) == 0
    pairs = {
        f"{b}_minus_{a}": paired(records[a]["rows"], records[b]["rows"])
        for i, a in enumerate(tags)
        for b in tags[i + 1 :]
    }
    return dict(
        results=[{k: v for k, v in r.items() if k != "rows"} for r in records.values()], pairs=pairs
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("a1", "b1", "f1", "s1", "compare"))
    tag = p.parse_args().tag
    if tag == "compare":
        report = compare(["a1", "b1", "f1", "s1"])
        atomic(DIR / "evaluation.json", report)
        print(json.dumps(report, indent=2))
    else:
        evaluate(tag)
