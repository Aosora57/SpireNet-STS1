"""Single fixed measurement. Dev scores never use the sealed 74M panel.
--panel original retains the 256 games where the toggle bug was diagnosed.
"""

from pathlib import Path
import argparse, hashlib, sys, json, time
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from spire1.evaluate import play, report, paired
from spire1.env import ENGINE
from spire1.train import restore

PANELS = {
    "dev": (33_010_000, 64, 1024),
    "original": (73_000_000, 256, 4096),
    "fresh": (74_000_000, 256, 4096),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part(payload):
    source, threads, seeds, cap, mode = payload
    torch.set_num_threads(threads)
    net, _ = restore(source)
    return play(net, seeds, "ironclad", 0, cap=cap, greedy=mode != "sample", guard=mode == "guarded")


def measure(source, panel, mode, out, batch, workers=1):
    start, n, cap = PANELS[panel]
    seeds = list(range(start, start + n))
    net, ck = restore(source)
    assert ck["args"]["hero"] == "ironclad" and not ck["args"]["text"]
    key = ck["args"]["run"] + "_" + source.stem
    t = time.monotonic()
    eps = []
    if workers == 1:
        for i in range(0, n, batch):
            eps.extend(
                play(
                    net,
                    seeds[i : i + batch],
                    "ironclad",
                    0,
                    cap=cap,
                    greedy=mode != "sample",
                    guard=mode == "guarded",
                )
            )
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        jobs = [
            (source, torch.get_num_threads(), seeds[i : i + batch], cap, mode) for i in range(0, n, batch)
        ]
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for block in pool.map(part, jobs):
                eps.extend(block)
    for ep in eps:
        ep["policy"] = key
    scores = report(eps)
    scores.update(
        step=ck["step"],
        samples=ck["samples"],
        text=False,
        sha256=sha(source),
        median=float(np.median([e["floor"] for e in eps])),
        best=max(e["floor"] for e in eps),
        act2=sum(e["act"] >= 2 for e in eps),
        act3=sum(e["act"] >= 3 for e in eps),
        guarded_games=sum(e.get("stall_interventions", 0) > 0 for e in eps),
    )
    tmp = out / (key + ".tmp")
    with tmp.open("w", encoding="utf8") as fp:
        for ep in eps:
            fp.write(json.dumps(ep) + "\n")
    tmp.replace(out / (key + ".jsonl"))
    stat = dict(
        engine=ENGINE,
        mode=mode,
        panel=panel,
        start=start,
        cap=cap,
        hero="ironclad",
        asc=0,
        final_act=False,
        commit_select=True,
        device="cpu",
        batch=batch,
        models={key: scores},
        deltas={},
    )
    tmp.write_text(json.dumps(stat, indent=2), encoding="utf8")
    tmp.replace(out / (key + ".json"))
    print(panel, mode, key, "elapsed", round(time.monotonic() - t, 1), scores, flush=True)
    return key


def combine(keys, out):
    result = None
    for k in keys:
        stat = json.loads((out / (k + ".json")).read_text("utf8"))
        traj = [json.loads(x) for x in (out / (k + ".jsonl")).read_text("utf8").splitlines()]
        assert report(traj).items() <= stat["models"][k].items()
        if result is None:
            result = stat
            baseline = traj
        else:
            for field in (
                "engine",
                "panel",
                "mode",
                "hero",
                "asc",
                "cap",
                "start",
                "commit_select",
                "final_act",
                "device",
                "batch",
            ):
                assert stat[field] == result[field], field
            result["models"].update(stat["models"])
            result["deltas"][k] = paired(baseline, traj)
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("deltas", result["deltas"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--mode", choices=["greedy", "sample", "guarded"], default="greedy")
    p.add_argument("--weights", nargs="+", type=Path)
    p.add_argument("--combine", nargs="+")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--group", choices=["early", "transfer"])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = root / "results/s36" / ((a.group + "_" if a.group else "") + a.panel + "_" + a.mode)
    out.mkdir(exist_ok=True, parents=True)
    if a.weights:
        for file in a.weights:
            measure(file, a.panel, a.mode, out, a.batch, a.workers)
    if a.combine:
        combine(a.combine, out)


if __name__ == "__main__":
    main()
