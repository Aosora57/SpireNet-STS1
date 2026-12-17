"""CPU-only A0 held-out comparison of matched training runs at 500k and 2M."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_panel import validate
from scripts.measure import PANELS, combine, measure
from spire1.align_train import (
    EXTENDED_END,
    ORIGINAL_END,
    PARENTS,
    PER,
    artifact,
    decode,
    group,
    location,
    parent_snapshot,
    scales,
    trial_name,
)
from spire1.env import ENGINE
from spire1.evaluate import paired, report

START = 42_550_000
COUNT = 512
CAP = 4096
PANELS["paired_alignment"] = (START, COUNT, CAP)
ARMS = ("base", "aligned")
SEEDS = (620, 621, 622)
CHECKS = (500_000, 2_000_000)
OUT = ROOT / "results/alignment"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def key(arm, seed, steps):
    return f"{trial_name(arm, seed)}_step{steps}"


def folder(arm, seed, steps):
    return OUT / str(steps) / trial_name(arm, seed)


def snapshot(arm, seed, steps):
    return location(arm, seed) / f"step{steps}.pt"


def read(p):
    return json.loads(p.read_bytes())


def audit(arm, seed, steps):
    path = snapshot(arm, seed, steps)
    init = artifact(arm, seed)
    src = decode(init)
    t = decode(path)
    cfg = t["args"]
    assert t["engine"] == ENGINE and cfg["init_hash"] == sha(init)
    assert cfg["size"] == "4m-ref" and cfg["seed"] == seed and cfg["arm"] == arm
    assert cfg["hero"] == "ironclad" and cfg["asc"] == 0 and not cfg["text"] and cfg["s36"]
    assert t["samples"] == steps == t["step"] * PER == len(t["history"]) * PER
    aligned = PARENTS.get(arm, arm) == "aligned"
    if arm in PARENTS:
        assert steps == EXTENDED_END
        base = decode(snapshot(PARENTS[arm], seed, ORIGINAL_END))
        assert t["history"][: ORIGINAL_END // PER] == base["history"]
        assert t["history"][ORIGINAL_END // PER]["resumed"]
        sealed = parent_snapshot(arm, seed)
        if sealed.exists():
            assert cfg["parent_hash"] == sha(sealed)
    for i, row in enumerate(t["history"]):
        assert row["samples"] == (i + 1) * PER and row["step"] == i + 1
        lo, hi = scales(i * PER, aligned, arm == "tuned")
        assert (row["lower_lr"], row["upper_lr"]) == (lo, hi)
        assert [dist > 0 for dist in row["delta_l2"]] == [lo > 0, hi > 0]
        assert np.isfinite([row[k] for k in ("loss", "grad_norm", "approx_kl", "floor")]).all()
    rates = scales(steps - PER, aligned, arm == "tuned")
    for k, v in t["ema"].items():
        assert torch.isfinite(v).all(), k
        if k.startswith("blocks."):
            assert torch.equal(v, src["ema"][k]) == (rates[group(k) - 1] == 0), (arm, seed, steps, k)
    return t


def evaluate(arm, seed, steps):
    dest = folder(arm, seed, steps)
    dest.mkdir(exist_ok=True, parents=True)
    if not (dest / "summary.json").exists():
        audit(arm, seed, steps)
        print("start evaluation", arm, seed, steps, flush=True)
        name = measure(snapshot(arm, seed, steps), "paired_alignment", "greedy", dest, 64, 1)
        assert name == key(arm, seed, steps)
        combine([name], dest)
    validate(dest)
    record = read(dest / "summary.json")
    assert record["models"][key(arm, seed, steps)]["n"] == COUNT
    marker = dest / "verified.json"
    tmp = dest / "verified.tmp"
    tmp.write_bytes(
        json.dumps(
            {
                "summary_sha256": sha(dest / "summary.json"),
                "episodes_sha256": sha(dest / (key(arm, seed, steps) + ".jsonl")),
            }
        ).encode()
    )
    tmp.replace(marker)


def episodes(arm, seed, steps, verify):
    dest = folder(arm, seed, steps)
    name = key(arm, seed, steps)
    if verify:
        validate(dest)
    verified = read(dest / "verified.json")
    assert verified["summary_sha256"] == sha(dest / "summary.json")
    assert verified["episodes_sha256"] == sha(dest / (name + ".jsonl"))
    rec = read(dest / "summary.json")
    assert rec["engine"] == ENGINE and rec["mode"] == "greedy" and rec["asc"] == 0
    assert rec["hero"] == "ironclad" and rec["commit_select"] and not rec["final_act"]
    assert rec["start"] == START and rec["cap"] == CAP
    assert rec["models"][name]["sha256"] == sha(snapshot(arm, seed, steps))
    rows = [json.loads(x) for x in (dest / (name + ".jsonl")).read_bytes().splitlines()]
    assert [r["seed"] for r in rows] == list(range(START, START + COUNT))
    assert all(row["policy"] == name and row["steps"] == len(row["actions"]) for row in rows)
    return rows


def metrics(rows):
    stats = report(rows)
    stats.update(
        median=float(np.median([r["floor"] for r in rows])),
        best=max(r["floor"] for r in rows),
        act2=sum(r["act"] >= 2 for r in rows),
        act3=sum(r["act"] >= 3 for r in rows),
        total_decisions=sum(r["steps"] for r in rows),
    )
    return stats


def summarize(steps, verify=False, arms=ARMS, report_name="comparison.json"):
    result = {
        "engine": ENGINE,
        "asc": 0,
        "role": "ironclad",
        "final_act": False,
        "mode": "greedy",
        "start": START,
        "n_map_seeds": COUNT,
        "cap": CAP,
        "seeds": list(SEEDS),
        "steps": steps,
        "arms": {},
        "by_seed": {},
    }
    allrows = {k: [] for k in arms}
    configs = []
    costs = {k: [] for k in arms}
    control, candidate = arms
    for seed in SEEDS:
        item = {}
        pairs = {}
        for arm in arms:
            trial = audit(arm, seed, steps)
            for phase in (100000, 250000):
                if verify:
                    audit(PARENTS.get(arm, arm), seed, phase)
            cfg = trial["args"]
            configs.append(
                {
                    k: cfg[k]
                    for k in (
                        "envs",
                        "horizon",
                        "batch",
                        "micro",
                        "lr",
                        "ema",
                        "epochs",
                        "s36",
                        "size",
                        "cap",
                    )
                }
            )
            rows = episodes(arm, seed, steps, verify)
            allrows[arm].extend(rows)
            pairs[arm] = rows
            costs[arm].append(trial["elapsed"])
            item[arm] = dict(
                **metrics(rows),
                sha256=sha(snapshot(arm, seed, steps)),
                init_hash=cfg["init_hash"],
                train_seconds=trial["elapsed"],
                updates=len(trial["history"]),
                train_devices=sorted({row["device"] for row in trial["history"]}),
                resumed_at=[r["samples"] - PER for r in trial["history"] if r["resumed"]],
            )
        item["delta"] = paired(pairs[control], pairs[candidate])
        if set(arms) == {"steady", "tuned"}:
            assert (
                decode(snapshot(control, seed, steps))["args"]["parent_hash"]
                == decode(snapshot(candidate, seed, steps))["args"]["parent_hash"]
            )
        result["by_seed"][seed] = item
    assert all(cfg == configs[0] for cfg in configs)
    result["training"] = configs[0]
    for arm, rows in allrows.items():
        result["arms"][arm] = dict(**metrics(rows), mean_active_seconds=float(np.mean(costs[arm])))
    delta = np.array(
        [
            [
                b["floor"] - a["floor"],
                100 * (int(b["won"]) - int(a["won"])),
                100 * (int(b["act"] >= 2) - int(a["act"] >= 2)),
                100 * (int(b["act"] >= 3) - int(a["act"] >= 3)),
            ]
            for a, b in zip(allrows[control], allrows[candidate], strict=True)
        ],
        dtype=float,
    ).reshape(len(SEEDS), COUNT, -1)
    complete = np.array(
        [
            not (a["truncated"] or b["truncated"])
            for a, b in zip(allrows[control], allrows[candidate], strict=True)
        ]
    ).reshape(len(SEEDS), COUNT)
    # Cluster by game seed so each repeated map is resampled only once per draw.
    clusters = delta.mean(0)
    rng = np.random.default_rng(881)
    draws = np.vstack([clusters[rng.integers(COUNT, size=(100, COUNT))].mean(1) for _ in range(100)])
    stats = {}
    for i, name in enumerate(("floor", "win_pp", "act2_pp", "act3_pp")):
        stats[name] = {
            "mean": float(clusters[:, i].mean()),
            "conditional_map_bootstrap95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
        }
    stats["complete_pairs"] = int(complete.sum())
    stats["floor_complete_pairs"] = float(delta[:, :, 0][complete].mean()) if complete.any() else None
    stats["seed_deltas"] = delta[:, :, 0].mean(1).tolist()
    stats["different_resume_points"] = [
        seed
        for seed, item in result["by_seed"].items()
        if item[control]["resumed_at"] != item[candidate]["resumed_at"]
    ]
    result["paired"] = stats
    dest = OUT / str(steps) / report_name
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(json.dumps(result, indent=2, allow_nan=False).encode())
    temp.replace(dest)
    print(steps, result["arms"], stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--steps", type=int, nargs="+", choices=CHECKS, default=list(CHECKS))
    p = parser.parse_args()
    torch.set_num_threads(p.threads)
    if (p.arm is None) != (p.seed is None):
        parser.error("arm and seed must be paired")
    for step in p.steps:
        if p.arm is not None:
            while p.watch and not snapshot(p.arm, p.seed, step).is_file():
                time.sleep(15)
            evaluate(p.arm, p.seed, step)
        else:
            while p.watch and not all(
                (folder(a, s, step) / "verified.json").is_file() for a in ARMS for s in SEEDS
            ):
                time.sleep(15)
            summarize(step, p.verify)


if __name__ == "__main__":
    main()
