"""Validate matched short STS1 PPO trials and aggregate by training seed, then by game seed."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_panel import validate
from spire1.env import ENGINE
from spire1.evaluate import paired, report

BASE = ROOT / "results/transfer"
CK = ROOT / "checkpoints"
ARMS = {"scratch": "control", "blocks": "blocks", "pointer": "pointer"}
SEEDS = {620: "", 621: "b", 622: "c"}
START = 41700000
COUNT = 128
STEPS = 16384


def read(path):
    return json.loads(path.read_text("utf8"))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def episodes(path, name, steps):
    summary = read(path / "summary.json")
    assert summary["engine"] == ENGINE and summary["mode"] == "greedy" and summary["start"] == START
    assert summary["hero"] == "ironclad" and summary["asc"] == 0 and not summary["final_act"]
    assert summary["cap"] == 4096 and summary["commit_select"]
    metric = summary["models"][name]
    assert metric["samples"] == steps and metric["n"] == COUNT
    rows = [json.loads(line) for line in (path / (name + ".jsonl")).read_text("utf8").splitlines()]
    assert [r["seed"] for r in rows] == list(range(START, START + COUNT))
    assert all(metric[k] == v for k, v in report(rows).items())
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-initial", action="store_true", help="Verify initial.pt on the training host")
    a = p.parse_args()
    torch.set_num_threads(2)
    data = {stage: {mode: [] for mode in ARMS} for stage in ("before", "after")}
    out = {
        "engine": ENGINE,
        "hero": "ironclad",
        "asc": 0,
        "final_act": False,
        "policy": "greedy",
        "cap": 4096,
        "game_seed_start": START,
        "games_per_seed": COUNT,
        "samples_per_model": STEPS,
        "training_seeds": list(SEEDS),
        "runs": {},
        "summary": {},
    }
    common = None
    for seed, suffix in SEEDS.items():
        prefix = "x4init" + suffix
        baseline = None
        validate(BASE / ("x4zero" + suffix))
        for mode, arm in ARMS.items():
            run = "x4" + arm + suffix
            initfile = CK / prefix / (mode + ".pt")
            src = load(initfile)
            spec = src["transfer"]
            assert spec["seed"] == seed and spec["mode"] == mode and src["samples"] == 0
            assert digest(initfile) == read(initfile.with_suffix(".json"))["sha256"]
            if baseline is None:
                baseline = src["ema"]
            for k, v in src["ema"].items():
                if k not in spec["adapted"] and k not in spec["copied"]:
                    assert torch.equal(v, baseline[k]), (run, k)
            if a.verify_initial:
                initial = load(CK / run / "initial.pt")
                for k, v in src["ema"].items():
                    assert torch.equal(v, initial["model"][k]), (run, k)
            endfile = CK / run / "policy.pt"
            end = load(endfile)
            cfg = end["args"].copy()
            assert end["samples"] == STEPS and end["step"] == 16
            assert cfg.pop("seed") == seed and cfg.pop("run") == run
            assert Path(cfg.pop("init_policy")).as_posix() == initfile.relative_to(ROOT).as_posix()
            if common is None:
                common = cfg
            assert cfg == common and cfg["size"] == "4m-ref" and cfg["s36"] and cfg["device"] == "cpu"
            changes = [
                not torch.equal(v, src["ema"][k]) for k, v in end["ema"].items() if k.startswith("blocks.")
            ]
            assert len(changes) == 40 and all(changes)
            assert all(torch.isfinite(v).all() for v in end["ema"].values())
            validate(BASE / run)
            before = episodes(BASE / ("x4zero" + suffix), prefix + "_" + mode, 0)
            after = episodes(BASE / run, run + "_policy", STEPS)
            entry = {
                "seed": seed,
                "arm": mode,
                "initial_sha256": digest(initfile),
                "sha256": digest(endfile),
                "copied": spec["exact_values"],
                "total": spec["parameters"],
                "before": report(before),
                "after": report(after),
                "change": paired(before, after),
            }
            for stage, rows in [("before", before), ("after", after)]:
                if mode != "scratch":
                    entry[stage + "_vs_control"] = paired(data[stage]["scratch"][-1], rows)
                data[stage][mode].append(rows)
            out["runs"][run] = entry
    out["training"] = common
    # Keep each game seed together across all three training seeds. This interval
    # is conditional on those weight initializations, not an across-training CI.
    idx = np.random.default_rng(1587).integers(COUNT, size=(10000, COUNT))
    for stage, arms in data.items():
        part = out["summary"][stage] = {}
        for mode, jobs in arms.items():
            rows = [episode for job in jobs for episode in job]
            floors = np.array([[r["floor"] for r in j] for j in jobs], dtype=float)
            if mode == "scratch":
                base = floors
            delta = floors - base
            truncated = np.array([[r["truncated"] for r in j] for j in jobs], dtype=bool)
            if mode == "scratch":
                base_truncated = truncated
            complete = ~(truncated | base_truncated)
            part[mode] = dict(
                **report(rows),
                act2=sum(r["act"] >= 2 for r in rows),
                act3=sum(r["act"] >= 3 for r in rows),
                best=max(r["floor"] for r in rows),
                by_training_seed=floors.mean(1).tolist(),
                delta_per_seed=delta.mean(1).tolist(),
                delta=float(delta.mean()),
                complete_pairs=int(complete.sum()),
                delta_complete_pairs=float(delta[complete].mean()) if complete.any() else None,
                delta_complete_maps=float(delta[:, complete.all(0)].mean())
                if complete.all(0).any()
                else None,
                conditional_game_bootstrap95=np.quantile(
                    delta.mean(0)[idx].mean(1), [0.025, 0.975]
                ).tolist(),
            )
    (BASE / "comparison.json").write_bytes(json.dumps(out, indent=2).encode("utf8"))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
