"""Offline, deterministic validation of the matched 5090 trials. No CUDA imports."""

from pathlib import Path
from statistics import mean, median
import json, ast, math

DIR = Path(__file__).resolve().parents[1] / "results" / "dual100"
BASE = 119_226_368
START = 1532
STRIDE = 304 * 256
WARM = 2
N = 10
ORDER = "a1 b1 c1 d1 d2 c2 b2 a2 e1 f1 g1 g2 f2 e2".split()
LABELS = dict(
    a="previous",
    b="residual",
    c="buffered",
    d="buffered_56",
    e="buffered_io",
    f="buffered_56_io",
    g="assisted_io",
)
FIELDS = [
    "input_s",
    "decision_s",
    "env_s",
    "result_s",
    "finish_s",
    "staging_s",
    "collect_s",
    "learn_s",
    "wait_s",
    "approx_kl",
    "grad_norm",
]


def flags(k):
    if k in ("h", "i", "j", "k", "l", "m", "n"):
        return dict(
            bf16_residual=True,
            fast_rollout=True,
            tight_step=False,
            packed_save=True,
            assist_actor=k in "jkln",
            bucket_step=True,
            micro=512 if k in "mn" else 384 if k in "il" else 256,
            shard_percent={"j": 25, "k": 40, "l": 35, "n": 25}.get(k, 0),
        )
    return dict(
        bf16_residual=k != "a",
        fast_rollout=k in "cdefg",
        tight_step=k in "df",
        packed_save=k in "efg",
        assist_actor=k == "g",
    )


def trial(folder, tag):
    k = tag[0]
    lines = (folder / (tag + ".log")).read_text(encoding="utf8").splitlines()
    assert [int(s.split()[2]) for s in lines if " physical " in s] == [4, 5]
    assert lines[0] in (
        "GPU pair: authorized-shared-scheduler",
        "GPU pair: same-process",
        "GPU pair: distributed-launcher",
    )
    line = next(s for s in lines if s.startswith("parameters "))
    assert "parameters 4262070 start 1532 " in line
    cfg = ast.literal_eval(line[line.index("{") :])
    assert cfg["run"] == "dual100_" + tag and cfg["resume"] == "longrun/dual100/source.pt"
    assert cfg["size"] == "4m-ref" and cfg["seed"] == 431 and cfg["s36"] and cfg["campaign"]
    assert cfg["bf16"] and cfg["graph_step"] and cfg["async_pair"] and cfg["graphs"] and cfg["pipeline"]
    assert cfg["gpu_mib"] == 4096 and cfg["yield_ratio"] == 0.35 and cfg["actor_gpu"] == 1
    assert (
        cfg["envs"],
        cfg["horizon"],
        cfg["batch"],
        cfg["micro"],
        cfg["lr"],
        cfg["epochs"],
        cfg["save_every"],
    ) == (304, 256, 8192, 256, 0.00014, 1, 2)
    assert all(cfg.get(key, False) == v for key, v in flags(k).items())
    rows = [json.loads(v) for v in (folder / (tag + ".jsonl")).read_text().splitlines()]
    assert len(rows) == N == cfg["updates"]
    for i, r in enumerate(rows, 1):
        assert r["update"] == START + i and r["steps"] == BASE + i * STRIDE
        assert r["actor_version"] == START + max(0, i - 2) and r["actor_count"] == 304
        assert r["gpu_count"] == 2 and r["async_pair"] and r["graph_step"] and not r["fp8"]
        assert all(r.get(key, False) == v for key, v in flags(k).items())
        assert r["minibatches"] == 10 and r["mix"] == {"0": 0.4, "1": 0.3, "2": 0.2, "10": 0.1}
        assert 0 < r["gpu_peak_mib"] <= 4096 and 0 < r["actor_gpu_mib"] <= 4096
        assert 0 <= r["approx_kl"] < 0.03 and all(
            math.isfinite(r[field]) for field in FIELDS + ["loss", "critic", "policy"]
        )
        assert r["short_rows"] + r["wide_rows"] + r["dynamic_rows"] == STRIDE
        assert (0 < r.get("assisted_rows", 0) <= STRIDE // 4) == (k == "g")
    dur = [round(b["active_s"] - a["active_s"], 3) for a, b in zip(rows[WARM - 1 :], rows[WARM:])]
    wall = float((folder / (tag + ".wall")).read_text())
    sec = sum(dur)
    assert min(dur) > 0 and sec < wall
    t = rows[WARM:]
    m = {key: round(mean(r[key] for r in t), 6) for key in FIELDS}
    m["cpu_s"] = round(sum(m[key] for key in ("input_s", "env_s", "result_s", "finish_s")), 6)
    return dict(
        tag=tag,
        updates=N,
        samples=STRIDE * len(t),
        durations=dur,
        seconds=round(sec, 4),
        sps=round(STRIDE * len(t) / sec, 1),
        wall=round(wall, 4),
        peak=[max(r[x] for r in rows) for x in ["gpu_peak_mib", "actor_gpu_mib"]],
        cuts=sum(r["cut"] for r in rows),
        short_share=round(mean(r["short_rows"] / STRIDE for r in t), 5),
        assist_share=round(mean(r.get("assisted_rows", 0) / STRIDE for r in t), 5),
        **m,
    )


def summarize(keys="abcdefg", folder=DIR):
    t = [trial(folder, tag) for tag in ORDER if tag[0] in keys]
    groups = {}
    for k in keys:
        left, right = [x for x in t if x["tag"][0] == k]
        samples = left["samples"] + right["samples"]
        speed = samples / (left["seconds"] + right["seconds"])
        wall = (left["wall"] + right["wall"]) / 2
        run96 = wall + (96 - N) * STRIDE / speed
        m = {
            tag: round((left[tag] + right[tag]) / 2, 6)
            for tag in FIELDS + ["cpu_s", "short_share", "assist_share"]
        }
        groups[k] = dict(
            name=LABELS[k],
            sps=round(speed, 1),
            samples=samples,
            wall=round(wall, 3),
            median_interval=round(median(left["durations"] + right["durations"]), 4),
            peak=[max(x, y) for x, y in zip(left["peak"], right["peak"])],
            cuts=left["cuts"] + right["cuts"],
            estimated_sps_96=round(96 * STRIDE / run96, 1),
            estimated_h_100m=round(run96 / 96 / STRIDE * 1e8 / 3600, 4),
            **m,
        )
    for g in groups.values():
        g["throughput_gain_pct"] = round((g["sps"] / groups["a"]["sps"] - 1) * 100, 2)
        g["full_time_saving_pct"] = round((1 - g["wall"] / groups["a"]["wall"]) * 100, 2)
        for f in ("cpu_s", "decision_s", "collect_s", "learn_s"):
            g[f[:-2] + "_saving_pct"] = round((1 - g[f] / groups["a"][f]) * 100, 2)
    ranked = sorted(keys, key=lambda k: groups[k]["estimated_sps_96"], reverse=True)
    return dict(
        base=BASE, warmup=WARM, steps_per_trial=N * STRIDE, groups=groups, ranking=ranked, trials=t
    )


def verify_course(folder=DIR):
    """Audit only the requested post-benchmark steps, including restarts and yields."""
    start, finish = (json.loads((folder / f"{name}.json").read_bytes()) for name in ("start", "complete"))
    rows = [json.loads(l) for l in (folder / "main.jsonl").read_text(encoding="utf8").splitlines()]
    slices = [json.loads(l) for l in (folder / "slices.jsonl").read_text(encoding="utf8").splitlines()]
    assert all(finish[k] == v for k, v in start.items())
    assert finish["step_end"] == start["step"] + 1285 and len(rows) == 1285
    assert finish["actual"] == start["target"] == start["samples"] + 100_000_000
    pairs = []
    for entry in slices:
        if folder.name == "dual100c":
            assert entry["variant"] in start["ranking"]
        if folder.name == "dual100b":
            assert entry["variant"] == "e"
        if entry["gpus"]:
            assert len(entry["gpus"]) == len(set(entry["gpus"])) == 2 and set(entry["gpus"]) <= {4, 5, 6}
            pairs.append(entry["gpus"])
    assert pairs
    expected = start["samples"]
    for i, r in enumerate(rows, 1):
        n = 304 if i <= 1270 else 303
        if folder.name == "dual100c":
            assert r["graph_step"] and all(r[k] == v for k, v in flags(start["winner"]).items())
        if folder.name == "dual100b":
            assert r["graph_step"] and all(r[k] == v for k, v in flags("e").items())
        expected += n * 256
        assert r["update"] == start["step"] + i and r["steps"] == expected and r["actor_count"] == n
        assert (
            r["async_pair"]
            and r["gpu_count"] == 2
            and 0 < r["actor_gpu_mib"] <= 4096
            and 0 < r["gpu_peak_mib"] <= 4096
        )
        assert all(math.isfinite(r[k]) for k in FIELDS + ["loss"])
        assert r["actor_version"] in (r["update"] - 1, r["update"] - 2)
        assert 0 < r["minibatches"] <= 10
        if r["minibatches"] == 10:
            assert r["short_rows"] + r["wide_rows"] + r["dynamic_rows"] == n * 256
    assert expected == finish["actual"]
    return dict(
        samples=expected - start["samples"],
        updates=len(rows),
        optimizer_steps=sum(r["minibatches"] for r in rows),
        wall_sps=round((expected - start["samples"]) / finish["elapsed_s"], 1),
        elapsed_seconds=finish["elapsed_s"],
        active_sps=finish["effective_sps"],
        median_learning_s=round(median(r["learn_s"] for r in rows), 4),
        median_collection_s=round(median(r["collect_s"] for r in rows), 4),
        memory_mib=[max(r[k] for r in rows) for k in ("gpu_peak_mib", "actor_gpu_mib")],
        physical_pairs=sorted(set(",".join(map(str, pair)) for pair in pairs)),
        attempts=len(slices),
        completed_slices=sum(s["code"] == 0 for s in slices),
        active_yields=sum(s["code"] == 75 and bool(s["gpus"]) for s in slices),
        launch_waits=sum(s["code"] == 75 and not s["gpus"] for s in slices),
        variants=sorted(set(s["variant"] for s in slices if s["gpus"])),
        invalid_numeric_values=0,
    )


if __name__ == "__main__":
    report = summarize()
    if (DIR / "complete.json").is_file():
        actual = verify_course()
        print(actual)
        (DIR / "actual.json").write_text(
            json.dumps(actual, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    (DIR / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    for k in report["ranking"]:
        v = report["groups"][k]
        print(
            k, v["name"], v["sps"], v["estimated_sps_96"], v["wall"], v["peak"], v["throughput_gain_pct"]
        )
