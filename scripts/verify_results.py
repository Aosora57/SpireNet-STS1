"""Audit the published seed panels and step budgets without PyTorch or a GPU."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    def read(filename):
        return json.loads((folder / filename).read_bytes())

    start, end = read("start.json"), read("complete.json")
    summary = read("evaluation.json")
    records = [read(f"panel-{i:06d}.json") for i in (1, 2)]
    a, b = records
    assert (
        a["samples"] == start["samples"] == summary["start"]
        and b["samples"] == end["actual"] == summary["end"]
    )
    assert b["samples"] - a["samples"] == end["additional"] == 100_000_000
    assert b["step"] - a["step"] == 1285 and b["sha256"] == end["policy_sha256"]
    info = json.loads((ROOT / "config/releases.json").read_bytes())[str(b["samples"])]
    assert info["assets"]["resume"]["sha256"] == end["finish_sha256"]
    assert info["assets"]["policy"]["sha256"] == b["sha256"]
    print(folder.name, a["samples"], "->", b["samples"])
    for key in ("0", "10"):
        score = summary["ascensions"][key]
        for p in records:
            assert p["seed"] == 62000000 and p["n"] == 512 and p["mode"] == "greedy" and p["cap"] == 4096
            rows = p["traces" + key]
            assert [r[0] for r in rows] == list(range(62000000, 62000512))
            dev = p["dev"][key]
            assert dev["wins"] == sum(r[3] for r in rows) and dev["cuts"] == sum(r[4] for r in rows)
            assert dev["floor"] == sum(r[1] for r in rows) / 512 and dev["rate"] == dev["wins"] / 512
        x, y = (p["dev"][key] for p in records)
        assert score["before"] == x and score["after"] == y
        assert score["delta"]["mean_floor"] == y["floor"] - x["floor"]
        assert score["delta"]["win_pp"] == 100 * (y["rate"] - x["rate"])
        print(f"A{key}  {x['wins']}/512 -> {y['wins']}/512  {x['floor']:.2f} -> {y['floor']:.2f}")
    if (folder / "summary.json").is_file():
        speed = read("summary.json")
        for stage in (speed, speed["finalists"]):
            for key, group in stage["groups"].items():
                trials = [t for t in stage["trials"] if t["tag"].startswith(key)]
                assert len(trials) == 2
                assert all(
                    t["updates"] == stage["n"] and t["optimizer_steps"] == stage["n"] * 10 for t in trials
                )
                timed = stage["n"] - stage["warm"]
                sec = sum(t["sec"] for t in trials) / 2
                wall = sum(t["wall_s"] for t in trials) / 2
                estimate = wall + (96 - stage["n"]) * sec / timed
                assert abs(timed * 304 * 256 / sec - group.get("warm_sps", group.get("sps"))) < 0.1
                assert abs(stage["n"] * 304 * 256 / wall - group["full_sps"]) < 0.1
                assert abs(96 * 304 * 256 / estimate - group["estimated_sps_96"]) < 0.1
                assert all(max(t["peak"]) <= 4096 for t in trials)
        long = speed["finalists"]["groups"]
        assert (
            speed["ranking"][0] == start["winner"] == max(long, key=lambda k: long[k]["estimated_sps_96"])
        )
        print("Selected recipe", start["winner"])


if __name__ == "__main__":
    for run in sorted((ROOT / "benchmarks").glob("*/evaluation.json")):
        verify(run.parent)
