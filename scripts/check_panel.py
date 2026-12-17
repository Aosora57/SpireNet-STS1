"""Verify held-out evaluations with an independent replay and bootstrap recomputation."""

from pathlib import Path
import argparse
import json
import sys
import hashlib
from collections import Counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from spire1.env import native, ENGINE
from spire1.evaluate import paired, report


def validate(directory):
    summary = json.loads((directory / "summary.json").read_text("utf8"))
    assert summary["engine"] == ENGINE
    base = None
    for key, meta in summary["models"].items():
        run, kind = key.rsplit("_", 1)
        checkpoint = root / "checkpoints" / run / (kind + ".pt")
        if checkpoint.exists():
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == meta["sha256"], key
        episodes = [json.loads(x) for x in (directory / (key + ".jsonl")).read_text("utf8").splitlines()]
        assert all(meta[k] == v for k, v in report(episodes).items())
        for i, ep in enumerate(episodes):
            assert ep["seed"] == summary["start"] + i and ep["ascension"] == summary["asc"]
            assert ep["character"].lower().removeprefix("the_") == summary["hero"]
            assert ep["policy"] == key and ep["final_act"] == summary["final_act"]
        if base is None:
            base = episodes
        else:
            assert paired(base, episodes) == summary["deltas"][key]
        cut_reasons = Counter()
        for ep in episodes:
            env = native.Env()
            env.reset(ep["seed"], ep["ascension"], ep["final_act"], ep["character"])
            for step, a in enumerate(ep["actions"]):
                if not env.step(a):
                    raise ValueError((ep["seed"], step, a))
            assert env.done != ep["truncated"]
            if not env.done:
                assert env.steps == summary["cap"]
                x = env.observe()
                cut_reasons[native.SCREEN_NAMES[int(x[6])]] += 1
            sim = env.episode()
            for attr in (
                "won",
                "lost",
                "steps",
                "floor",
                "hp",
                "max_hp",
                "act",
                "gold",
                "deck",
                "relics",
                "actions",
            ):
                if sim[attr] != ep[attr]:
                    raise RuntimeError((ep["seed"], attr, sim[attr], ep[attr]))
        print(
            directory.name,
            key,
            "replayed",
            len(episodes),
            "runs,",
            sum(r["steps"] for r in episodes),
            "steps. Cuts by screen:",
            dict(cut_reasons),
            "best floor",
            max(r["floor"] for r in episodes),
            "reached Act 2",
            sum(r["act"] >= 2 for r in episodes),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="*", type=Path, default=[root / "results/sample", root / "results/greedy"])
    for d in p.parse_args().dirs:
        validate(d)
