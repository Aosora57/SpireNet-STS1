"""Evaluate the two exact endpoints on the same CPU-only A0/A10 panel used by the main course."""

from pathlib import Path
import json, sys, os, shutil, hashlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.course_eval import evaluate, SEED, CAP, N, PANEL_VERSION
from spire1.evaluate import paired

MARK = os.environ.get("SPIRE_DUAL_RUN", "dual100")
if MARK not in ("dual100", "dual100b", "dual100c"):
    raise ValueError("Unknown dual run")
OUT = ROOT / "results" / MARK
RUN = ROOT / "longrun" / MARK


def perform(index):
    fname = "panel-%06d" % index
    path = RUN / (fname + ".pt")
    record = path.with_suffix(".json")
    if not record.exists():
        evaluate(path)
    raw = json.loads(record.read_bytes())
    assert raw["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    start = json.loads((OUT / "start.json").read_bytes())
    assert raw["samples"] == start["samples"] + (index - 1) * 100_000_000
    shutil.copyfile(record, OUT / record.name)


def compare():
    before, after = [json.loads((OUT / ("panel-%06d.json" % i)).read_bytes()) for i in (1, 2)]
    assert after["samples"] - before["samples"] == 100_000_000
    finish = json.loads((OUT / "complete.json").read_bytes())
    assert before["samples"] == finish["samples"] and after["samples"] == finish["actual"]
    assert after["sha256"] == finish["policy_sha256"]
    for data in (before, after):
        assert data["run"] == "course4" and data["version"] == PANEL_VERSION
        assert data["seed"] == SEED and data["cap"] == CAP and data["n"] == N and data["mode"] == "greedy"
    report = dict(start=before["samples"], end=after["samples"], seed=SEED, n=N, ascensions={})
    for a in ("0", "10"):
        groups = []
        for data in (before, after):
            rows = data["traces" + a]
            assert [rec[0] for rec in rows] == list(range(SEED, SEED + N))
            m = data["dev"][a]
            assert m["wins"] == sum(r[3] for r in rows) and m["cuts"] == sum(r[4] for r in rows)
            assert m["floor"] == sum(r[1] for r in rows) / N
            groups.append([dict(seed=r[0], floor=r[1], won=r[3]) for r in rows])
        report["ascensions"][a] = dict(
            before=before["dev"][a], after=after["dev"][a], delta=paired(*groups)
        )
    (OUT / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "before":
        perform(1)
    elif action == "after":
        perform(2)
        compare()
    elif action == "compare":
        compare()
    else:
        raise ValueError("Expected before, after or compare")
