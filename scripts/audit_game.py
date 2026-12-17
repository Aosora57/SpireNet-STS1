"""Read a real run_trace log and compare its run/combat projections against a fresh executable."""

import json, sys, hashlib, argparse
from pathlib import Path
from replay import ROOT
from verify import replay, trace_cache
from verify.lightspeed_adapter import LightspeedAdapter


def audit(path):
    raw = path.read_bytes()
    lines = raw.decode("utf8").splitlines()
    t = trace_cache.validate_lines(lines, path.name)
    hdr = t["header"]
    recs = t["records"]
    stat = replay.replay(t, LightspeedAdapter(sections=("run", "combat")))
    last = next(r["snapshot"]["game_state"] for r in reversed(recs) if r["snapshot"].get("game_state"))
    cmd = [r["command"] for r in recs[1:]]
    report = dict(
        trace=path.name,
        trace_sha256=hashlib.sha256(raw).hexdigest(),
        character=hdr["character"],
        ascension=hdr["ascension"],
        seed=hdr["seed"],
        policy=hdr["policy"],
        profile=hdr["profile"],
        mods=hdr["mods_loaded"],
        footer=t["footer"],
        floor=last.get("floor"),
        hp=last.get("current_hp"),
        last_screen=last.get("screen_type"),
        command_count=len(cmd),
        cards_played=sum(c.startswith("play ") for c in cmd),
        **stat,
    )
    match = ROOT / "results/demo-0.game.json"
    if match.is_file():
        expected = json.loads(match.read_text("utf8"))
        report["same_commands_as_demo"] = expected["commands"] == cmd
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path, nargs="?")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    path = args.trace or max(
        (x for x in (ROOT / "results").glob("online-*.jsonl") if ".raw." not in x.name),
        key=lambda x: x.stat().st_mtime_ns,
    )
    result = audit(path)
    data = json.dumps(result, ensure_ascii=False, indent=2)
    print(data)
    (args.out or path.with_suffix(".audit.json")).write_text(data, encoding="utf8")
    return 0 if result["status"] == "exact" else 1


if __name__ == "__main__":
    sys.exit(main())
