"""Download a published checkpoint and verify it against the manifest tracked in this checkout."""

from pathlib import Path
import argparse
import json
from fetch_file import retrieve

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/ahzyang/SpireNet-STS1/releases/download"


def fetch(asset, tag, folder):
    name = asset["file"]
    path = folder / name
    retrieve(f"{BASE}/{tag}/{name}", path, asset["sha256"], asset["size"])
    print("Verified", path, asset["sha256"])


def main():
    releases = json.loads((ROOT / "config/releases.json").read_bytes())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", choices=sorted(releases), default=max(releases, key=int))
    p.add_argument("--kind", choices=("resume", "policy", "both"), default="both")
    p.add_argument("--out", type=Path, default=ROOT / "downloads")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    release = releases[args.steps]
    for key, item in release["assets"].items():
        if args.kind in (key, "both"):
            fetch(item, release["tag"], args.out)


if __name__ == "__main__":
    main()
