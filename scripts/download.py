"""Download a published checkpoint and verify it against the manifest tracked in this checkout."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/ahzyang/SpireNet-STS1/releases/download"


def verify(path, record):
    if (
        path.stat().st_size != record["size"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
    ):
        raise ValueError(f"Unexpected length or SHA-256 for {path}")


def fetch(asset, tag, folder):
    name = asset["file"]
    path = folder / name
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as d:
            tmp = Path(d) / name
            with urllib.request.urlopen(f"{BASE}/{tag}/{name}", timeout=180) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify(tmp, asset)
            os.replace(tmp, path)
    verify(path, asset)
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
