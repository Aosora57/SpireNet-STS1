"""Retrieve a pinned HTTPS asset, publish it atomically only after verifying the digest."""

import hashlib
import http.client
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request


def retrieve(url, path, sha256, size=None):
    def valid(p):
        if size is not None and p.stat().st_size != size:
            return False
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == sha256

    if not url.startswith("https://"):
        raise ValueError("Expected HTTPS")
    if path.is_file():
        if not valid(path):
            raise ValueError(f"Existing file failed verification. Inspect {path} before retrying.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d) / "asset.part"
        for attempt in range(4):
            try:
                if curl and attempt % 2:
                    subprocess.run(
                        [
                            curl,
                            "--fail",
                            "--silent",
                            "--show-error",
                            "--location",
                            "--proto",
                            "=https",
                            "--proto-redir",
                            "=https",
                            "--connect-timeout",
                            "20",
                            "--max-time",
                            "420",
                            "--output",
                            str(tmp),
                            url,
                        ],
                        check=True,
                    )
                else:
                    request = urllib.request.Request(url, headers={"User-Agent": "SpireNet-STS1/1"})
                    with urllib.request.urlopen(request, timeout=120) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                if not valid(tmp):
                    raise ValueError(f"Unexpected size or digest for {path.name}")
                os.replace(tmp, path)
                return
            except (OSError, http.client.HTTPException, subprocess.CalledProcessError, ValueError) as e:
                if attempt == 3:
                    raise
                print(f"Retrying {path.name} after {type(e).__name__}", flush=True, file=sys.stderr)
                time.sleep(2**attempt)
