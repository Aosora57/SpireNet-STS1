"""Project-wide allowed NVIDIA physical indices. Resolve to full UUIDs before touching CUDA."""

import os
import subprocess

ALLOWED = (4, 5, 6)
MAX_CARDS = 2
if "SPIRE_PUBLIC_GPUS" in os.environ:
    # This override is only used in the portable release, on the downloader's host.
    requested = tuple(int(i) for i in os.environ["SPIRE_PUBLIC_GPUS"].split(","))
    if not 1 <= len(requested) <= MAX_CARDS or len(set(requested)) != len(requested) or min(requested) < 0:
        raise ValueError("Provide one or two distinct physical GPU indices")
    ALLOWED = requested
SELECTOR = ",".join(map(str, ALLOWED))


def query(kind, fields):
    lines = subprocess.check_output(
        ["nvidia-smi", "-i", SELECTOR, "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
        timeout=8,
        text=True,
    )
    return [[s.strip() for s in r.split(",")] for r in lines.splitlines() if r.strip()]


def verify_training_visibility(n):
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    allowed = {uuid for index, uuid in query("gpu", "index,uuid") if int(index) in ALLOWED}
    if not 1 <= n <= MAX_CARDS or len(raw) != n or len(set(raw)) != n or not set(raw) <= allowed:
        raise RuntimeError(f"Use scripts/gpu_job.py with at most {MAX_CARDS} cards from {SELECTOR}.")
