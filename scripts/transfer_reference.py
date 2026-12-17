"""Greedy reference on the 128 transfer dev maps, excluded from all course gates."""
import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_panel import validate
from scripts.measure import PANELS, combine, measure
from scripts.transfer_report import BASE, COUNT, START


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    PANELS["transfer"] = (START, COUNT, 4096)
    out = BASE / args.checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)
    key = measure(args.checkpoint, "transfer", "greedy", out, batch=32, workers=args.workers)
    combine([key], out)
    validate(out)


if __name__ == "__main__":
    main()
