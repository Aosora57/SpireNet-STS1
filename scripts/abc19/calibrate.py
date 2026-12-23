"""Estimate the fixed control before training, using separate A10 seed trajectories."""
import os
import sys
from pathlib import Path

os.environ.update(SPIRE_PUBLIC_GPUS="0", OMP_WAIT_POLICY="PASSIVE")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a10_curve import sha, atomic, store_csv
import torch
import json
import numpy as np
from spire1 import evaluate as ev
from spire1.amd_windows import verify
from spire1.s36 import rollout_dist

OUT = ROOT / "results/abc_1b_1050"
SRC = ROOT / "checkpoints/a10_860a_to_1b"
TEACHER = ROOT / "downloads/teacher-3800085888.pt"
SOURCE_SHA = "f7ae13f56c0824705580963e4d36999c6237fe92654dc3f5fa91c486d2378349"
TEACHER_SHA = "72f22c6c94043cb6c13eb9f35e640f49895cc6d462b850fe7c8c64cb233dcf9e"
POLICY_SHA = "fb8b8b7df5c994e6753934c83934c27caccc50d138958b49c62064dfb64840e8"


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "calibration.json").exists()
    verify(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert sha(SRC / "latest.pt") == SOURCE_SHA and (SRC / "DRAIN").exists()
    assert sha(SRC / "policy.pt") == POLICY_SHA and sha(TEACHER) == TEACHER_SHA
    student, _ = ev.restore(SRC / "policy.pt", "cuda")
    teacher, _ = ev.restore(TEACHER, "cuda")
    seeds = list(range(55_100_000, 55_100_128))
    print("Calibration", seeds[0], seeds[-1], flush=True)
    pieces = []

    def predict(x, legal):
        z = student(x, legal)
        t = teacher(x, legal)
        assert torch.equal(z["legal"], t["legal"])
        p = t["logits"].float().softmax(1)
        top = p.topk(2, 1).values
        gap = top[:, 0] - top[:, 1]
        pieces.append(gap[(t["legal"].sum(1) > 1)].cpu())
        return {"logits": rollout_dist(z["logits"], z["legal"], x, True).log()}

    episodes = ev.play(predict, seeds, "ironclad", 10, "cuda", 4096, False, False, False)
    assert [e["seed"] for e in episodes] == seeds
    gap = torch.cat(pieces).double().numpy()
    weights = .75 + .75 * np.minimum(gap / .2, 1.)
    result = dict(start=seeds[0], n=len(seeds), decisions=sum(e["steps"] for e in episodes),
                  choices=len(gap), mean_gap=float(gap.mean()), kick_c=float(weights.mean()),
                  gap_hist=np.histogram(gap, bins=[0, .05, .1, .15, .2, 1.01])[0].tolist(),
                  source=POLICY_SHA, teacher=TEACHER_SHA, engine=ev.ENGINE,
                  protocol="1B EMA FP32 S49 stochastic policy, multi-choice actions only")
    assert .75 < result["kick_c"] < 1.5 and sum(result["gap_hist"]) == len(gap)
    np.save(OUT / "calibration_gaps.npy", gap)
    result["gaps_sha"] = sha(OUT / "calibration_gaps.npy")
    atomic(OUT / "calibration.json", json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
