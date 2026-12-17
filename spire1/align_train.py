"""Separate matched, restartable STS1 trials; the live course trainer is unchanged."""

import argparse
import copy
import hashlib
import json
import os
import time
from types import SimpleNamespace

import torch

from . import s36
from .env import ENGINE, ROOT
from .train import Actor, restore

PER = 25_000
ORIGINAL_END = 2_000_000
EXTENDED_END = 4_000_000
POINTS = (100_000, 250_000, 500_000, ORIGINAL_END, EXTENDED_END)
PARENTS = {"continued": "base", "steady": "aligned", "tuned": "aligned"}


def scales(n, aligned, tuned=False):
    if not aligned:
        return 1.0, 1.0
    if n < POINTS[0]:
        return 0.0, 0.0
    if n < POINTS[1]:
        return 0.0, 0.1
    if n < POINTS[2]:
        return 0.05, 0.1
    if n >= ORIGINAL_END and tuned:
        return 0.2, 0.5
    return 0.1, 0.25


def group(key):
    if key.startswith("blocks."):
        return 1 if int(key.split(".")[1]) < 2 else 2
    return 0


def schedule(opt, done, aligned, tuned=False):
    rates = (1.0, *scales(done, aligned, tuned))
    for g, scale in zip(opt.param_groups, rates, strict=True):
        g["backbone_ratio"] = scale
        for p in g["params"]:
            p.requires_grad_(scale > 0)
            if not scale:
                p.grad = None
    return rates


class StagedAdam(torch.optim.AdamW):
    def step(self, closure=None):
        # Apply the group multipliers after the S36 KL brake.
        base = [g["lr"] for g in self.param_groups]
        try:
            for g in self.param_groups:
                g["lr"] *= g["backbone_ratio"]
            return super().step(closure)
        finally:
            for g, lr in zip(self.param_groups, base):
                g["lr"] = lr


def atomic(obj, path):
    part = path.with_suffix(".part")
    torch.save(obj, part)
    part.replace(path)


def trial_name(arm, seed):
    return f"align_{arm}_{seed}"


def location(arm, seed):
    return ROOT / "checkpoints" / trial_name(arm, seed)


def artifact(arm, seed):
    return ROOT / "checkpoints" / f"align_init_{seed}" / (PARENTS.get(arm, arm) + ".pt")


def parent_snapshot(arm, seed):
    return location(PARENTS[arm], seed) / f"full{ORIGINAL_END}.pt"


def decode(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("base", "aligned", *PARENTS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-mib", type=int, default=0)
    parser.add_argument("--yield-ratio", type=float, default=0.0)
    parser.add_argument("--until", type=int)
    parser.add_argument("--micro", type=int, default=125)
    opt = parser.parse_args()
    branch = opt.arm in PARENTS
    limit = EXTENDED_END if branch else ORIGINAL_END
    if opt.until is None:
        opt.until = limit
    if opt.until % PER or not (ORIGINAL_END if branch else 0) < opt.until <= limit:
        parser.error("invalid step target")
    if branch and opt.device != "cpu":
        parser.error("the paired continuation runs on CPU")
    if opt.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        from .devices import verify_training_visibility

        verify_training_visibility(1)
        if not 0 < opt.gpu_mib <= 4096:
            parser.error("use the GPU guard")
        torch.cuda.set_per_process_memory_fraction(
            opt.gpu_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(opt.threads)
    torch.manual_seed(opt.seed)
    d = location(opt.arm, opt.seed)
    d.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (d / "writer.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    src = artifact(opt.arm, opt.seed)
    aligned = PARENTS.get(opt.arm, opt.arm) == "aligned"
    cfg = SimpleNamespace(
        run=d.name,
        size="4m-ref",
        text=False,
        hero="ironclad",
        asc=0,
        seed=opt.seed,
        s36=True,
        s49=False,
        cap=4096,
        device=opt.device,
        threads=opt.threads,
        envs=250,
        horizon=100,
        batch=5000,
        micro=opt.micro,
        lr=0.00014,
        ema=0.998,
        epochs=1,
        eps=0.0,
        bf16=opt.device == "cuda",
        init_hash=hashlib.sha256(src.read_bytes()).hexdigest(),
        arm=opt.arm,
    )
    assert cfg.envs * cfg.horizon == PER
    net, raw = restore(src)
    assert raw["args"]["seed"] == opt.seed and raw["args"]["size"] == cfg.size and raw["samples"] == 0
    assert raw["transfer"]["mode"] == ("aligned" if aligned else "scratch")
    net.to(opt.device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    groups = [{"params": [v for k, v in net.named_parameters() if group(k) == i]} for i in range(3)]
    adam = StagedAdam(groups, lr=cfg.lr, eps=1e-5, weight_decay=0.0, foreach=False)
    latest = d / "latest.pt"
    if branch:
        parent = parent_snapshot(opt.arm, opt.seed)
        cfg.parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    done = step = elapsed = 0
    history = []
    torch.manual_seed(opt.seed + 1)
    fresh_branch = branch and not latest.is_file()
    if latest.is_file() or fresh_branch:
        old = decode(parent if fresh_branch else latest)
        if fresh_branch:
            expected = PARENTS[opt.arm]
            assert old["samples"] == ORIGINAL_END and old["step"] == ORIGINAL_END // PER
            assert old["args"]["arm"] == expected and old["args"]["run"] == trial_name(expected, opt.seed)
            assert old["optimizer"]["param_groups"][0]["ema_steps"] == old["step"] * (PER // cfg.batch)
        for k, v in vars(cfg).items():
            if fresh_branch and k in ("arm", "parent_hash", "run"):
                continue
            if k not in ("device", "threads", "bf16", "micro"):
                assert old["args"][k] == v, k
        assert old["engine"] == ENGINE
        done, step, elapsed, history = (old[k] for k in ("samples", "step", "elapsed", "history"))
        net.load_state_dict(old["model"])
        ema.load_state_dict(old["ema"])
        adam.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        if opt.device == "cuda" and "cuda_rng" in old:
            torch.cuda.set_rng_state(old["cuda_rng"])
        del old

    def save_eval():
        if done in POINTS and not (branch and done <= ORIGINAL_END):
            dst = d / f"step{done}.pt"
            if not dst.is_file():
                atomic(
                    {
                        "args": vars(cfg),
                        "ema": ema.state_dict(),
                        "engine": ENGINE,
                        "step": step,
                        "samples": done,
                        "elapsed": elapsed,
                        "history": history,
                    },
                    dst,
                )

    save_eval()
    if done >= opt.until:
        return
    assert done == step * PER
    resumed_at = step
    actor = Actor(cfg, step)
    if opt.device == "cuda":
        from .fast import Fast

        sample = (torch.from_numpy(actor.env.obs.copy()), torch.from_numpy(actor.env.mask.copy()).bool())
        actor.fast = Fast(ema, cfg.envs, sample)
    print("start", d.name, done, opt.device, "threads", cfg.threads, flush=True)
    while done < opt.until:
        tick = time.monotonic()
        rates = schedule(adam, done, aligned, opt.arm == "tuned")
        # Compare online tensors as well as EMA against the exact initial backbone.
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=opt.device == "cpu", cache_enabled=False):
            batch, eps, _ = actor.collect(ema, step)
        sample_sec = time.monotonic() - tick
        assert len(batch["obs"]) == PER
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=opt.device == "cpu", cache_enabled=False):
            metrics = s36.learn(net, ema, adam, batch, cfg, step)
        del batch
        step += 1
        done += PER
        delta = []
        for band in (1, 2):
            pieces = [
                (v.detach() - raw["ema"][k].to(v.device)).square().sum()
                for k, v in net.named_parameters()
                if group(k) == band
            ]
            dist = torch.stack(pieces).sum().sqrt().item()
            if (rates[band] == 0) != (dist == 0):
                raise RuntimeError("backbone schedule violated")
            delta.append(dist)
        sec = time.monotonic() - tick
        elapsed += sec
        row = dict(
            step=step,
            samples=done,
            device=opt.device,
            lower_lr=rates[1],
            upper_lr=rates[2],
            delta_l2=delta,
            seconds=round(sec, 3),
            sample_sec=round(sample_sec, 3),
            elapsed=round(elapsed, 2),
            sps=round(PER / sec, 1),
            games=len(eps),
            wins=sum(ep["won"] for ep in eps),
            floor=sum(ep["floor"] for ep in eps) / max(1, len(eps)),
            resumed=bool(resumed_at and step == resumed_at + 1),
            mib=round(torch.cuda.max_memory_reserved() / 2**20) if opt.device == "cuda" else 0,
            **metrics,
        )
        json.dumps(row, allow_nan=False)
        history.append(row)
        state = {
            "args": vars(cfg),
            "ema": ema.state_dict(),
            "model": net.state_dict(),
            "engine": ENGINE,
            "step": step,
            "samples": done,
            "elapsed": elapsed,
            "history": history,
            "optimizer": adam.state_dict(),
            "rng": torch.get_rng_state(),
        }
        if opt.device == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        atomic(state, latest)
        save_eval()
        (d / "progress.tmp").write_text(json.dumps(history, allow_nan=False), encoding="utf8")
        (d / "progress.tmp").replace(d / "progress.json")
        print(json.dumps(row), flush=True)
        if (d / "handoff").is_file():
            break
        time.sleep(min(5, opt.yield_ratio * sec))


if __name__ == "__main__":
    main()
