"""One batched actor, optional one-fragment pipeline, PPO learner and EMA.
Example: python -m spire1.train --size 4m --run initial --updates 8 --async
"""

import argparse
import copy
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .env import ROOT, ENGINE, make
from .model import Spire1, SIZES
from . import s36
from .course import Course, MixedEnv

GAMMA = 0.9998


class Curriculum:
    """Increase ascension using only completed training fragments, never the test panel."""

    def __init__(self, asc, window=200, threshold=0.15):
        if window < 1 or not 0 < threshold <= 1:
            raise ValueError("invalid curriculum")
        self.asc = asc
        self.recent = deque(maxlen=window)
        self.threshold = threshold

    def ingest(self, eps):
        self.recent.extend(int(e["won"] and not e["truncated"]) for e in eps)
        if (
            self.asc < 20
            and len(self.recent) == self.recent.maxlen
            and sum(self.recent) >= self.threshold * len(self.recent)
        ):
            self.asc += 1
            self.recent.clear()
            return True
        return False


def rewards(x, y, end, win, progress_scale=1.0):
    # y is the true successor, never a reset observation.
    hp = lambda z: z[:, 0].clip(min=0) / z[:, 1].clip(min=1)
    room = x[:, 8].astype(int) - 1
    cleared = (x[:, 7] > 0) & (y[:, 7] == 0) & (y[:, 0] > 0) & (~end | win)
    cleared |= win & (x[:, 7] > 0)
    return (
        progress_scale
        * (0.01 * np.maximum(y[:, 3] - x[:, 3], 0) + cleared * (0.02 * (room == 3) + 0.1 * (room == 6)))
        + win.astype("f")
        - 0.1 * (end & ~win)
        + 0.1 * (GAMMA * hp(y) * (~end) - hp(x))
    ).astype("f")


def targets(d, bootstrap, gamma=GAMMA, lam=0.95, floor_scale=51.0):
    """Macro GAE telescopes over combat deltas. Micro traces stop at combat boundaries.
    Mask missing end-of-episode and postcombat labels at fragment cuts."""
    v = d["value"]
    r = d["reward"]
    end = d["end"]
    combat = d["obs"][:, :, 7].bool()
    future = torch.cat((v[1:], bootstrap[None]), 0)
    delta = r + gamma * (~end) * future - v
    ma = mi = torch.zeros_like(v[0])
    adv = torch.empty_like(v)
    w = fl = hp = torch.zeros_like(v[0])
    known = resolved = torch.zeros_like(end[0])
    labels = {k: torch.zeros_like(v) for k in ("win_y", "floor_y", "hp_y", "known", "resolved")}
    for t in reversed(range(len(v))):
        cont = ~end[t]
        nextbattle = d["next_battle"][t]
        ma = delta[t] + gamma * cont * torch.where(nextbattle, ma, lam * ma)
        mi = delta[t] + gamma * lam * cont * nextbattle * mi
        adv[t] = torch.where(combat[t], mi, ma)
        known = torch.where(end[t], ~d["cut"][t], known)
        w = torch.where(end[t], d["won"][t].float(), w)
        fl = torch.where(end[t], d["next_floor"][t], fl)
        boundary = combat[t] & (end[t] | ~nextbattle)
        resolved = combat[t] & torch.where(boundary, ~d["cut"][t], resolved)
        hp = torch.where(boundary, d["next_hp"][t], hp)
        labels["known"][t] = known
        labels["win_y"][t] = w
        labels["floor_y"][t] = (fl - d["obs"][t, :, 3]).clamp_min(0) / floor_scale
        labels["hp_y"][t] = hp
        labels["resolved"][t] = resolved
    return dict(**labels, ret=adv + v, adv=adv)


def distribution(logits, legal, obs, epsilon):
    legal = legal.bool() & torch.isfinite(logits)
    # Only strategic choices are mixed. PPO uses the exact recorded behaviour probability.
    eps = epsilon * ((obs[:, 7] == 0) & legal[:, 81:145].any(1)).float()[:, None]
    p = logits.softmax(-1)
    return (1 - eps) * p + eps * legal.float() / legal.sum(-1, keepdim=True)


def cpu(x):
    return x.detach().cpu().clone()


class Actor:
    def __init__(self, args, update=0, course=None):
        self.args = args
        n = args.envs
        self.rng = torch.Generator().manual_seed(args.seed + update * 31337)
        if course is not None:
            self.env = MixedEnv(args, update, course.weights())
            return
        self.env = make(n, args.asc, args.hero, min(3, args.threads), True, args.cap)
        # New nonintersecting seed band after a restart. No partial trajectory is reused.
        start = 10_000_000_000 + args.seed * 10_000_000_000 + update * 1_000_000
        self.env.reset([start + i for i in range(n)])

    @torch.no_grad()
    def collect(self, model, version):
        args = self.args
        if getattr(args, "fast_rollout", False):
            from .rollout import collect

            return collect(self, model, version)
        stamp = time.perf_counter
        init = stamp()
        timing = dict(input_s=0.0, decision_s=0.0, env_s=0.0, result_s=0.0)
        device = next(model.parameters()).device
        env = self.env
        buf = {}
        episodes = []
        model.eval()
        progress_scale = 1.0 - 0.75 * min(1.0, version / 4000) if args.s49 else 1.0

        def record(**vals):
            for k, v in vals.items():
                buf.setdefault(k, []).append(v)

        for _ in range(args.horizon):
            t = stamp()
            x = env.obs.copy()
            m = env.mask.copy()
            o = torch.from_numpy(x)
            legal = torch.from_numpy(m).bool()
            if getattr(self, "fast", None) is not None:
                from .fast import fits

                ok = fits(o, legal, self.fast.layout).all()
                t1 = stamp()
                out = self.fast.run(o.to(device), legal.to(device), ok)
            else:
                t1 = stamp()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                    out = model(o.to(device), legal.to(device))
            legal = out["legal"].cpu()
            probs = (
                s36.rollout_dist(out["logits"].cpu(), legal, o, args.s49)
                if args.s36
                else distribution(out["logits"].cpu(), legal, o, args.eps)
            )
            a = torch.multinomial(probs, 1, generator=self.rng).squeeze(1)
            log = probs.gather(1, a[:, None]).squeeze(1).log()
            actions = a.numpy().astype("int32")
            t2 = stamp()
            if env.step(actions):
                raise RuntimeError("invalid action")
            t3 = stamp()
            cut = env.truncated.astype(bool)
            done = env.terminated.astype(bool) | cut
            won = env.won.astype(bool)
            y = env.obs.copy()
            if done.any():
                y[done] = env.final_obs[done]
                episodes.extend(env.pop_episodes())
            hp = (y[:, 0] / np.maximum(1, y[:, 1])).clip(0, 1)
            record(
                obs=o,
                legal=legal,
                action=a,
                logp=log,
                value=cpu(out["value"].float()),
                end=torch.from_numpy(done),
                won=torch.from_numpy(won),
                cut=torch.from_numpy(cut),
                next_floor=torch.from_numpy(y[:, 3].copy()),
                next_battle=torch.from_numpy(y[:, 7] > 0),
                next_hp=torch.from_numpy(hp),
                reward=torch.from_numpy(rewards(x, y, done, won, progress_scale)),
            )
            timing["input_s"] += t1 - t
            timing["decision_s"] += t2 - t1
            timing["env_s"] += t3 - t2
            timing["result_s"] += stamp() - t3
        boot = model(torch.tensor(env.obs, device=device), torch.tensor(env.mask, device=device))[
            "value"
        ].cpu()
        raw = {k: torch.stack(v) for k, v in buf.items()}
        raw.update(targets(raw, boot, 1.0, 0.99, 50.0) if args.s36 else targets(raw, boot))
        result = {k: x.flatten(0, 1) for k, x in raw.items()}
        if getattr(args, "profile_rollout", False):
            timing["finish_s"] = stamp() - init - sum(timing.values())
            result["_timing"] = {k: round(v, 6) for k, v in timing.items()}
        return result, episodes, version


def avg(x, m):
    return (x * m).sum() / m.sum().clamp_min(1)


def update(net, ema, opt, sample, args, teacher, step):
    d = {k: t.to(args.device) for k, t in sample.items()}
    choose = d["legal"].sum(1) > 1
    a = d["adv"]
    for kind in (True, False):
        mask = (d["obs"][:, 7].bool() == kind) & choose
        u = a[mask]
        if u.numel() > 1:
            a[mask] = (u - u.mean()) / (u.std(unbiased=False) + 1e-6)
    net.train()
    metrics = []
    for _ in range(args.epochs):
        for idx in torch.randperm(len(a), device=args.device).split(args.batch):
            x = d["obs"][idx]
            m = d["legal"][idx]
            pi = choose[idx].float()
            z = net(x, m)
            prob = distribution(z["logits"], m, x, args.eps)
            logprob = prob.clamp_min(1e-25).log()
            log = logprob.gather(1, d["action"][idx, None]).squeeze(1)
            ratio = (log - d["logp"][idx]).exp()
            pg = -avg(torch.minimum(ratio * a[idx], ratio.clamp(0.8, 1.2) * a[idx]), pi)
            ent = -avg((prob * logprob).sum(-1), pi)
            value = -(net.value_dist(d["ret"][idx]) * z["value_logits"].log_softmax(-1)).sum(-1).mean()
            aux = avg(
                F.binary_cross_entropy_with_logits(z["pwin_logit"], d["win_y"][idx], reduction="none"),
                d["known"][idx],
            )
            aux += avg((z["floors_pred"] - d["floor_y"][idx]).square(), d["known"][idx])
            aux += avg((z["hp_pred"] - d["hp_y"][idx]).square(), d["resolved"][idx])
            loss = pg + 0.5 * value + 0.1 * aux - 0.015 * ent
            if teacher is not None and step < args.fade:
                with torch.no_grad():
                    q = teacher(x, m)["logits"].softmax(1)
                loss = loss - (1 - step / args.fade) * avg((q * logprob).sum(-1), pi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p, q in zip(ema.parameters(), net.parameters()):
                    p.lerp_(q, 1 - args.ema)
                metrics.append([loss.item(), pg.item(), value.item(), ent.item(), aux.item(), float(norm)])
    return dict(
        zip(["loss", "policy", "critic", "entropy", "aux", "grad_norm"], np.mean(metrics, 0).tolist())
    )


def restore(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["engine"] == ENGINE
    net = Spire1(ck["args"]["size"], ck["args"]["text"])
    net.load_state_dict(ck["ema"], strict=True)
    return net.to(device).eval(), ck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--size", default="4m", choices=SIZES)
    p.add_argument("--hero", default="ironclad", choices=["ironclad", "silent", "defect", "watcher"])
    p.add_argument("--asc", type=int, default=0, choices=range(21))
    for k, d in [
        ("seed", 216),
        ("threads", 4),
        ("envs", 32),
        ("horizon", 96),
        ("updates", 8),
        ("epochs", 2),
        ("batch", 128),
        ("cap", 4096),
        ("fade", 200),
        ("save_every", 5),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    for k, d in [("lr", 0.00025), ("eps", 0.05), ("ema", 0.98)]:
        p.add_argument("--" + k, type=float, default=d)
    p.add_argument("--device", default="cpu")
    p.add_argument("--s36", action="store_true")
    p.add_argument("--s49", action="store_true")
    p.add_argument("--graphs", action="store_true")
    p.add_argument("--campaign", action="store_true")
    p.add_argument("--init-policy", type=Path)
    p.add_argument("--focus10", action="store_true")
    p.add_argument("--phase", type=int, choices=(0, 1), default=1)
    p.add_argument("--micro", type=int, default=512)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gpu-mib", type=int, default=0)
    p.add_argument("--actor-gpu", type=int, choices=(0, 1), default=0)
    p.add_argument("--gradient-worker", action="store_true")
    p.add_argument("--compact-step", action="store_true", help="Use both length buckets on one GPU")
    p.add_argument("--fp8", action="store_true", help="Use FP8 GEMMs in Transformer projections")
    p.add_argument("--bf16-residual", action="store_true", help="Keep Transformer residuals in BF16")
    p.add_argument(
        "--fast-rollout", action="store_true", help="Pack actor decisions and buffer CPU transitions"
    )
    p.add_argument("--tight-step", action="store_true", help="Use a smaller short sequence graph")
    p.add_argument(
        "--bucket-step", action="store_true", help="Four length buckets with queued learner indices"
    )
    p.add_argument(
        "--shard-percent", type=int, default=0, help="Share short learner blocks on the actor GPU"
    )
    p.add_argument("--profile-rollout", action="store_true")
    p.add_argument(
        "--assist-actor", action="store_true", help="Compute a quarter of gradients on the actor GPU"
    )
    p.add_argument(
        "--packed-save", action="store_true", help="Snapshot tensors together and save on a CPU thread"
    )
    p.add_argument("--graph-step", action="store_true", help="Capture the whole S36 backward pass")
    p.add_argument(
        "--async-pair", action="store_true", help="Stage dual-GPU fragments during learner updates"
    )
    p.add_argument("--yield-ratio", type=float, default=0.0)
    p.add_argument("--milestone", type=int, default=0)
    p.add_argument("--resume", type=Path)
    p.add_argument("--async", dest="pipeline", action="store_true")
    p.add_argument(
        "--curriculum",
        action="store_true",
        help="advance A0..20 at 15%% wins in the last 200 training episodes",
    )
    p.add_argument("--text", action="store_true")
    p.add_argument("--teacher", type=Path)
    import sys

    if "--s36" in sys.argv:
        p.set_defaults(lr=0.00014, epochs=1, ema=0.998, eps=0.0, batch=2048, horizon=256, envs=128)
    if "--s49" in sys.argv:
        p.set_defaults(
            s36=True,
            size="19m-ref",
            lr=0.00003,
            epochs=1,
            ema=0.9985,
            eps=0.0,
            batch=8192,
            horizon=256,
            envs=128,
            fade=1200,
            micro=64,
        )
    args = p.parse_args()
    gpu_count = args.actor_gpu + 1 + int(args.gradient_worker)
    if args.bucket_step and not (
        args.async_pair
        and args.fast_rollout
        and args.bf16_residual
        and not args.tight_step
        and args.micro in (256, 384, 512)
        and args.batch == 8192
    ):
        raise ValueError("Length buckets require the optimized async BF16 4M recipe")
    if (
        not 0 <= args.shard_percent <= 45
        or (args.bucket_step and args.assist_actor != bool(args.shard_percent))
        or (args.shard_percent and not args.bucket_step)
    ):
        raise ValueError("Bucketed helper must have an explicit gradient share of at most 45 percent")
    if args.assist_actor and not (args.async_pair and args.fast_rollout):
        raise ValueError("An assisting actor requires two-card buffered S36 sampling")
    if args.packed_save and not (args.async_pair and args.campaign and args.resume):
        raise ValueError("packed-save requires a resumed two-card S36 campaign")
    if (args.fast_rollout or args.tight_step) and not (
        (args.async_pair or args.compact_step) and args.campaign and args.size == "4m-ref"
    ):
        raise ValueError("Fast sampling and smaller graphs require a 4M S36 campaign with length buckets")
    if args.compact_step and not (gpu_count == 1 and args.graph_step):
        raise ValueError("compact-step requires single-GPU S36 graphs")
    if args.bf16_residual and not (args.graph_step and args.size == "4m-ref" and not args.gradient_worker):
        raise ValueError("BF16 residuals require 4m-ref S36 graph training")
    if args.fp8 and not (args.graph_step and args.size == "4m-ref" and not args.gradient_worker):
        raise ValueError("FP8 trial only supported for 4m-ref S36 graph training")
    if args.async_pair and not (gpu_count == 2 and args.actor_gpu == 1 and args.graph_step):
        raise ValueError("async-pair requires a dedicated actor and an S36 graph-step learner")
    if args.gradient_worker and not (args.graph_step and args.actor_gpu == 1):
        raise ValueError("Third GPU requires the graph-step learner and a dedicated actor")
    if args.graph_step and not (args.graphs and args.s36 and not args.s49):
        raise ValueError("graph-step requires CUDA graphs and S36")
    if args.campaign and (not args.s36 or args.curriculum or args.text or args.hero != "ironclad"):
        raise ValueError("campaign requires a single Ironclad base training recipe")
    if torch.device(args.device).type == "cuda":
        from .devices import verify_training_visibility

        verify_training_visibility(gpu_count)
        if not 0 < args.gpu_mib <= 4096:
            raise ValueError("This project caps the training allocator at 4096 MiB per device")
    if args.graphs and not (args.pipeline and args.bf16 and args.s36):
        raise ValueError("graphs require batched --async --bf16 S36/S49")
    if args.s49 and (args.phase == 0 and not args.teacher or args.fade <= 0 or args.epochs != 1):
        raise ValueError("S49 needs a teacher in phase 0, positive fade duration and one epoch")
    if args.s36 and (args.text or (args.teacher and not args.s49)):
        raise ValueError("S36 stage is the base model")
    if args.bf16 and (not args.device.startswith("cuda") or not args.s36):
        raise ValueError("bf16 requires CUDA S36")
    if args.gpu_mib:
        if args.device != "cuda":
            raise ValueError("memory cap is for one visible CUDA device")
        if torch.cuda.device_count() != gpu_count:
            raise ValueError("isolate only the requested cards")
        for i in range(gpu_count):
            torch.cuda.set_per_process_memory_fraction(
                args.gpu_mib * 2**20 / torch.cuda.get_device_properties(i).total_memory, i
            )
    if args.actor_gpu and (not args.pipeline or args.device != "cuda" or not args.gpu_mib):
        raise ValueError("separate actor requires --async and isolated, capped GPUs")
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if min(args.updates, args.envs, args.batch, args.horizon, args.epochs, args.save_every) < 1:
        raise ValueError("invalid dimensions")
    if not 0 <= args.eps < 1 or not 0 <= args.ema < 1:
        raise ValueError("invalid probability")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    run = ROOT / "checkpoints" / args.run
    if run.exists() and any(run.iterdir()) and not args.resume:
        raise FileExistsError(f"{run} exists. Use a new run or --resume.")
    run.mkdir(parents=True, exist_ok=True)
    net = Spire1(args.size, args.text).to(args.device)
    if args.init_policy and not args.resume:
        init, initial = restore(args.init_policy)
        if initial["args"]["hero"] != args.hero or initial["args"]["text"] != args.text:
            raise ValueError("source weights have a different hero or language branch")
        net.load_state_dict(init.state_dict(), strict=True)
        del init, initial
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=args.lr,
        eps=1e-5,
        weight_decay=0.0001 if args.s49 else (0.0 if args.s36 else 0.01),
        fused=True if args.device.startswith("cuda") else None,
    )
    teacher = None
    release = None
    if args.teacher:
        teacher, info = restore(args.teacher, args.device)
        if args.s49:
            if info["args"]["hero"] != args.hero or info["args"]["text"]:
                raise ValueError("S49 requires a matching STS1 base teacher")
            import hashlib

            args.teacher_sha256 = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
        teacher.requires_grad_(False)
        del info
    # The optional text adapter and teacher consume RNG when constructed. Keep the
    # minibatch permutation stream independent of that construction.
    torch.manual_seed(args.seed + 1)
    start = total = count = 0
    ladder = Curriculum(args.asc)
    course = Course(focused=args.focus10) if args.campaign else None
    if args.resume:
        old, ck = restore(args.resume, args.device)
        if bool(ck["args"].get("campaign")) != args.campaign:
            raise ValueError("campaign changed")
        if args.campaign:
            course = Course(ck["course"])
        if bool(ck["args"].get("s36")) != args.s36:
            raise ValueError("training recipe changed")
        if bool(ck["args"].get("s49")) != args.s49:
            raise ValueError("S49 setting changed")
        if args.s49:
            if (
                getattr(args, "teacher_sha256", None) != ck["args"].get("teacher_sha256")
                or args.fade != ck["args"]["fade"]
            ):
                raise ValueError("teacher or fade duration changed")
            if args.phase < ck["args"]["phase"]:
                raise ValueError("cannot switch back to phase zero")
            release = ck["kick_release"]
        for k in ("hero", "size", "seed", "text"):
            assert vars(args)[k] == ck["args"][k], k
        if bool(ck["args"].get("curriculum")) != args.curriculum:
            raise ValueError("curriculum setting must match checkpoint")
        if args.curriculum:
            args.asc = ladder.asc = ck["args"]["asc"]
            ladder.recent.extend(ck["recent"])
        elif args.asc != ck["args"]["asc"]:
            raise ValueError("different ascension")
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["step"]
        total = ck["samples"]
        count = ck["episodes"]
        torch.set_rng_state(ck["rng"])
        if args.device.startswith("cuda") and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"], args.device)
        del old, ck
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    writer = None
    if args.packed_save:
        from .packed_save import Writer

        writer = Writer(run)

    def save(file, step):
        obj = dict(
            args=config,
            engine=ENGINE,
            model=net.state_dict(),
            ema=ema.state_dict(),
            optimizer=opt.state_dict(),
            step=step,
            samples=total,
            episodes=count,
            rng=torch.get_rng_state(),
            recent=list(ladder.recent),
            kick_release=release,
            course=course.state() if course is not None else None,
        )
        if args.device.startswith("cuda"):
            obj["cuda_rng"] = torch.cuda.get_rng_state(args.device)
        if writer is not None:
            writer.submit(file, obj)
            return
        temp = run / (file + ".tmp")
        torch.save(obj, temp)
        temp.replace(run / file)

    if start == 0:
        save("initial.pt", 0)
    actor = Actor(args, start, course)
    print("parameters", sum(p.numel() for p in net.parameters()), "start", start, config, flush=True)
    t = time.monotonic()
    stop = start + args.updates
    best = -1
    with ThreadPoolExecutor(1) as pool, (run / "train.jsonl").open("a", encoding="utf8") as sink:
        actor_device = "cuda:1" if args.actor_gpu else args.device
        controller = teacher if (args.s49 and args.phase == 0) else ema
        acting = copy.deepcopy(controller).to(actor_device) if args.pipeline else None
        if args.bf16_residual:
            from .precision import enable_bf16_residual

            enable_bf16_residual(net)
            enable_bf16_residual(acting)
        if args.fp8:
            from .precision import enable_fp8

            print(
                "FP8 projection layers (learner, actor)", enable_fp8(net), enable_fp8(acting), flush=True
            )
        fast = None
        if args.graphs:
            from .fast import Fast

            sample = (
                torch.from_numpy(actor.env.obs.copy()),
                torch.from_numpy(actor.env.mask.copy()).bool(),
            )
            if args.async_pair or args.compact_step:
                from .async_pair import AsyncPair

                fast = AsyncPair(net, args, sample, controller, acting)
            elif args.graph_step:
                from .parallel import ParallelS36

                fast = ParallelS36(net, args, sample)
            else:
                fast = Fast(net, args.micro, sample, learner=True)
            if args.fast_rollout:
                from .rollout import RolloutGraphs

                actor.fast = RolloutGraphs(acting, args.envs, sample)
            else:
                actor.fast = Fast(acting, args.envs, sample)
            print("CUDA graphs ready", args.envs, args.micro, flush=True)
        clock_start = time.monotonic()
        saved_seconds = course.clock if course is not None else 0.0

        def collect(ver):
            begin = time.monotonic()
            if args.actor_gpu:
                with torch.cuda.device(1):
                    fragment = actor.collect(acting, ver)
            else:
                fragment = actor.collect(acting, ver)
            if args.async_pair:
                fast.stage(fragment[0])
            return (*fragment, time.monotonic() - begin)

        def submit(ver):
            # An immutable actor snapshot, refreshed only after the previous fragment returned.
            if args.async_pair:
                fast.snapshot()
            else:
                acting.load_state_dict(controller.state_dict())
            return pool.submit(collect, ver)

        future = submit(start) if args.pipeline else None
        for step in range(start + 1, stop + 1):
            started = time.monotonic()
            if future:
                data, eps, ver, collect_s = future.result()
            else:
                data, eps, ver = actor.collect(controller, step - 1)
                collect_s = time.monotonic() - started
            wait_s = time.monotonic() - started
            if args.async_pair:
                fast.accept()
            swap_start = time.monotonic()
            if args.pipeline and step < stop:
                future = submit(step - 1)
            swap_s = time.monotonic() - swap_start
            kick = 0.0
            if args.s49 and teacher is not None:
                if args.phase == 1 and release is None and (run / "KICK_RELEASE").is_file():
                    release = step - 1
                kick = s36.kick_weight(step - 1, release, args.fade)
            learn_start = time.monotonic()
            metrics = (
                fast.learn(ema, opt, data)
                if args.graph_step
                else s36.learn(net, ema, opt, data, args, step - 1, teacher, kick, fast)
                if args.s36
                else update(net, ema, opt, data, args, teacher, step - 1)
            )
            learn_s = time.monotonic() - learn_start
            count += len(eps)
            total += len(data["obs"])
            for ep in eps:
                if not ep["truncated"] and ep["floor"] > best:
                    best = ep["floor"]
                    (run / "train_example.json").write_text(
                        json.dumps(ep, ensure_ascii=True), encoding="utf8"
                    )
            row = dict(
                update=step,
                actor_version=ver,
                collect_s=round(collect_s, 4),
                wait_s=round(wait_s, 4),
                swap_s=round(swap_s, 5),
                async_pair=args.async_pair,
                compact_step=args.compact_step,
                fp8=args.fp8,
                bf16_residual=args.bf16_residual,
                fast_rollout=args.fast_rollout,
                tight_step=args.tight_step,
                packed_save=args.packed_save,
                assist_actor=args.assist_actor,
                bucket_step=args.bucket_step,
                shard_percent=args.shard_percent,
                micro=args.micro,
                learn_s=round(learn_s, 4),
                gpu_count=gpu_count if args.device.startswith("cuda") else 0,
                graph_step=args.graph_step,
                worker_gpu_mib=round(torch.cuda.max_memory_reserved(2) / 2**20)
                if args.gradient_worker
                else 0,
                steps=total,
                finished=count,
                asc=args.asc,
                floor_mean=float(np.mean([r["floor"] for r in eps])) if eps else None,
                wins=sum(r["won"] for r in eps),
                games=len(eps),
                act2=sum(r["act"] >= 2 for r in eps),
                act3=sum(r["act"] >= 3 for r in eps),
                max_floor=max((r["floor"] for r in eps), default=0),
                gpu_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20)
                if args.device.startswith("cuda")
                else 0,
                actor_gpu_mib=round(torch.cuda.max_memory_reserved(1) / 2**20) if args.actor_gpu else 0,
                cut=sum(r["truncated"] for r in eps),
                seconds=round(time.monotonic() - t, 2),
                **metrics,
            )
            row.update(data.get("_timing", {}))
            if fast is not None:
                row.update(
                    learn_graphs=fast.fast,
                    learn_eager=fast.slow,
                    act_graphs=actor.fast.fast,
                    act_eager=actor.fast.slow,
                )
            snapshot = False
            if course is not None:
                row["mix"] = course.weights()
                changed = course.ingest(eps, saved_seconds + time.monotonic() - clock_start, step)
                snapshot = course.snapshot_due()
                row.update(
                    active_s=round(course.clock, 3),
                    sps=round(
                        (step - start) * args.horizon * args.envs / (course.clock - saved_seconds), 1
                    ),
                    next_level=course.level,
                    focus=course.focus,
                    panel=course.panel if snapshot else None,
                    actor_count=args.envs,
                    first_win=course.first_win,
                )
                if changed and step < stop:
                    if future is not None:
                        future.result()
                        future = None
                    old_actor = actor
                    actor = Actor(args, step, course)
                    actor.fast = getattr(old_actor, "fast", None)
                    if args.pipeline:
                        future = submit(step)
            if args.curriculum and ladder.ingest(eps):
                # Never use a lower ascension fragment to update on the promoted stage.
                if future is not None:
                    future.result()
                    row["discarded_on_promotion"] = args.envs * args.horizon
                    future = None
                args.asc = config["asc"] = row["promoted_to"] = ladder.asc
                if step < stop:
                    old_actor = actor
                    actor = Actor(args, step)
                    actor.fast = getattr(old_actor, "fast", None)
                    if args.pipeline:
                        future = submit(step)
            print(json.dumps(row, allow_nan=False), file=sink, flush=True)
            stopping = course is not None and (run / "DRAIN").exists()
            if step == start + 1 or step % args.save_every == 0 or step == stop or snapshot or stopping:
                print(json.dumps(row), flush=True)
                save("latest.pt", step)
            if snapshot:
                if writer is not None:
                    writer.flush()
                dest = run / f"panel-{course.panel:06d}.pt"
                temp = dest.with_suffix(".part")
                torch.save(
                    dict(
                        args=config,
                        ema=ema.state_dict(),
                        engine=ENGINE,
                        step=step,
                        samples=total,
                        active_s=course.clock,
                        focus=course.focus,
                        kick_factor=kick,
                        panel=course.panel,
                    ),
                    temp,
                )
                temp.replace(dest)
            if stopping:
                stop = step
                break
            if args.milestone and step % args.milestone == 0:
                dest = run / f"ema-{step:05d}.pt"
                tmp = dest.with_suffix(".tmp")
                torch.save(
                    dict(args=config, ema=ema.state_dict(), engine=ENGINE, step=step, samples=total), tmp
                )
                tmp.replace(dest)
            if args.yield_ratio:
                time.sleep(min(5, (time.monotonic() - started) * args.yield_ratio))
    if writer is not None:
        writer.close()
    torch.save(
        dict(args=config, ema=ema.state_dict(), engine=ENGINE, step=stop, samples=total),
        run / "policy.tmp",
    )
    (run / "policy.tmp").replace(run / "policy.pt")


if __name__ == "__main__":
    main()
