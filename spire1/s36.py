"""Single-learner Ironclad training based on SpireNet S36v2, adapted to OBS_VERSION 3."""

from functools import lru_cache

import torch
import torch.nn.functional as F

# Engine screen IDs: invalid, event, reward, boss relic, select, map, chest, rest, shop, battle.
EXPLORATION = (0, 0.02, 0.02, 0, 0, 0.01, 0, 0.03, 0.02, 0)
ENTROPY = (0.006, 0.006, 0.03, 0.006, 0.006, 0.006, 0.006, 0.03, 0.03, 0.006)
UNIFORM_KL = (0, 0.001, 0.003, 0, 0.0005, 0.001, 0, 0.003, 0.003, 0.0005)
S49_EXPLORATION = (0, 0.025, 0.025, 0, 0, 0.01, 0, 0.025, 0.025, 0)
S49_ENTROPY = tuple(0.0028 if e == 0.006 else e for e in ENTROPY)


@lru_cache(maxsize=32)
def _lookup(values, device, dtype):
    return torch.tensor(values, device=device, dtype=dtype)


def table(x, values):
    return _lookup(tuple(values), x.device, x.dtype)[x[:, 6].long()]


def rollout_dist(logits, legal, x, s49=False):
    # The STS1 reward page may also include gold/relic/potion options.
    eps = table(x, S49_EXPLORATION if s49 else EXPLORATION)[:, None]
    if s49:
        logits = logits.float() / torch.where(x[:, 7:8].bool(), 0.85, 1.0)
    return (1 - eps) * logits.float().softmax(-1) + eps * legal.float() / legal.sum(
        1, keepdim=True
    ).clamp_min(1)


def ema_rate(decay, step):
    return 1.0 - min(decay, (1.0 + step) / (10.0 + step))


def kick_weight(step, release, fade):
    return 1.0 if release is None else max(0.0, 1.0 - (step - release + 1) / fade)


def kick_terms(z, t, x, legal, w, count, *, a10_only=False):
    # Both base policies use the same committed slots, before exploration or temperature.
    smooth = (x[:, 6:7] == 1).float() * 0.05
    q = t["logits"].masked_fill(~legal, -torch.inf).float().softmax(1)
    q = q * (1.0 - smooth) + smooth * legal.float() / legal.sum(1, keepdim=True)
    lp = z["logits"].float().log_softmax(1).masked_fill(~legal, 0)
    value_error = (t["value"] - z["value"]).square()
    if a10_only:
        # Keep global minibatch denominators on both GPUs. Zero BOTH terms outside A10.
        guided = x[:,5]==10
        w = w*guided
        value_error = value_error*guided
    pi = ((q * (q.clamp_min(1e-30).log() - lp)).sum(1) * w).sum()
    value = value_error.sum() / count
    return pi, value


FIELDS = ("obs", "legal", "action", "logp", "adv", "ret", "win_y", "floor_y", "hp_y", "known", "resolved")


def normalize(d):
    choices = d["legal"].sum(-1) > 1
    A = d["adv"]
    for kind in (True, False):
        m = choices & (d["obs"][:, 7].bool() == kind)
        z = A[m]
        if z.numel() > 1:
            A[m] = (z - z.mean()) / (z.std(unbiased=False) + 1e-6)
    return choices


def backward(net, z, d, w, tot_known, tot_hp, batch_size, args, distil, kick, teacher, teacher_layout=None):
    """Contributions use denominators from the full minibatch across all workers."""
    x, legal, A = d["obs"], d["legal"], d["adv"]
    p = rollout_dist(z["logits"], legal, x, args.s49)
    logp = p.clamp_min(1e-25).log()
    logratio = logp.gather(1, d["action"][:, None]).squeeze(1) - d["logp"]
    ratio = logratio.exp()
    kl = ((ratio - 1 - logratio) * w).sum().detach()
    gain = (torch.minimum(ratio * A, ratio.clamp(0.8, 1.2) * A) * w).sum()
    entropy = -(logp * p).sum(1)
    ent = (entropy * w).sum()
    ent_bonus = (table(x, S49_ENTROPY if args.s49 else ENTROPY) * entropy * w).sum()
    # KL(uniform legal actions || unperturbed model).
    lp = z["logits"].log_softmax(1).masked_fill(~legal, 0)
    n = legal.sum(1).float()
    regularizer = ((-(lp.sum(1) / n) - n.log()) * table(x, UNIFORM_KL) * w).sum()
    vf = -(net.value_dist(d["ret"]) * z["value_logits"].log_softmax(1)).sum() / batch_size
    win = F.binary_cross_entropy_with_logits(z["pwin_logit"], d["win_y"], reduction="none")
    floors = (z["floors_pred"] - d["floor_y"]).square()
    hp = (z["hp_pred"] - d["hp_y"]).square()
    aux = ((win + floors) * d["known"]).sum() / tot_known + (hp * d["resolved"]).sum() / tot_hp
    loss = 0.5 * vf + 0.1 * aux
    if "turn_outcomes" in z:
        from .turn import outcome_loss
        loss = loss + 0.12 * outcome_loss(z,d,tot_hp)
    if args.s49:
        loss = loss + 0.15 * (win * d["known"]).sum() / tot_known
    if not distil:
        loss = loss - gain - ent_bonus + regularizer
    kpi = kv = vf.new_zeros(())
    # Captured S49 graphs read a scalar buffer. A distinct PPO graph avoids
    # executing the teacher at all when the fade reaches zero.
    if torch.is_tensor(kick) or kick > 0:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            if getattr(args, "teacher_cache", False):
                from .amd_frozen import teacher_outputs
                t = teacher_outputs(teacher, x, legal, teacher_layout)
            else:
                t = teacher(x, legal, teacher_layout) if teacher_layout is not None else teacher(x, legal)
        kpi, kv = kick_terms(z, t, x, legal, w, batch_size, a10_only=getattr(args,"a20_mix",False))
        # S49's value coefficient multiplies half the squared value error.
        loss = loss + kick * (
            getattr(args, "kick_pi", 1.0) * kpi + (0.5 * getattr(args, "kick_v", 0.5)) * kv
        )
    loss.backward()
    return torch.stack(
        [
            loss.detach(),
            -gain.detach(),
            vf.detach(),
            ent.detach(),
            aux.detach(),
            kl,
            kpi.detach(),
            kv.detach(),
        ]
    )


def apply_step(net, ema, opt, args, scores, scale, distil):
    brake = 0.004 if args.s49 else 0.01
    if not distil:
        scale = min(scale, brake / max(brake, scores[5]))
    for group in opt.param_groups:
        group["lr"] = args.lr * scale
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    t = opt.param_groups[0].get("ema_steps", 0)
    with torch.no_grad():
        torch._foreach_lerp_(
            list(ema.parameters()), [p.detach() for p in net.parameters()], ema_rate(args.ema, t)
        )
    opt.param_groups[0]["ema_steps"] = t + 1
    return scores + [float(norm), scale], scale


def summarize(metrics):
    keys = [
        "loss",
        "policy",
        "critic",
        "entropy",
        "aux",
        "approx_kl",
        "kick_kl",
        "kick_v_mse",
        "grad_norm",
        "lr_scale",
    ]
    result = {k: sum(vals) / len(metrics) for k, vals in zip(keys, zip(*metrics))}
    return result


def learn(net, ema, opt, sample, args, step, teacher=None, kick=0.0, fast=None, *, gate=None):
    distil = args.s49 and args.phase == 0
    if fast is not None:
        from .fast import fits

        small = fits(sample["obs"], sample["legal"], fast.layout)
    if gate is not None:
        gate("transfer")
    d = {k: t.to(args.device) for k, t in sample.items() if k in FIELDS}
    choices = normalize(d)
    A = d["adv"]
    net.train()
    metrics = []
    scale = 1.0
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(A), device=args.device).split(args.batch):
            if fast is not None:
                # Replayed backwards reuse the graph's outputs. Accumulate into
                # independent storage even on the first microbatch.
                for param in net.parameters():
                    if param.requires_grad and param.grad is None:
                        param.grad = torch.zeros_like(param)
            opt.zero_grad(set_to_none=fast is None)
            denom = choices[ids].sum().clamp_min(1)
            tot_known = d["known"][ids].sum().clamp_min(1)
            tot_hp = d["resolved"][ids].sum().clamp_min(1)
            parts = []
            if fast is not None:
                order = ids.cpu().numpy()
                ok = small[order]
                if not ok.all():
                    ids = torch.as_tensor(
                        order[(-ok.astype("i")).argsort(kind="stable")], device=args.device
                    )
                fast_n = int(ok.sum())
            for pos, ix in enumerate(ids.split(args.micro)):
                if gate is not None:
                    gate("microbatch")
                x = d["obs"][ix]
                legal = d["legal"][ix]
                w = choices[ix].float() / denom
                if fast is not None:
                    z = fast.run(x, legal, (pos + 1) * args.micro <= fast_n)
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                        z = net(x, legal)
                piece = {k: d[k][ix] for k in FIELDS[2:]}
                piece.update(obs=x, legal=legal)
                parts.append(
                    backward(net, z, piece, w, tot_known, tot_hp, len(ids), args, distil, kick, teacher)
                )
            scores = torch.stack(parts).sum(0).tolist()
            if gate is not None:
                gate("optimizer")
            row, scale = apply_step(net, ema, opt, args, scores, scale, distil)
            metrics.append(row)
            if (args.s49 or fast is not None) and not distil and scores[5] > 0.03:
                break
    result = summarize(metrics)
    if args.s49:
        result.update(kick_factor=kick, phase=args.phase, minibatches=len(metrics))
    return result
