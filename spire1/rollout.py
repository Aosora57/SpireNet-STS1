"""S36 sampling with one blocking GPU read per decision batch.

Bootstrapping and terminal transitions use the same value and reward rules as Actor.
The GPU receives the unmodified engine mask. Its committed mask is also reconstructed
from the saved public state on the CPU, once per fragment, for training.
"""

from time import perf_counter as now
import numpy as np
import torch
from . import s36
from .async_pair import SHORT, TIGHT, WIDE, from_counts, bucket_tags
from .fast import fits, lengths
from .model import policy_mask

COMMON = (72, 32)


def sample_cdf(p, u):
    cdf = p.cumsum(dim=1)
    total = cdf[:, -1]
    # Strict inequality skips zero-probability plateaus even at the endpoints.
    threshold = torch.minimum(u * total, total * (1.0 - torch.finfo(torch.float32).eps))
    a = (cdf <= threshold[:, None]).sum(1)
    return a, p.gather(1, a[:, None]).squeeze(1).log()


def decide(model, x, m, u, layout):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=x.is_cuda):
        z = model(x, m, layout, actor_only=True)
    prob = s36.rollout_dist(z["logits"], z["legal"], x)
    action, logp = sample_cdf(prob, u)
    value = z["value_logits"].softmax(-1) @ model.centers
    return torch.stack((action.float(), logp, value), 1)


class RolloutGraphs:
    """Pre-allocated input/output. Replayed only when every state fits."""

    @torch.no_grad()
    def __init__(self, model, n, sample):
        self.device = next(model.parameters()).device
        self.model = model.eval()
        self.fast = self.slow = self.wide = 0
        self.graphs = {}
        x, m = sample
        if not fits(x[:1], m[:1], COMMON).all():
            raise ValueError("Initial observation does not fit the short graph")
        with torch.cuda.device(self.device):
            self.x = x[:1].to(self.device).repeat(n, 1)
            self.m = m[:1].to(self.device).repeat(n, 1)
            self.u = torch.zeros(n, device=self.device)
            self.host = torch.empty((n, 3), dtype=torch.float32, pin_memory=True)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for layout in (COMMON, WIDE):
                    for _ in range(3):
                        decide(model, self.x, self.m, self.u, layout)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        result = decide(model, self.x, self.m, self.u, layout)
                    self.graphs[layout] = (g, result)
            torch.cuda.current_stream().wait_stream(stream)

    def draw(self, x, m, u, entities, actions):
        self.x.copy_(x, non_blocking=True)
        self.m.copy_(m, non_blocking=True)
        self.u.copy_(u, non_blocking=True)
        for layout in (COMMON, WIDE):
            if entities <= layout[0] and actions <= layout[1]:
                self.fast += 1
                self.wide += int(layout == WIDE)
                g, result = self.graphs[layout]
                g.replay()
                break
        else:
            self.slow += 1
            result = decide(self.model, self.x, self.m, self.u, None)
        self.host.copy_(result)
        return self.host


@torch.no_grad()
def collect(actor, model, version):
    from .train import rewards, targets

    started = now()
    env, args = actor.env, actor.args
    n, h = args.envs, args.horizon
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    model.eval()
    # Use views of the original engine arrays throughout. The owners live in env.
    groups, pos = [], 0
    for count, e in env.groups:
        sl = slice(pos, pos + count)
        groups.append((sl, e, e.obs, e.mask, e.terminated, e.truncated, e.won, e.final_obs))
        pos += count
    assert pos == n
    obs = torch.empty((h, n, 1761), pin_memory=cuda, dtype=torch.float32)
    legal = torch.empty((h, n, 146), pin_memory=cuda, dtype=torch.bool)
    uniforms = torch.empty((h, n), pin_memory=cuda).uniform_(generator=actor.rng)
    x, masks = obs.numpy(), legal.numpy()
    data = np.empty((h, n, 3), dtype=np.float32)
    next_info = np.empty((h, n, 9), dtype=np.float32)
    term, cut, won = np.empty((3, h, n), dtype=np.bool_)
    tiers = np.empty((h, n), dtype=np.uint8)
    short = TIGHT if getattr(args, "tight_step", False) else SHORT
    episodes = []
    timing = dict(input_s=0.0, decision_s=0.0, env_s=0.0, result_s=0.0)
    wide_start = actor.fast.wide if cuda else 0
    for i in range(h):
        t = now()
        for sl, _, o, m, *_ in groups:
            x[i, sl] = o
            masks[i, sl] = m
        counts, options = lengths(obs[i], legal[i])
        # Legal counts here are upper bounds, before committing multi-select picks.
        tiers[i] = (
            bucket_tags(counts, options)
            if getattr(args, "bucket_step", False)
            else from_counts(counts, options, short)
        )
        t1 = now()
        if cuda:
            out = actor.fast.draw(obs[i], legal[i], uniforms[i], counts.max(), options.max())
        else:
            out = decide(model, obs[i], legal[i], uniforms[i], None)
        data[i] = out.numpy()
        actions = data[i, :, 0].astype(np.int32)
        t2 = now()
        if env.step(actions):
            raise RuntimeError("invalid action")
        t3 = now()
        for sl, _, o, _, ended, cuts, wins, _ in groups:
            next_info[i, sl] = o[:, :9]
            term[i, sl], cut[i, sl], won[i, sl] = ended, cuts, wins
        done = term[i] | cut[i]
        if done.any():
            for sl, _, _, _, _, _, _, final in groups:
                which = done[sl]
                if which.any():
                    next_info[i, sl][which] = final[which, :9]
            episodes.extend(env.pop_episodes())
        timing["input_s"] += t1 - t
        timing["decision_s"] += t2 - t1
        timing["env_s"] += t3 - t2
        timing["result_s"] += now() - t3
    if not np.isfinite(data).all():
        raise FloatingPointError("non-finite rollout decision")
    # Bootstrap remains the full precision forward used in the previous collector.
    boot = model(torch.tensor(env.obs, device=device), torch.tensor(env.mask, device=device))[
        "value"
    ].cpu()
    valid = policy_mask(obs.flatten(0, 1), legal.flatten(0, 1)).view_as(legal)
    a, logp, v = torch.from_numpy(data).unbind(2)
    actions = a.long()
    if not valid.gather(2, actions[..., None]).all():
        raise RuntimeError("invalid committed action")
    done = term | cut
    y = next_info.reshape(-1, 9)
    hp = (y[:, 0] / np.maximum(1, y[:, 1])).clip(0, 1)
    reward = rewards(x.reshape(-1, 1761), y, done.ravel(), won.ravel())
    raw = dict(
        obs=obs,
        legal=valid,
        action=actions,
        logp=logp.contiguous(),
        value=v.contiguous(),
        end=torch.from_numpy(done),
        won=torch.from_numpy(won),
        cut=torch.from_numpy(cut),
        next_floor=torch.from_numpy(next_info[:, :, 3].copy()),
        next_battle=torch.from_numpy(next_info[:, :, 7] > 0),
        next_hp=torch.from_numpy(hp.reshape(h, n)),
        reward=torch.from_numpy(reward.reshape(h, n)),
    )
    raw.update(targets(raw, boot, 1.0, 0.99, 50.0))
    sample = {k: t.flatten(0, 1) for k, t in raw.items()}
    sample["_tiers"] = tiers.ravel()
    timing["finish_s"] = now() - started - sum(timing.values())
    timing["actor_wide"] = actor.fast.wide - wide_start if cuda else 0
    sample["_timing"] = {k: round(v, 6) for k, v in timing.items()}
    return sample, episodes, version
