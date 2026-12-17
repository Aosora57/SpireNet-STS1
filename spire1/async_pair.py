"""PPO with one-fragment policy lag, staged transfers and length buckets.

The actor thread submits the next upload on a separate CUDA stream. At handoff
the learner copies that staging buffer into the fixed storage captured by its
graphs. The model snapshot and rollout order are unchanged. No stale queue.
"""

import copy
import time

import numpy as np
import torch

from . import s36
from .fast import fits, lengths
from .parallel import Worker

SHORT = (64, 16)
TIGHT = (56, 16)
WIDE = (96, 40)
SMALL = (48, 16)
LARGE = (128, 80)


def bucket_tags(n, a):
    """Pick the smallest safe layout. Class 4 always uses the unbounded path."""
    if (a <= 0).any():
        raise ValueError("Empty action set")
    tags = np.zeros_like(n, dtype=np.uint8)
    for entities, actions in (SMALL, SHORT, WIDE, LARGE):
        tags += (n > entities) | (a > actions)
    return tags


def bucket_plan(order, tiers, micro, share=0):
    """Partition one minibatch, pushing remainders upward without dropping or repeating rows."""
    tags = tiers[order]
    rest = order[:0]
    parts = []
    for tag, size in enumerate((micro, micro, 128, 64)):
        values = np.concatenate((order[tags == tag], rest))
        end = len(values) // size * size
        parts.append(values[:end].reshape(-1, size))
        rest = values[end:]
    tail = np.concatenate((rest, order[tags >= 4]))
    quota = len(order) * share // (100 * micro)
    taken = []
    for idx in (1, 0):
        n = min(quota, len(parts[idx]))
        taken.append(parts[idx][:n])
        parts[idx] = parts[idx][n:]
        quota -= n
    return parts, np.concatenate(taken), tail


def from_counts(n, a, short=SHORT):
    if (a == 0).any():
        raise ValueError("Empty action set")
    wide = (n > short[0]) | (a > short[1])
    dynamic = (n > WIDE[0]) | (a > WIDE[1])
    return wide.astype(np.uint8) + dynamic.astype(np.uint8)


def classify(obs, legal, short=SHORT):
    return from_counts(*lengths(obs, legal), short)


def schedule(order, tiers, micro, wide):
    """Use full short blocks. Fill spare wide slots with leftover short rows."""
    tags = tiers[order]
    short = order[tags == 0]
    end = len(short) // micro * micro
    large = np.concatenate((short[end:], order[tags == 1]))
    stop = len(large) // wide * wide
    return (
        short[:end].reshape(-1, micro),
        large[:stop].reshape(-1, wide),
        np.concatenate((large[stop:], order[tags == 2])),
    )


def share_short(blocks, batch_size):
    """At most a quarter of this minibatch, using existing full short blocks only."""
    count = min(max(0, len(blocks) - 1), batch_size // (4 * blocks.shape[1]))
    return blocks[count:], blocks[:count]


@torch.no_grad()
def flat_parameters(model):
    """A single cross-device copy per new EMA snapshot; all buffers are constant in S36."""
    params = list(model.parameters())
    if any(p.requires_grad for p in params):
        raise ValueError("Only frozen actor/EMA parameter storage may be rebound")
    flat = torch.nn.utils.parameters_to_vector(params)
    offset = 0
    for p in params:
        p.set_(flat[offset : offset + p.numel()].view_as(p))
        offset += p.numel()
    return flat


class AsyncPair:
    def __init__(self, net, args, sample, ema, acting):
        self.short = TIGHT if getattr(args, "tight_step", False) else SHORT
        if not fits(sample[0][:1], sample[1][:1], self.short).all():
            raise ValueError("Initial observation does not fit the short graph")
        self.args = args
        self.bucketed = getattr(args, "bucket_step", False)
        self.single = args.actor_gpu == 0
        if not self.single:
            self.source = flat_parameters(ema)
            self.target = flat_parameters(acting)
        cfg = copy.copy(args)
        cfg.micro = min(128, max(32, args.micro // 2))
        self.wide = cfg.micro
        self.worker = w = Worker(net, cfg, sample, WIDE)
        self.short_ids = torch.arange(args.micro, device=w.device)
        self.short_graph = w.capture(self.short_ids, self.short)
        if self.bucketed:
            self.large_ids = torch.arange(64, device=w.device)
            self.bucket_graphs = (
                (self.short_ids, w.capture(self.short_ids, SMALL)),
                (self.short_ids, self.short_graph),
                (w.ids, w.graph),
                (self.large_ids, w.capture(self.large_ids, LARGE)),
            )
        w.check_storage()
        self.fast = self.slow = 0
        self.helper = None
        self.helper_copy = None
        if getattr(args, "assist_actor", False):
            # Inference reads a frozen EMA. This other model runs on its own stream
            # and sees the live learner parameters for one minibatch at a time.
            replica = copy.deepcopy(net).to("cuda:1")
            self.helper = Worker(replica, args, sample, self.short)
            self.helper_stream = torch.cuda.Stream(device=self.helper.device)
            self.helper_stream.wait_stream(torch.cuda.current_stream(self.helper.device))
            self.extra_grad = torch.empty_like(w.grad)
            self.extra_stats = torch.empty_like(w.stats)
        if self.single:
            # Share the learner with the actor. No second device buffer or pinned host copy.
            return
        # The pinned host memory is reused only after the previous transfer has completed.
        self.host = {k: torch.empty_like(v, device="cpu", pin_memory=True) for k, v in w.data.items()}
        self.next = {k: torch.empty_like(v) for k, v in w.data.items()}
        self.upload = torch.cuda.Stream(device=w.device)
        self.upload.wait_stream(torch.cuda.current_stream(w.device))
        self.pending = None
        self.current = None

    def snapshot(self):
        self.target.copy_(self.source)

    def stage(self, sample):
        """Producer, invoked exactly once at the end of each actor fragment."""
        started = time.monotonic()
        with torch.cuda.device(self.worker.device), torch.cuda.stream(self.upload):
            self.upload.synchronize()
            if self.helper_copy is not None:
                self.helper_copy.synchronize()
            for k in s36.FIELDS:
                self.host[k].copy_(sample[k])
                self.next[k].copy_(self.host[k], non_blocking=True)
            tiers = sample.get("_tiers")
            if tiers is None:
                sizes = lengths(sample["obs"], sample["legal"])
                tiers = bucket_tags(*sizes) if self.bucketed else from_counts(*sizes, self.short)
            self.pending = tiers, time.monotonic() - started

    def accept(self):
        """Consumer, before launching the next fragment. Allow staged storage reuse."""
        if self.pending is None:
            raise RuntimeError("Missing staged rollout")
        self.current, self.pending = self.pending, None
        stream = torch.cuda.current_stream(self.worker.device)
        stream.wait_stream(self.upload)
        for k, dst in self.worker.data.items():
            dst.copy_(self.next[k], non_blocking=True)
        self.upload.wait_stream(stream)
        if self.bucketed and self.helper is not None:
            # Use pinned CPU data on the helper instead of a full inter-device
            # rollout copy. Only normalized advantages must follow normalization.
            with torch.cuda.device(self.helper.device), torch.cuda.stream(self.helper_stream):
                for k, dst in self.helper.data.items():
                    if k != "adv":
                        dst.copy_(self.host[k], non_blocking=True)
                self.helper_copy = self.helper_stream.record_event()

    def bucket_minibatch(self, order, tiers, counts):
        w = self.worker
        blocks, extra, tail = bucket_plan(order, tiers, self.args.micro, self.args.shard_percent)
        packed = np.concatenate([a.ravel() for a in blocks] + [tail])
        ids = torch.from_numpy(packed).to(w.device, non_blocking=True)
        if len(extra):
            h = self.helper
            self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                h.weights.copy_(w.weights, non_blocking=True)
                h.counts.copy_(counts, non_blocking=True)
                h.grad.zero_()
                h.stats.zero_()
                h.blocks = torch.from_numpy(extra).to(h.device, non_blocking=True)
                h.replay()
            self.assisted += extra.size
        w.grad.zero_()
        w.stats.zero_()
        w.counts.copy_(counts)
        pos = 0
        for part, (buffer, graph) in zip(blocks, self.bucket_graphs):
            for group in ids[pos : pos + part.size].view(part.shape).unbind():
                buffer.copy_(group)
                graph.replay()
            pos += part.size
            self.fast += len(part)
        if len(tail):
            for ix in ids[pos:].split(64):
                w.accumulate(ix, None)
                self.slow += 1
        if len(extra):
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                self.extra_grad.copy_(h.grad, non_blocking=True)
                self.extra_stats.copy_(h.stats, non_blocking=True)
            torch.cuda.current_stream(w.device).wait_stream(self.helper_stream)
            w.grad.add_(self.extra_grad)
            w.stats.add_(self.extra_stats)
        return (
            w.stats.tolist(),
            blocks[0].size + blocks[1].size + extra.size,
            blocks[2].size + blocks[3].size,
            tail.size,
        )

    def minibatch(self, order, tiers, counts):
        if self.bucketed:
            return self.bucket_minibatch(order, tiers, counts)
        w = self.worker
        short, wide, dynamic = schedule(order, tiers, self.args.micro, self.wide)
        n_short = short.size
        assisted = False
        if self.helper is not None:
            short, extra = share_short(short, len(order))
            if len(extra):
                assisted = True
                h = self.helper
                self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
                with torch.cuda.stream(self.helper_stream):
                    h.weights.copy_(w.weights, non_blocking=True)
                    h.prepare((extra, np.empty(0, dtype=np.int64)), counts)
                    h.replay()
                self.assisted += extra.size
        w.grad.zero_()
        w.stats.zero_()
        w.counts.copy_(counts)
        # Enqueue all indices before issuing any graph, avoiding mid-backward host sync.
        tiny_ids, large_ids, rest = (torch.from_numpy(a).to(w.device) for a in (short, wide, dynamic))
        for block in tiny_ids.unbind():
            self.short_ids.copy_(block)
            self.short_graph.replay()
        for block in large_ids.unbind():
            w.ids.copy_(block)
            w.graph.replay()
        if len(rest):
            for ix in rest.split(min(64, self.wide)):
                w.accumulate(ix, None)
                self.slow += 1
        if assisted:
            # Both shards used full-minibatch denominators. Sum before a single
            # clipping/AdamW/EMA update. Do not synchronize the actor's stream.
            with torch.cuda.stream(self.helper_stream):
                self.extra_grad.copy_(h.grad, non_blocking=True)
                self.extra_stats.copy_(h.stats, non_blocking=True)
            torch.cuda.current_stream(w.device).wait_stream(self.helper_stream)
            w.grad.add_(self.extra_grad)
            w.stats.add_(self.extra_stats)
        self.fast += n_short // self.args.micro + len(wide)
        return w.stats.tolist(), n_short, wide.size, dynamic.size

    def learn(self, ema, opt, sample):
        w = self.worker
        d = w.data
        if self.single:
            started = time.monotonic()
            tiers = sample.get("_tiers")
            if tiers is None:
                tiers = classify(sample["obs"], sample["legal"], self.short)
            for k, dest in d.items():
                dest.copy_(sample[k])
            staging_s = time.monotonic() - started
        else:
            if self.current is None:
                raise RuntimeError("accept the staged rollout before learning")
            tiers, staging_s = self.current
            self.current = None
        choices = s36.normalize(d)
        self.assisted = 0
        if self.helper is not None:
            # Copy after global advantage normalization, before any learner writes.
            self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.stream(self.helper_stream):
                for k, v in d.items():
                    if not self.bucketed or k == "adv":
                        self.helper.data[k].copy_(v, non_blocking=True)
        metrics, scale = [], 1.0
        n_short = n_wide = n_dynamic = 0
        for _ in range(self.args.epochs):
            order = torch.randperm(len(choices), device=w.device)
            host_order = order.cpu().numpy()
            for begin in range(0, len(order), self.args.batch):
                ids = order[begin : begin + self.args.batch]
                counts = torch.stack(
                    (
                        choices[ids].sum().float(),
                        d["known"][ids].sum(),
                        d["resolved"][ids].sum(),
                        d["adv"].new_full((), len(ids)),
                    )
                ).clamp_min_(1)
                scores, n, m, r = self.minibatch(host_order[begin : begin + len(ids)], tiers, counts)
                n_short += n
                n_wide += m
                n_dynamic += r
                row, scale = s36.apply_step(w.net, ema, opt, self.args, scores, scale, False)
                metrics.append(row)
                if scores[5] > 0.03:
                    break
        w.check_storage()
        if self.helper is not None:
            self.helper.check_storage()
        return dict(
            s36.summarize(metrics),
            minibatches=len(metrics),
            staging_s=round(staging_s, 4),
            short_rows=n_short,
            wide_rows=n_wide,
            dynamic_rows=n_dynamic,
            assisted_rows=self.assisted,
        )
