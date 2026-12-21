"""S49 phase-1 PPO on two asynchronous devices. The student and EMA have one optimizer."""

import copy

import numpy as np
import torch

from .async_pair import LARGE, SHORT, SMALL, WIDE, AsyncPair, flat_parameters
from .fast import fits
from .parallel import Worker
from .s49_pair import part_loss

LAYOUTS = ((40, 16), SMALL, SHORT, WIDE, LARGE)


def sizes(micro, compact=False):
    # Roughly bound tokens per replay. The last tier handles the upward carry.
    if compact and micro > 192:
        # Spend the extra rows only on the dominant 40-token shape.
        return (micro, 192, 128, 80, 32)
    return (micro, micro, min(192, 3 * micro // 4), min(128, micro // 2), 32)


def partition(order, tiers, widths, percent):
    """Use full blocks on both cards. Carry remainders only to larger layouts."""
    tag = tiers[order]
    carry = order[:0]
    left, right = [], []
    total = sent = 0
    for i, width in enumerate(widths):
        selected = np.concatenate((order[tag == i], carry))
        n = len(selected) // width
        blocks = selected[: n * width].reshape(n, width)
        carry = selected[n * width :]
        total += n * width
        count = min(n, max(0, (total * percent - sent * 100 + width * 50) // (100 * width)))
        sent += count * width
        left.append(blocks[count:])
        right.append(blocks[:count])
    tail = np.concatenate((carry, order[tag >= len(widths)]))
    return left, right, tail


class BucketWorker(Worker):
    def __init__(self, net, teacher, args, sample):
        self.teacher = teacher.requires_grad_(False).eval()
        self.factor = torch.ones((), device=next(net.parameters()).device)
        self.guided = True
        self.widths = sizes(args.micro, getattr(args, "lean_snapshot", False))
        shapes = list(zip(self.widths, LAYOUTS, strict=True))
        # Shared graph scratch is safe: each replay completes its backward pass before reuse.
        super().__init__(net, args, sample, LAYOUTS[0], prewarm=shapes[1:])
        with torch.cuda.device(self.device):
            self.bank = [(self.ids, self.graph)]
            for width, layout in shapes[1:]:
                ids = torch.arange(width, device=self.device)
                self.bank.append((ids, self.capture(ids, layout)))
            # Capture both branches before the actor thread starts. Capturing inside
            # learn() at the end of the fade would race with the next CUDA rollout.
            self.guided = False
            # Guided warmup already ran the complete PPO path for every shape.
            # Repeating those eager allocations next to the live pool doubles peak memory.
            self.prewarmed.add((len(self.ids), self.layout))
            self.independent = [
                (ids, self.capture(ids, layout))
                for (ids, _), layout in zip(self.bank, LAYOUTS, strict=True)
            ]
            self.guided = True
        self.check_storage()

    def set_factor(self, factor):
        if not 0 <= factor <= 1:
            raise ValueError("Invalid teacher weight")
        if not self.guided and factor > 0:
            raise ValueError("Cannot return to guided training without a restart")
        self.factor.fill_(factor)
        if self.guided and factor == 0:
            self.guided = False
            self.bank = self.independent

    def accumulate(self, ids, layout):
        d = {k: t[ids] for k, t in self.data.items()}
        kick = self.factor if self.guided else 0.0
        self.stats.add_(part_loss(self.net, self.teacher, d, self.counts, self.args, kick, layout))

    def run_blocks(self, blocks, counts, tail=None):
        self.counts.copy_(counts, non_blocking=True)
        self.grad.zero_()
        self.stats.zero_()
        parts = [b.ravel() for b in blocks]
        if tail is not None:
            parts.append(tail)
        ids = torch.from_numpy(np.concatenate(parts)).to(self.device, non_blocking=True)
        pos = 0
        for groups, (buf, graph) in zip(blocks, self.bank, strict=True):
            for group in ids[pos : pos + groups.size].view(groups.shape).unbind():
                buf.copy_(group)
                graph.replay()
            pos += groups.size
        if tail is not None and tail.size:
            for group in ids[pos:].split(16):
                self.accumulate(group, None)


class AsyncKick(AsyncPair):
    """Reuse S36 staging, one-fragment lag, normalization, clipping and flat EMA updates."""

    def __init__(self, net, teacher, args, sample, ema, acting):
        if not fits(sample[0][:1], sample[1][:1], LAYOUTS[0]).all():
            raise ValueError("First S49 sample does not fit the smallest training graph")
        self.args = args
        self.pace = None
        self.single = self.solo_overlap = False
        self.bucketed = self.wide_learner = True
        self.short = SHORT
        self.fast = self.slow = 0
        self.source, self.target = flat_parameters(ema), flat_parameters(acting)
        solo = getattr(args, "s49_solo", False)
        if not solo:
            replica = copy.deepcopy(net).to("cuda:1")
            other = copy.deepcopy(teacher).to("cuda:1")
        self.worker = w = BucketWorker(net, teacher, args, sample)
        self.helper = None
        if not solo:
            self.helper = h = BucketWorker(replica, other, args, sample)
            self.helper_stream = torch.cuda.Stream(device=h.device)
            self.helper_stream.wait_stream(torch.cuda.current_stream(h.device))
            self.extra_grad, self.extra_stats = torch.empty_like(w.grad), torch.empty_like(w.stats)
        self.host = {k: torch.empty_like(v, device="cpu", pin_memory=True) for k, v in w.data.items()}
        self.next = self.host
        self.upload = torch.cuda.Stream(device=w.device)
        self.upload.wait_stream(torch.cuda.current_stream(w.device))
        self.helper_copy = self.current = self.pending = None

    def stage(self, sample):
        if "_tiers" not in sample:
            raise ValueError("Missing S49 rollout tiers")
        super().stage(sample)

    def bucket_minibatch(self, order, tiers, counts):
        w, h = self.worker, self.helper
        left, right, tail = partition(order, tiers, w.widths, self.args.shard_percent)
        peer_rows = sum(g.size for g in right)
        if peer_rows and h is None:
            raise RuntimeError("unexpected peer rows in solo mode")
        if peer_rows:
            self.helper_stream.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                h.weights.copy_(w.weights, non_blocking=True)
                h.run_blocks(right, counts)
        w.run_blocks(left, counts, tail)
        if peer_rows:
            with torch.cuda.device(h.device), torch.cuda.stream(self.helper_stream):
                self.extra_grad.copy_(h.grad, non_blocking=True)
                self.extra_stats.copy_(h.stats, non_blocking=True)
            torch.cuda.current_stream(w.device).wait_stream(self.helper_stream)
            w.grad.add_(self.extra_grad)
            w.stats.add_(self.extra_stats)
        self.assisted += peer_rows
        self.fast += sum(len(g) for g in left + right)
        self.slow += (tail.size + 15) // 16
        n = sum(g.size for g in left[:3] + right[:3])
        return w.stats.tolist(), n, len(order) - tail.size - n, tail.size

    def learn(self, ema, opt, sample, kick):
        self.worker.set_factor(kick)
        # Neither the actor nor the learner writes to the other model's buffers.
        # Fence the helper before reading the new scalar or switching graphs.
        if self.helper is not None:
            with torch.cuda.device(self.helper.device):
                torch.cuda.current_stream().wait_stream(self.helper_stream)
                self.helper.set_factor(kick)
                self.helper_stream.wait_stream(torch.cuda.current_stream())
        metrics = super().learn(ema, opt, sample)
        total = sum(metrics[k] for k in ("short_rows", "wide_rows", "dynamic_rows"))
        return dict(metrics, phase=1, kick_factor=kick, s49_pair=True, trained_rows=total)
