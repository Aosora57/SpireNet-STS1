"""Fixed-shape CUDA paths. Check each row against the public OBS3 layout on the host first.
Outliers always fall back to full dynamic compaction, never a truncated view.
"""

import torch
from torch import nn
import numpy as np


def lengths(obs, legal):
    x = obs.numpy()
    b = len(x)

    def cnt(start, end, width):
        return (x[:, start:end:width] > 0).sum(axis=1)

    n = (
        2
        + cnt(993, 1253, 52)
        + cnt(1253, 1313, 6)
        + cnt(17, 22, 1)
        + cnt(322, 706, 6)
        + cnt(706, 898, 2)
        + cnt(32, 112, 2)
        + np.any(x[:, 112:322].reshape(b, 15, 14) != 0, axis=2).sum(1)
        + np.any(x[:, 1313:1697:2].reshape(b, 3, 64) > 0, axis=2).sum(1)
    )
    count = legal.numpy().sum(1)
    return n, count


def fits(obs, legal, layout):
    n, count = lengths(obs, legal)
    return (n <= layout[0]) & (count <= layout[1]) & (count > 0)


class Features(nn.Module):
    def __init__(self, model, layout):
        super().__init__()
        self.model = model
        self.layout = layout

    def forward(self, o, m):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            z = self.model(o, m, self.layout)
        return tuple(z[k] for k in ("logits", "value_logits", "pwin_logit", "floors_pred", "hp_pred"))


class Fast:
    def __init__(self, model, n, sample, learner=False, layout=(96, 40)):
        self.model = model
        self.device = next(model.parameters()).device
        self.layout = layout
        self.n = n
        self.fast = self.slow = 0
        x, m = sample
        assert fits(x[:1], m[:1], layout).all()
        with torch.cuda.device(self.device):
            self.x = x[:1].to(self.device).repeat(n, 1)
            self.m = m[:1].to(self.device).repeat(n, 1)
            wrap = Features(model, layout)
            if learner:
                # PyTorch replays a paired forward and backward. Optimizer / EMA stay outside the graphs.
                self.call = torch.cuda.make_graphed_callables(
                    wrap, (self.x, self.m), num_warmup_iters=3, allow_unused_input=True
                )
            else:
                wrap.eval()
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.no_grad(), torch.cuda.stream(stream):
                    for _ in range(3):
                        wrap(self.x, self.m)
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=stream):
                        self.out = wrap(self.x, self.m)
                torch.cuda.current_stream().wait_stream(stream)
                self.call = None

    def run(self, x, m, ok):
        if len(x) != self.n or not ok:
            self.slow += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(x, m)
        self.fast += 1
        if self.call is None:
            self.x.copy_(x)
            self.m.copy_(m)
            self.graph.replay()
            vals = self.out
        else:
            vals = self.call(x, m)
        z = dict(zip(("logits", "value_logits", "pwin_logit", "floors_pred", "hp_pred"), vals))
        z["value"] = z["value_logits"].softmax(-1) @ self.model.centers
        z["legal"] = torch.isfinite(z["logits"])
        return z
