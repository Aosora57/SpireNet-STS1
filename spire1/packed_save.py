"""Bounded atomic checkpoint writer for S36. No GPU work on the writer thread."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import torch


@torch.no_grad()
def freeze(obj):
    """Copy dense tensors in groups, preserving every tensor's shape, dtype and values."""
    chunks = defaultdict(list)

    def collect(v):
        if isinstance(v, dict):
            for item in v.values():
                collect(item)
        elif isinstance(v, (tuple, list)):
            for item in v:
                collect(item)
        elif torch.is_tensor(v):
            chunks[(v.device, v.dtype)].append(v)

    collect(obj)
    copies = {}
    for group in chunks.values():
        # torch.cat allocates new storage even on CPU. Only a fully materialised
        # CPU copy (no shared CUDA allocation or pending DMA) leaves this function.
        flat = torch.cat([v.detach().reshape(-1) for v in group]).cpu()
        i = 0
        for v in group:
            copies[id(v)] = flat[i : i + v.numel()].view_as(v)
            i += v.numel()
    return copy.deepcopy(obj, copies)


def write(folder, name, frozen):
    tmp = folder / (name + ".tmp")
    torch.save(frozen, tmp)
    tmp.replace(folder / name)


class Writer:
    def __init__(self, run):
        self.run = run
        self.pool = ThreadPoolExecutor(1)
        self.pending = None

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def submit(self, name, obj):
        self.flush()
        frozen = freeze(obj)
        self.pending = self.pool.submit(write, self.run, name, frozen)

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
