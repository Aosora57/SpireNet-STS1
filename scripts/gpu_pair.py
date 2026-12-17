"""Share two devices only when allocation will affect at most one recognized job.

Use public process metadata only. Never record another user's command or arguments.
An ordinary parent (including a generic task scheduler) is not a DDP launcher.
"""

from itertools import combinations
from pathlib import Path
import re

PROC = Path("/proc")


def _argv(pid):
    return (PROC / str(pid) / "cmdline").read_bytes().strip(b"\0").split(b"\0")


def _identity(pid):
    info = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    # status, ppid, pgid, sid, ..., start_time
    return (PROC / str(pid)).stat().st_uid, int(info[1]), int(info[19])


def _role(pid):
    uid, parent, _ = _identity(pid)
    if parent <= 1:
        return None
    owner, _, born = _identity(parent)
    if owner != uid:
        return None
    launcher = _argv(parent)
    names = {Path(x.decode(errors="replace")).name for x in launcher[:6]}
    if not names.intersection(
        {"torchrun", "torch.distributed.run", "torch.distributed.launch", "deepspeed.launcher.launch"}
    ):
        return None
    # Same launcher instance and same entry point with identical non-rank options.
    argv = _argv(pid)
    if not argv or not argv[0]:
        return None
    args = re.sub(rb"\0--(?:local[-_])?rank(?:=|\0)\d+(?=\0|$)", b"", b"\0".join(argv))
    return (uid, parent, born, args)


def pair_reason(a, b):
    if not a["pids"] or not b["pids"]:
        return "idle"
    if len(a["pids"]) != 1 or len(b["pids"]) != 1:
        return None
    left, right = next(iter(a["pids"])), next(iter(b["pids"]))
    if left == right:
        return "same-process"
    try:
        group = _role(left)
        if group and group == _role(right):
            return "distributed-launcher"
    except (OSError, ValueError, IndexError):
        # No reliable proof of joint ownership or a PID vanished between samples.
        pass
    return None


def best_pair(cards):
    # Callers sort idle cards and lower utilization first.
    return next(((a, b) for a, b in combinations(cards, 2) if pair_reason(a, b)), None)
