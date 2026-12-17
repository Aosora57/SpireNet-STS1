"""Launch a guarded Spire1 job on Linux using the project-wide physical GPU allowlist.
This wrapper never signals a process it did not start. It uses no device-wide settings.
"""

import argparse, fcntl, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
from spire1.devices import ALLOWED, MAX_CARDS, query
from scripts.gpu_pair import best_pair, pair_reason


def status():
    cards = {
        u: dict(index=int(i), free=int(free), load=int(util), pids=set())
        for i, u, free, util, name in query("gpu", "index,uuid,memory.free,utilization.gpu,name")
        if int(i) in ALLOWED and ("5090" in name or "SPIRE_PUBLIC_GPUS" in os.environ)
    }
    for uuid, pid in query("compute-apps", "gpu_uuid,pid"):
        if uuid in cards:
            cards[uuid]["pids"].add(int(pid))
    return cards


def choose(count, idle_only=False, exclude=(), fixed=(), window=None):
    if count < 1 or count > MAX_CARDS:
        raise ValueError("Project GPU limit exceeded")
    a = status()
    time.sleep(1.2)
    b = status()
    avoid = {int(k) for k in os.environ.get("SPIRE_AVOID", "").split(",") if k}
    if window is not None:
        avoid.update(window.avoid())
    order = sorted(
        (
            u
            for u, v in b.items()
            if v["index"] in ALLOWED
            and v["index"] not in avoid
            and u in a
            and min(v["free"], a[u]["free"]) >= 15000
            and u not in exclude
            and len(v["pids"]) <= int(not idle_only)
            and v["pids"] == a[u]["pids"]
            and (v["load"] + a[u]["load"] < 150)
        ),
        key=lambda u: (len(b[u]["pids"]), b[u]["load"] + a[u]["load"] - b[u]["free"] / 600),
    )
    if fixed:
        by_id = {b[u]["index"]: u for u in order}
        order = [by_id[idx] for idx in fixed if idx in by_id]
    if count == 2:
        ordered = [b[u] for u in order]
        pair = window.best(ordered) if window is not None else best_pair(ordered)
        if pair:
            order = [u for u in order if b[u] in pair]
            print("GPU pair:", (window.reason if window is not None else pair_reason)(*pair), flush=True)
        else:
            order = []
    if len(order) < count:
        print("Waiting for capacity", flush=True)
        raise SystemExit(75)
    return {u: b[u] for u in order[:count]}


def release_reasons(cards, now, pid):
    reasons = {}
    for u, old in cards.items():
        flags = []
        if now[u]["free"] < 10240:
            flags.append("low_memory")
        if now[u]["pids"] - old["pids"] - {pid}:
            flags.append("new_process")
        if flags:
            reasons[old["index"]] = "+".join(flags)
    return reasons


def main(window=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cards", type=int, choices=range(1, MAX_CARDS + 1), required=True)
    p.add_argument("--slot", type=int, choices=range(MAX_CARDS), default=0)
    p.add_argument("--fixed", default="", help="Physical GPU order for matched throughput trials")
    p.add_argument("--idle-only", action="store_true")
    p.add_argument("params", nargs=argparse.REMAINDER)
    args = p.parse_args()
    fixed = tuple(int(i) for i in args.fixed.split(",") if i)
    if fixed and (
        len(fixed) != args.cards or len(set(fixed)) != args.cards or not set(fixed) <= set(ALLOWED)
    ):
        p.error("Fixed order must contain the requested number of distinct allowed GPUs.")
    if args.slot + args.cards > MAX_CARDS:
        p.error("Too many slots")
    params = args.params
    if params and params[0] == "--":
        params = params[1:]
    if any(
        a.split("=")[0] in ("--gpu-mib", "--actor-gpu", "--device", "--yield-ratio", "--gradient-worker")
        for a in params
    ):
        p.error("The guard owns device and memory settings.")
    os.chdir(ROOT)
    (ROOT / "logs").mkdir(exist_ok=True)
    # Serialize assignment and retain one file lock for each occupied slot.
    # Separate invocations for two independent seeds cannot select the same card.
    lock = (ROOT / "logs/gpu-job.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX)
    slots = []
    exclude = []
    for i in range(MAX_CARDS):
        required = args.slot <= i < args.slot + args.cards
        f = (ROOT / f"logs/gpu-slot{i}.lock").open("a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if required:
                print("Training slot already occupied", flush=True)
                raise SystemExit(75)
            f.seek(0)
            exclude.append(f.read().strip())
            f.close()
        else:
            if required:
                slots.append(f)
            else:
                f.close()
    # A second independent invocation can only add an idle card.
    if window is not None:
        window.validate(args.cards, params)
    cards = choose(args.cards, args.idle_only or bool(exclude), exclude, fixed, window)
    if len(cards) != args.cards or any(v["index"] not in ALLOWED for v in cards.values()):
        raise RuntimeError("GPU allowlist mismatch")
    for f, u in zip(slots, cards):
        f.seek(0)
        f.truncate()
        f.write(u)
        f.flush()
    lock.close()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(cards),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    for i, c in enumerate(cards.values()):
        print(
            ("learner", "actor", "gradient_worker")[i],
            "physical",
            c["index"],
            "free_MiB",
            c["free"],
            "other_jobs",
            len(c["pids"]),
            "util",
            c["load"],
            flush=True,
        )
    share = any(c["pids"] for c in cards.values())
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "spire1.train",
        *params,
        "--device",
        "cuda",
        "--gpu-mib",
        "4096",
        "--yield-ratio",
        "0.35" if share else "0.05",
    ]
    if args.cards >= 2:
        cmd += ["--actor-gpu", "1"]
    if args.cards == 3:
        cmd += ["--gradient-worker"]
    child = subprocess.Popen(cmd, env=env, pass_fds=tuple(f.fileno() for f in slots))

    def stop(sig, frame):
        if child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while child.poll() is None:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            now = status()
            reasons = release_reasons(cards, now, child.pid)
            if not reasons and len(cards) == 2:
                peers = [dict(now[u], pids=now[u]["pids"] - {child.pid}) for u in cards]
                if not (window.reason if window is not None else pair_reason)(*peers):
                    reasons[peers[1]["index"]] = "pair_changed"
            if reasons:
                child.terminate()
                if window is not None:
                    window.release(reasons)
                else:
                    for idx, reason in reasons.items():
                        print("Yielding GPU", idx, reason, flush=True)
                child.wait(timeout=10)
                return 75
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    sys.exit(main())
