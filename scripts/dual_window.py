"""Short-lived two-card exception restricted to the requested benchmarks and 100M steps."""

from pathlib import Path
import os, sys, json, itertools, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gpu_job
from scripts.gpu_pair import pair_reason, _identity

MARK = os.environ.get("SPIRE_DUAL_RUN", "dual100")
if MARK not in ("dual100", "dual100b", "dual100c"):
    raise ValueError("Unknown dual run")
D = ROOT / "longrun" / MARK
PAUSE = D.parent / "PAUSE"
BUDGET = 100_000_000
ORDER = ("a1", "b1", "c1", "d1", "d2", "c2", "b2", "a2", "e1", "f1", "g1", "g2", "f2", "e2")
FLAGS = {
    "a": (),
    "b": ("--bf16-residual",),
    "c": ("--bf16-residual", "--fast-rollout"),
    "d": ("--bf16-residual", "--fast-rollout", "--tight-step"),
    "e": ("--bf16-residual", "--fast-rollout", "--packed-save"),
    "f": ("--bf16-residual", "--fast-rollout", "--tight-step", "--packed-save"),
    "g": ("--bf16-residual", "--fast-rollout", "--packed-save", "--assist-actor"),
}
N = 10
WARM = 2
if MARK == "dual100c":
    N = 12
    ORDER = tuple(k + "1" for k in "ehijkl") + tuple(k + "2" for k in "lkjihe")
    ORDER += ("m1", "n1", "n2", "m2")
    FLAGS = {k: FLAGS["e"] + (() if k == "e" else ("--bucket-step",)) for k in "ehijklmn"}
    for variant, percentage in (("j", "25"), ("k", "40"), ("l", "35"), ("n", "25")):
        FLAGS[variant] += ("--assist-actor", "--shard-percent", percentage)


def micro_size(variant):
    if MARK == "dual100c" and variant in ("m", "n"):
        return 512
    return 384 if MARK == "dual100c" and variant in ("i", "l") else 256


def active():
    return PAUSE.exists() and PAUSE.read_text().strip() == MARK and not (D / "complete.json").exists()


def cooldowns():
    path = D / "cooldown.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def mark_yield(reasons):
    """Retire the affected cards across subprocesses, without blocking other eligible pairs."""
    entries = cooldowns()
    now = time.time()
    for idx, reason in reasons.items():
        entry = dict(index=idx, reason=reason, released=now, until=now + 600)
        entries[str(idx)] = entry
        with (D / "releases.jsonl").open("a") as f:
            print(json.dumps(entry), file=f)
        print("Released GPU", idx, reason, "600s per-device cooldown", flush=True)
    tmp = D / "cooldown.tmp"
    tmp.write_text(json.dumps(entries))
    tmp.replace(D / "cooldown.json")


def next_slice(done):
    # Exact budget. The last 15 updates use 303 environments, not a 256-row optimizer tail.
    if not 0 <= done < BUDGET:
        raise ValueError("outside training window")
    full = 1270 * 304 * 256
    if done < full:
        n, remain = 304, full - done
    else:
        n, remain = 303, BUDGET - done
    if remain % (n * 256):
        raise ValueError("inconsistent sample count")
    return n, min(96, remain // (n * 256))


class Window:
    def __init__(self):
        self.job = json.loads((D / "job.json").read_text())

    def avoid(self):
        return {int(k) for k, v in cooldowns().items() if time.time() < v["until"]}

    def release(self, reasons):
        mark_yield(reasons)

    def live(self):
        j = self.job
        return (
            active()
            and os.getppid() == j["leader"]
            and time.monotonic() < j["until"]
            and (D / "job.json").is_file()
            and json.loads((D / "job.json").read_text()) == j
        )

    def validate(self, count, params):
        j = self.job
        if not self.live() or count != 2 or j["params"] != params:
            raise ValueError("inactive or mismatched training request")

        def arg(key):
            return params[params.index("--" + key) + 1]

        if "--async-pair" not in params or arg("size") != "4m-ref" or arg("horizon") != "256":
            raise ValueError("only 4M async training is authorized")
        n, steps = int(arg("envs")), int(arg("updates"))
        if MARK == "dual100c":
            variant = j["variant"]
            if (
                params[params.index("--resume") + 2 :] != list(FLAGS[variant])
                or int(arg("micro")) != micro_size(variant)
                or arg("batch") != "8192"
                or not {"--async", "--graphs", "--graph-step", "--bf16", "--s36", "--campaign"}.issubset(
                    params
                )
            ):
                raise ValueError("Unexpected learner settings")
            if arg("run") != "course4":
                if (
                    j["phase"] != "bench"
                    or n != 304
                    or steps != N
                    or arg("resume") != "longrun/dual100c/start.pt"
                    or arg("run") not in {"dual100c_" + tag for tag in ORDER if tag[0] == variant}
                    or (D / "start.json").exists()
                    or (D / (arg("run").split("_")[-1] + ".done")).exists()
                ):
                    raise ValueError("Outside learner benchmark")
                return
            if variant not in json.loads((D / "start.json").read_text())["ranking"]:
                raise ValueError("Requires a verified winner")
        if arg("run") == "course4":
            if MARK == "dual100b" and (
                not set(FLAGS["e"]).issubset(params)
                or not {"--graphs", "--graph-step", "--bf16", "--campaign", "--async"}.issubset(params)
                or {"--assist-actor", "--tight-step"}.intersection(params)
            ):
                raise ValueError("Continuation requires the optimized async E configuration")
            cfg = json.loads((D / "start.json").read_text())
            if arg("resume") != "checkpoints/course4/latest.pt" or j["phase"] != "train":
                raise ValueError("wrong source")
            done = j["samples"] - cfg["samples"]
            if next_slice(done) != (n, steps) or done + n * steps * 256 > BUDGET:
                raise ValueError("outside 100M scope")
        elif (
            MARK != "dual100"
            or arg("run") not in {"dual100_" + tag for tag in ORDER}
            or j["phase"] != "bench"
            or n != 304
            or steps != N
            or arg("resume") != "longrun/dual100/source.pt"
            or (D / "start.json").exists()
        ):
            raise ValueError("outside short test scope")

    def reason(self, a, b):
        try:
            if not self.live():
                return None
            strict = pair_reason(a, b)
            if strict:
                return strict
            if any(len(v["pids"]) != 1 for v in (a, b)):
                return None
            left, right = (_identity(next(iter(v["pids"]))) for v in (a, b))
            uid, ppid, left_born = left
            if ppid <= 1 or (uid, ppid) != right[:2]:
                return None
            if _identity(ppid)[0] != uid:
                return None
            if [ppid, *_identity(ppid)] != self.job["scheduler"]:
                return None
            return "authorized-shared-scheduler"
        except (OSError, IndexError, ValueError):
            return None

    def best(self, cards):
        pairs = list(itertools.combinations(cards, 2))
        for pair in pairs:
            if pair_reason(*pair) and self.reason(*pair):
                return pair
        return next((p for p in pairs if self.reason(*p)), None)


if __name__ == "__main__":
    sys.exit(gpu_job.main(Window()))
