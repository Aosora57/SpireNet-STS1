"""Fixed-seed paired evaluation. Every policy receives the same per-seed uniform stream."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .env import native, ENGINE, ROOT
from .train import restore
from .stalls import CombatProgress

PANELS = {"dev": 33_000_000, "course": 62_000_000, "test": 73_000_000}


def report(episodes):
    n = len(episodes)
    return dict(
        n=n,
        mean_floor=sum(r["floor"] for r in episodes) / n,
        wins=sum(r["won"] for r in episodes),
        win_rate=sum(r["won"] for r in episodes) / n,
        cuts=sum(r["truncated"] for r in episodes),
        avg_decisions=sum(len(r["actions"]) for r in episodes) / n,
    )


def paired(left, right):
    if not left or [x["seed"] for x in left] != [x["seed"] for x in right]:
        raise ValueError("mismatched seeds")
    n = len(left)
    d = np.array(
        [[b["floor"] - a["floor"], 100 * (int(b["won"]) - int(a["won"]))] for a, b in zip(left, right)],
        dtype=float,
    )
    rng = np.random.default_rng(1587)
    stats = []
    for _ in range(100):
        stats.append(d[rng.integers(n, size=(100, n))].mean(axis=1))
    ci = np.quantile(np.vstack(stats), [0.025, 0.975], axis=0)
    return dict(
        mean_floor=float(d[:, 0].mean()),
        win_pp=float(d[:, 1].mean()),
        win_pp_bootstrap95=ci[:, 1].tolist(),
        floor_bootstrap95=ci[:, 0].tolist(),
        higher=int((d[:, 0] > 0).sum()),
        equal=int((d[:, 0] == 0).sum()),
        lower=int((d[:, 0] < 0).sum()),
        discordant_wins=int(np.count_nonzero(d[:, 1])),
    )


@torch.inference_mode()
def play(net, seeds, hero, asc, device="cpu", cap=4096, greedy=False, final_act=False, guard=False):
    envs = [native.Env() for _ in seeds]
    rngs = [np.random.default_rng(int(seed)) for seed in seeds]
    for e, seed in zip(envs, seeds):
        e.reset(int(seed), asc, final_act, hero)
    active = list(range(len(envs)))
    cache = [{} for _ in seeds]
    progress = [CombatProgress() for _ in seeds] if guard else None
    for t in range(cap):
        if not active:
            break
        if greedy:
            # A greedy feed-forward policy may keep selecting/deselecting the
            # same cards. Reuse only bit-identical public inputs. The engine
            # still executes and records every action up to the original cap.
            keys = {i: (envs[i].observe().tobytes(), envs[i].mask().tobytes()) for i in active}
            stalled = {i for i in active if guard and progress[i].stalled(envs[i].observe())}
            pending = [i for i in active if i in stalled or keys[i] not in cache[i]]
        else:
            pending = active
        if pending:
            obs = torch.tensor(np.stack([envs[i].observe() for i in pending]), device=device)
            mask = torch.tensor(np.stack([envs[i].mask() for i in pending]), device=device)
            logits = net(obs, mask)["logits"]
        if greedy:
            overrides = {}
            if pending:
                for j,(i, a) in enumerate(zip(pending, logits.argmax(1).cpu().tolist())):
                    if i in stalled:
                        overrides[i]=progress[i].sample(logits[j].cpu().numpy(),rngs[i])
                        continue
                    if len(cache[i]) >= 12:
                        cache[i].pop(next(iter(cache[i])))
                    cache[i][keys[i]] = a
            acts = [overrides[i] if i in overrides else cache[i][keys[i]] for i in active]
        else:
            cdf = logits.double().softmax(-1).cumsum(-1).cpu().numpy()
            acts = [
                np.searchsorted(row, row[-1] * rngs[i].random(), side="right")
                for i, row in zip(active, cdf)
            ]
        for i, a in zip(active, acts):
            if not envs[i].step(int(a)):
                raise RuntimeError(f"illegal step {t} in {seeds[i]}")
        active = [i for i in active if not envs[i].done]
    episodes = []
    for i,e in enumerate(envs):
        ep = e.episode()
        if guard:ep['stall_interventions']=progress[i].triggers
        ep["truncated"] = not e.done
        if len(ep["actions"]) != ep["steps"]:
            raise RuntimeError("recording incomplete")
        episodes.append(ep)
    return episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--panel", choices=PANELS, default="dev")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--guard", action="store_true",help="Separate greedy-with-fallback diagnostic")
    p.add_argument("--asc",type=int,choices=range(21),help="Fixed evaluation difficulty across curriculum stages")
    p.add_argument("--final-act", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "results/dev")
    a = p.parse_args()
    if a.guard and not a.greedy:p.error("--guard requires --greedy")
    if min(a.n, a.batch, a.cap, a.threads) < 1 or a.offset < 0 or a.offset + a.n > 10_000_000:
        raise ValueError("bad size or panel offset")
    torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True, parents=True)
    start = PANELS[a.panel] + a.offset
    seeds = list(range(start, start + a.n))
    res = dict(
        engine=ENGINE,
        mode="guarded" if a.guard else ("greedy" if a.greedy else "sample"),
        commit_select=True,
        panel=a.panel,
        start=start,
        cap=a.cap,
        final_act=a.final_act,
        models={},
        deltas={},
    )
    first = None
    for path in a.weights:
        model, ck = restore(path, a.device)
        cfg = ck["args"]
        asc = cfg["asc"] if a.asc is None else a.asc
        key = cfg["run"] + "_" + path.stem
        if key in res["models"]:
            raise ValueError("duplicate model name")
        if first is not None and (cfg["hero"], asc) != (res["hero"], res["asc"]):
            raise ValueError("mixed heroes or ascensions")
        res.update(hero=cfg["hero"], asc=asc)
        eps = []
        for i in range(0, a.n, a.batch):
            eps.extend(
                play(
                    model,
                    seeds[i : i + a.batch],
                    cfg["hero"],
                    asc,
                    a.device,
                    a.cap,
                    a.greedy,
                    a.final_act,
                    a.guard,
                )
            )
        for ep in eps:
            ep["policy"] = key
        metrics = report(eps)
        metrics.update(act2=sum(x['act']>=2 for x in eps),act3=sum(x['act']>=3 for x in eps),
                       best=max(x['floor'] for x in eps),median=float(np.median([x['floor'] for x in eps])),
                       guarded_games=sum(x.get('stall_interventions',0)>0 for x in eps))
        res["models"][key] = dict(
            **metrics,
            step=ck["step"],
            samples=ck["samples"],
            text=cfg["text"],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        with (a.out / (key + ".jsonl")).open("w", encoding="utf8") as w:
            for ep in eps:
                w.write(json.dumps(ep) + "\n")
        print(key, metrics, flush=True)
        if first is None:
            first = eps
        else:
            res["deltas"][key] = paired(first, eps)
            print(key, "minus first", res["deltas"][key], flush=True)
        del model, ck
        (a.out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
