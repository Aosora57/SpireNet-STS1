"""GPU-only EMA comparisons on the development panel, independent of PPO."""
import os
import sys
import time
import json
import hashlib
from pathlib import Path
from calibrate import OUT, ROOT, TEACHER, SRC, SOURCE_SHA, POLICY_SHA, TEACHER_SHA
import torch
import numpy as np
from scripts.a10_curve import read, sha, atomic, records, SEEDS, panel, add_paired, store_csv
from spire1 import evaluate as ev
from spire1.model import policy_mask

STATE = "caddc86de5312a027d6cc30cc100ecbcb6df1a11700140bd5ed4e4739b873a14"
SOURCE = ROOT / "results/a10_combo_1h_656m/after"
DIAG = (1000, 1020, 1040, 1050)


def save(p, obj):
    atomic(p, json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False))


def prepare_panel():
    games = list(records(next(SOURCE.glob("*.jsonl"))))
    assert [g["seed"] for g in games] == SEEDS
    states, masks = [], []
    for g in games:
        env = ev.native.Env()
        env.reset(g["seed"], 10, False, "ironclad")
        indices = set(np.random.default_rng(g["seed"]).choice(len(g["actions"]), 24, replace=False))
        for i, action in enumerate(g["actions"]):
            if i in indices:
                states.append(env.observe().copy())
                masks.append(env.mask().copy())
            if not env.step(int(action)):
                raise ValueError("Invalid fixed-state replay")
        assert env.episode()["floor"] == g["floor"]
    x = torch.tensor(np.stack(states))
    m = policy_mask(x, torch.tensor(np.stack(masks)))
    assert hashlib.sha256(x.numpy().tobytes() + m.numpy().tobytes()).hexdigest() == STATE
    np.savez_compressed(OUT / "panel.npz", x=x.numpy(), m=m.numpy())


def predict(net, x, m):
    logits, values = [], []
    for i in range(0, len(x), 128):
        y = net(x[i:i+128].to("cuda"), m[i:i+128].to("cuda"))
        assert torch.equal(y["legal"].cpu(), m[i:i+128])
        logits.append(y["logits"].float().cpu())
        values.append(y["value"].float().cpu())
    a, v = torch.cat(logits), torch.cat(values)
    assert torch.isfinite(a[m]).all() and torch.isfinite(v).all()
    return a, v


def fixed(net, key, folder):
    with np.load(OUT / "panel.npz", allow_pickle=False) as f:
        x, m = torch.from_numpy(f["x"]), torch.from_numpy(f["m"])
    assert hashlib.sha256(x.numpy().tobytes() + m.numpy().tobytes()).hexdigest() == STATE
    a, v = predict(net, x, m)
    np.savez_compressed(folder / "fixed.npz", logits=a.numpy(), value=v.numpy())
    path = OUT / "teacher/fixed.npz"
    if key != "teacher":
        assert sha(path) == read(path.parent / "result.json")["fixed_sha"]
    with np.load(path, allow_pickle=False) as f:
        t, tv = torch.from_numpy(f["logits"]), torch.from_numpy(f["value"])
    q = t.softmax(1)
    first, second = q.topk(2, dim=1).values.unbind(1)
    gap = first - second
    choice = m.sum(1) > 1
    combat = x[:, 7].bool()
    eq = a.argmax(1) == t.argmax(1)
    lp = a.log_softmax(1).masked_fill(~m, 0)
    kl = (q * (q.clamp_min(1e-30).log() - lp)).sum(1)
    ent = -(a.softmax(1) * lp).sum(1)
    assert int(choice.sum()) == 11934 and len(m) == 12288
    res = dict(state_hash=STATE, states=len(x), fixed_sha=sha(folder / "fixed.npz"),
               value_mse=float((tv-v).square().mean()), entropy=float(ent[choice].mean()))
    for name, sub in [("all", choice), ("clear", choice & (gap > .2)),
                      ("close", choice & (gap <= .2)), ("battle", choice & combat),
                      ("other", choice & ~combat)]:
        res[name+"_n"] = int(sub.sum())
        res[name+"_agreement"] = 100 * int(eq[sub].sum()) / int(sub.sum())
        res[name+"_kl"] = float(kl[sub].mean())
    return res


@torch.inference_mode()
def measure(path, key, mark, steps):
    tic = time.monotonic()
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "result.json"
    digest = sha(path)
    if stamp.exists():
        cached = read(stamp)
        assert cached["sha256"] == digest and cached["steps"] == steps
        return cached
    print("Evaluating", key, steps, flush=True)
    save(OUT / "activity.json", dict(key=key, stage="eval", completed=0, time=time.time()))
    model, ck = ev.restore(path, "cuda")
    assert ck["samples"] == steps and ck["args"]["hero"] == "ironclad"
    assert next(model.parameters()).dtype == torch.float32
    episodes = []
    for i in range(0, 512, 128):
        eps = ev.play(model, SEEDS[i:i+128], "ironclad", 10, "cuda", 4096, True, False, False)
        episodes.extend(eps)
        save(OUT / "activity.json", dict(key=key, stage="eval", completed=len(episodes), time=time.time()))
    name = "ema_" + key
    for e in episodes:
        e["policy"] = name
    atomic(folder / (name + ".jsonl"), "".join(json.dumps(e) + "\n" for e in episodes))
    score = ev.report(episodes)
    score.update(sha256=digest, samples=steps, step=ck["step"])
    save(folder / "summary.json", dict(engine=ev.ENGINE, mode="greedy", panel="course", start=SEEDS[0],
         cap=4096, asc=10, hero="ironclad", final_act=False, device="cuda:0", models={name:score}))
    row, wins, bosses = panel(folder, digest, steps, ev.ENGINE)
    store_csv(folder / "boss.csv", bosses)
    row.update(key=key, mark=mark, wins_by_seed=wins)
    if key != "teacher":
        teacher = read(OUT / "teacher/result.json")["wins_by_seed"]
        row["teacher_misses"] = 512 - sum(teacher)
        row["won_teacher_misses"] = sum(w and not t for w,t in zip(wins, teacher))
        row["miss_win_pct"] = 100 * row["won_teacher_misses"] / row["teacher_misses"]
        if key != "start":
            add_paired(row, wins, read(OUT / "start/result.json")["wins_by_seed"])
    if mark in DIAG:
        save(OUT / "activity.json", dict(key=key, stage="fixed", completed=512, time=time.time()))
        row.update(fixed(model, key, folder))
    row["seconds"] = round(time.monotonic() - tic, 2)
    save(stamp, row)
    print("Verified", key, row["wins"], row["seconds"], flush=True)
    save(OUT / "activity.json", dict(key=key, stage="done", completed=512, time=time.time()))
    return row


def reference():
    from spire1.amd_windows import verify
    verify(1)
    assert sha(SRC / "latest.pt") == SOURCE_SHA and sha(SRC / "policy.pt") == POLICY_SHA
    assert sha(TEACHER) == TEACHER_SHA
    prepare_panel()
    measure(TEACHER, "teacher", 1000, 3800085888)
    measure(SRC / "policy.pt", "start", 1000, 1000038400)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    reference()
