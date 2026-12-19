"""CPU demo for a published Ironclad policy. No UI or network unless requested."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time

if __package__:
    from .download import ROOT, fetch, manifest, select
else:
    from download import ROOT, fetch, manifest, select

sys.path.insert(0, str(ROOT))
DEFAULT_SEED = 62_000_000


def seed_value(text):
    if text == "random":
        return secrets.randbelow((1 << 48) - 1) + 1
    if text.isdecimal() and 0 < int(text) < (1 << 48):
        return int(text)
    raise argparse.ArgumentTypeError("Expected random or a positive decimal seed below 2^48")


def verified_policy(steps, release, download=False):
    asset = release["assets"]["policy"]
    path = ROOT / "downloads" / asset["file"]
    if not path.is_file():
        if download:
            return fetch(asset, release["tag"], path.parent)
        raise FileNotFoundError(f"Run python scripts/download.py --kind policy --steps {steps}")
    if (
        path.stat().st_size != asset["size"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != asset["sha256"]
    ):
        raise ValueError(f"Incorrect policy size or SHA-256. Inspect {path} before downloading again.")
    return path


def ask(label, choices, default, en=False):
    while True:
        value = input(f"{label} [{default}] > ").strip().upper()
        if not value:
            return default
        if value.startswith("A") and len(choices) == 21:
            value = value[1:]
        if value.isdecimal() and len(value) < 3 and int(value) in choices:
            return int(value)
        print("Please enter a valid number." if en else "输入超出范围，请重试。")


def menu():
    en = False
    while True:
        if en:
            print("\n  SpireNet  /  Slay the Spire  /  Ironclad\n")
            print("  1   Simulate a run on CPU. No Steam required.")
            print("  2   Audit published results without running a model.")
            print("  3   Set up a separate copy for Steam playback.")
            print("  4   Watch in Steam. Finish 3, keep Steam open and close the regular game.")
        else:
            print("\n  SpireNet  /  杀戮尖塔一代  /  铁甲战士\n")
            print("  1   在 CPU 上模拟一局 · 无需 Steam")
            print("  2   核对公开评测数据 · 不运行模型")
            print("  3   配置 Steam 实战 · 创建独立游戏副本")
            print("  4   运行 Steam 实战 · 请先完成 3，保持 Steam 运行并关闭普通游戏")
        print("  5   中文 / English")
        print("  0   Exit\n" if en else "  0   退出\n")
        mode = ask("Choose an option" if en else "选择功能", range(6), 1, en)
        if mode != 5:
            break
        en = not en
    if mode == 0:
        return 0
    if mode == 2:
        return subprocess.call([sys.executable, "scripts/verify_results.py"], cwd=ROOT)
    if mode == 3:
        label = "Full path to steamapps, Enter for default" if en else "Steam 库中的 steamapps 完整路径，回车使用默认库"
        folder = input(label + " > ").strip().strip('"')
        cmd = [sys.executable, "scripts/bootstrap.py", "--bridge", "--game"]
        return subprocess.call(cmd + (["--steamapps", folder] if folder else []), cwd=ROOT)
    models = [s for s, item in manifest().items() if "resume" not in item["assets"]]
    for i, steps in enumerate(models, 1):
        score = json.loads((ROOT / f"benchmarks/ironclad/{steps}.json").read_bytes())["dev"]["10"]
        version = int(steps) // 100_000_000
        if en:
            print(f"  {i}   {version / 10:.1f}B steps · A10 simulation {score['wins']}/512")
        else:
            print(f"  {i}   {version} 亿步 · A10 模拟 {score['wins']}/512")
    label = "Select a policy. Missing weights download from GitHub" if en else "选择模型，缺少的权重将从 GitHub 下载"
    index = ask(label, range(1, len(models) + 1), 1, en)
    asc = ask("Ascension 0–20" if en else "进阶 0–20", range(21), 10, en)
    args = ["--steps", models[index - 1], "--asc", str(asc), "--seed", "random", "--download"]
    if en:
        args.extend(["--lang", "en"])
    if mode == 4:
        if en:
            print("Chinese overlay. F1–F4 speed, F5 pause or resume, F6 step, F7 pause on card rewards.")
        else:
            print("F1–F4 调速，F5 暂停或继续，F6 单步，F7 切换奖励选牌暂停。")
        speed = ask("Initial speed 1–4" if en else "初始实战速度 1–4", range(1, 5), 3, en)
        args.extend(["--watch", "--speed", str(speed)])
    return main(args)


def simulate(path, steps, release, args):
    import torch

    from spire1.evaluate import play
    from spire1.train import restore

    torch.set_num_threads(2)
    net, ck = restore(path, "cpu")
    cfg = ck["args"]
    if (cfg["hero"], cfg["size"], ck["samples"], ck["step"]) != (
        "ironclad",
        "4m-ref",
        int(steps),
        release["step"],
    ):
        raise ValueError("Unexpected policy metadata")
    if not args.json:
        print(f"\nIronclad · {int(steps):,} steps · A{args.asc} · seed {args.seed} · CPU", flush=True)
    (ep,) = play(net, [args.seed], "ironclad", args.asc, greedy=True)
    status = "truncated" if ep["truncated"] else "won" if ep["won"] else "lost"
    folder = ROOT / "results" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{steps}-a{args.asc}-{args.seed}-{time.time_ns()}.json"
    ep.update(policy=path.name, sha256=release["assets"]["policy"]["sha256"])
    dest.write_text(json.dumps(ep, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    result = {
        "status": status,
        "samples": int(steps),
        "asc": args.asc,
        "seed": args.seed,
        "floor": ep["floor"],
        "decisions": ep["steps"],
        "hp": ep["hp"],
        "episode": dest.relative_to(ROOT).as_posix(),
    }
    if args.json:
        print(json.dumps(result))
    else:
        picks = {c["floor"]: c["picked"] or "skip" for c in ep["card_offers"]}
        for node in ep["path"]:
            floor = node["floor"]
            if not node["fought"] and not node["event"] and floor not in picks:
                continue
            name = node.get("encounter") or node["event"] or node["room"]
            hp = f"HP {node['hp_before']} -> {node['hp_after']}" if node["fought"] else ""
            choice = "  + " + picks[floor] if floor in picks else ""
            print(f"  F{floor:02}  {name:<26} {hp:<14}{choice}")
        if args.lang == "en":
            print(f"\n{status} · floor {ep['floor']} · {ep['steps']} decisions · {ep['hp']} HP")
            print("Full record", result["episode"])
        else:
            label = {"won": "通关", "lost": "未通关", "truncated": "达到决策上限"}[status]
            print(f"\n{label} · 第 {ep['floor']} 层 · {ep['steps']} 次决策 · 剩余 {ep['hp']} HP")
            print("完整记录", result["episode"])
    return 0


def bridge(path, args):
    if os.name != "nt":
        raise RuntimeError("The CommunicationMod bridge requires Windows.")
    if (
        not (ROOT / "vendor/toolkit/verify/env_replay.py").is_file()
        or not (ROOT / "build/sts_replay.exe").is_file()
    ):
        raise RuntimeError("Run setup-windows.cmd and python scripts/bootstrap.py --bridge first.")
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        "scripts/live.py",
        "--policy",
        str(path),
        "--greedy",
        "--asc",
        str(args.asc),
        "--seed",
        str(args.seed),
    ]
    if args.watch:
        if not (ROOT / "vendor/toolkit/sts.config.json").is_file():
            raise RuntimeError("Run python scripts/bootstrap.py --bridge --game first. See docs/windows.md.")
        cmd.extend(["--watch", "--speed", str(args.speed or 3)])
    import msvcrt

    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    with (folder / "demo.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another demo is running in this directory.") from exc
        return subprocess.call(cmd, cwd=ROOT)


def main(argv=None):
    os.environ.update(PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
    if argv == ["menu"] or (argv is None and sys.argv[1:] == ["menu"]):
        return menu()
    releases = manifest()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language of the simulation summary")
    p.add_argument("--steps", choices=sorted(releases, key=int), help="Default: featured policy")
    p.add_argument("--asc", type=int, choices=range(21), default=10)
    p.add_argument("--seed", type=seed_value, default=DEFAULT_SEED, help="Positive integer or random")
    p.add_argument("--download", action="store_true", help="Fetch the policy if missing")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="One JSON object on stdout")
    mode.add_argument("--protocol", action="store_true", help="Windows offline command bridge check")
    mode.add_argument("--watch", action="store_true", help="Launch the configured private Steam copy")
    p.add_argument("--speed", type=int, choices=range(1, 5), help="Only with --watch (default 3)")
    args = p.parse_args(argv)
    if args.speed and not args.watch:
        p.error("--speed requires --watch")
    steps, release = select(releases, "policy", args.steps)
    path = verified_policy(steps, release, args.download)
    if args.watch or args.protocol:
        return bridge(path, args)
    return simulate(path, steps, release, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EOFError, KeyboardInterrupt):
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"SpireNet: {exc}", file=sys.stderr)
        sys.exit(1)
