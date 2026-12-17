"""Read-only SSH status. Uses no torch and opens no CUDA context."""

from pathlib import Path
from datetime import datetime, timezone, timedelta
import os, sys, json, fcntl, time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spire1.devices import ALLOWED, MAX_CARDS, query


def locked(path):
    if not path.is_file():
        return False
    with path.open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            return False


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def trainer_pids():
    pids = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if b"spire1.train" in argv and b"--run" in argv and (proc / "cwd").resolve() == ROOT:
                pids.append(int(proc.name))
        except (OSError, ValueError):
            continue
    return sorted(pids)


def release_status(run100):
    causes = {
        "low_memory": "剩余显存低于 10 GiB",
        "new_process": "新增计算进程",
        "pair_changed": "双卡共享条件变化",
        "old_guard": "新增进程或显存紧张，旧日志未细分",
    }
    if not (run100 / "cooldown.json").is_file():
        return
    for record in sorted(
        read(run100 / "cooldown.json").values(), key=lambda r: r["released"], reverse=True
    ):
        end = record["until"]
        index = record["index"]
        detail = "、".join(causes.get(k, k) for k in record["reason"].split("+"))
        zone = timezone(timedelta(hours=9))
        start = datetime.fromtimestamp(record["released"], zone).strftime("%H:%M:%S")
        resume = datetime.fromtimestamp(end, zone).strftime("%H:%M:%S")
        print(
            f"{start} 让出 {index} 号卡，{detail}。",
            f"避让至 {resume}" if end > time.time() else "避让已结束",
        )


def remaining(samples, speed, target):
    if samples >= target:
        return "已达到"
    seconds = (target - samples) / max(1, speed)
    if seconds < 60:
        return "不足 1 分钟"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"还需约 {minutes} 分钟"
    return f"还需约 {minutes // 60} 小时 {minutes % 60} 分钟"


def main():
    base = ROOT / "longrun"
    now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S")
    print(f"塔一铁甲战士    {now} 东京时间")
    for label, name in [("训练调度", "train"), ("自动评测", "watch")]:
        print(label, "运行中" if locked(base / (name + ".lock")) else "已停止")
    if (base / "failed.txt").exists():
        print("有训练异常记录，请检查 longrun/failed.txt")
    marker = (base / "PAUSE").read_text().strip() if (base / "PAUSE").is_file() else ""
    second = marker == "dual100b" or (base / "dual100b" / "start.json").is_file()
    run100 = base / ("dual100b" if second else "dual100")
    if marker == "dual100c" or (base / "dual100c" / "start.json").is_file():
        run100 = base / "dual100c"
    window = marker == run100.name
    if window:
        if not locked(run100 / "controller.lock"):
            print("本次双卡任务正在等待调度，常规训练在已保存断点处等待。")
        elif (run100 / "start.json").is_file():
            print("双卡专项调度运行中，本次可共享同一调度器的两张卡。")
        else:
            print("双卡独立测速中，测速步数不计入主线。")
    elif (base / "PAUSE").exists():
        print("已设置暂停")
    if (base / "complete.json").exists():
        print("蒸馏已结束")
    mapping = {uuid: i for i, uuid in query("gpu", "index,uuid") if int(i) in ALLOWED}
    cards = []
    for i in range(MAX_CARDS):
        lock = ROOT / "logs" / f"gpu-slot{i}.lock"
        if locked(lock):
            cards.append(mapping.get(lock.read_text().strip(), "分配中"))
    print(
        "本项目持有的训练槽",
        "、".join(cards) if cards else "暂无",
        "   允许物理卡",
        " / ".join(map(str, ALLOWED)),
        f"最多 {MAX_CARDS} 张",
    )
    pids = trainer_pids()
    if pids:
        print("训练进程 PID", "、".join(map(str, pids)), "   python -m spire1.train")
    elif window and locked(run100 / "controller.lock"):
        print("当前没有训练进程，正在换卡或等待符合条件的双卡。")
    if window:
        release_status(run100)
    if (base / "PAUSE").is_file() and (base / "PAUSE").read_text().strip() == "async2-test":
        print("当前为独立双卡测速。主线在断点等待，下方只统计主线进度。")
    elif len(cards) == 1 and not window and not (base / "ONE_GPU").exists():
        print("暂用单卡。下一段训练前会重新检查空卡和共享作业，优先使用符合条件的双卡。")
    elif len(cards) == 2:
        print("双卡运行中。两卡均共享时持续核对作业归属。")
    stage = "course19" if (base / "transition.json").is_file() else "course4"
    for name in ["course4", "course19"]:
        f = ROOT / "checkpoints" / name / "train.jsonl"
        if not f.is_file():
            continue
        with f.open("rb") as log:
            log.seek(max(0, f.stat().st_size - 512 * 1024))
            lines = log.read().splitlines()[-201:]
        rows = [json.loads(r) for r in lines if r.startswith(b"{") and r.endswith(b"}")]
        if not rows:
            continue
        r = rows[-1]
        ago = round(time.time() - f.stat().st_mtime)
        print()
        print(
            "4M 教师" if name == "course4" else "19M 学生",
            f"更新 {r['update']:,}    采集 {r['steps']:,} 步    完成 {r['finished']:,} 局    累计训练 {r['active_s'] / 3600:.2f} 小时",
        )
        if stage == name:
            print("最近写入", ago, "秒前", "   当前采样难度", r["mix"])
            if ago > 600 and not window:
                print("已有超过 10 分钟没有新数据，请结合上方的槽位和调度状态判断是否在排队。")
        # Do not dilute a new GPU assignment with the previous single-card run.
        prev = rows[-1]
        for older in reversed(rows[:-1]):
            if any(
                older.get(k, False) != r.get(k, False)
                for k in (
                    "gpu_count",
                    "graph_step",
                    "async_pair",
                    "compact_step",
                    "bf16_residual",
                    "fp8",
                    "fast_rollout",
                    "tight_step",
                    "packed_save",
                    "assist_actor",
                )
            ):
                break
            prev = older
        if r.get("gpu_count"):
            print(
                "最近训练配置",
                r["gpu_count"],
                "张卡，最近一轮峰值 MiB（学习 / 采样 / 辅助学习）",
                r["gpu_peak_mib"],
                r["actor_gpu_mib"],
                r.get("worker_gpu_mib", 0),
            )
        if r.get("compact_step"):
            mode = "FP8 投影" if r.get("fp8") else ("BF16 残差" if r.get("bf16_residual") else "BF16")
            print("单卡按长度分批", mode, "   最近一次更新", f"学习 {r['learn_s']:.2f} 秒")
        if r.get("async_pair"):
            print(
                "双卡异步预取   最近一次更新",
                f"采样与准备 {r['collect_s']:.2f} 秒",
                f"学习 {r['learn_s']:.2f} 秒",
                f"等待 {r['wait_s']:.2f} 秒",
            )
            opts = {
                "bf16_residual": "BF16 残差",
                "fast_rollout": "合并采样",
                "tight_step": "短序列 56",
                "packed_save": "后台保存",
                "assist_actor": "采样卡分担梯度",
            }
            if any(r.get(k) for k in opts):
                print("本轮启用", "、".join(v for k, v in opts.items() if r.get(k)))
        speed = (
            (r["steps"] - prev["steps"]) / max(1, r["active_s"] - prev["active_s"])
            if r["steps"] > prev["steps"]
            else r["sps"]
        )
        print(
            f"最近有效速度 {speed:,.0f} 步/秒    新增一亿步约 {1e8 / max(1, speed) / 3600:.2f} 小时"
            f"    新增两亿步约 {2e8 / max(1, speed) / 3600:.2f} 小时"
        )
        if name == "course4" and (run100 / "start.json").exists():
            plan = read(run100 / "start.json")
            target = plan["samples"] + 100_000_000
            if (run100 / "complete.json").exists():
                print(f"异步双卡新增 1 亿步已完成，单独保存于 {target:,} 步。")
            else:
                done = max(0, r["steps"] - plan["samples"])
                elapsed = max(1, time.time() - plan["time"])
                print(f"异步双卡新增 {done:,} / 100,000,000 步    目标累计 {target:,} 步")
                if done:
                    print(
                        f"本次含调度速度 {done / elapsed:,.0f} 步/秒",
                        remaining(r["steps"], done / elapsed, target),
                    )
        if name == stage and name == "course4" and r["steps"] < 200_000_000:
            print(
                "累计一亿步",
                remaining(r["steps"], speed, 100_000_000),
                "   累计两亿步",
                remaining(r["steps"], speed, 200_000_000),
                "   按有效速度估算，不含排队和重启",
            )
        print("训练首次通关更新", r["first_win"] or "尚未出现")
        if name == "course19":
            print("教师指导系数", r.get("kick_factor"))
        hist = base / name / "history.json"
        if hist.is_file():
            last = read(hist)[-1]
            print(f"最新独立评测    第 {last['panel']} 轮    {last['samples']:,} 步时的权重")
            for k, m in last["dev"].items():
                print(
                    f"A{k:2}    平均 {m['floor']:.2f} 层   进第二幕 {m['act2']} 局   进第三幕 {m['act3']} 局   通关 {m['wins']}/{last['n']}  ({m['rate']:.2%})"
                )
        else:
            print("首轮独立评测尚未完成")
        extra = base / "progress" / "panel-000000.json"
        if name == "course4" and extra.is_file():
            interim = read(extra)
            if not hist.is_file() or interim["samples"] > last["samples"]:
                print(f"额外进度测试    {interim['samples']:,} 步，不参与阶段切换")
                for k, m in interim["dev"].items():
                    print(
                        f"A{k:2}    平均 {m['floor']:.2f} 层   进第二幕 {m['act2']} 局   进第三幕 {m['act3']} 局   通关 {m['wins']}/{interim['n']}  ({m['rate']:.2%})"
                    )
    print()
    if (base / "last_eval.json").exists():
        item = read(base / "last_eval.json")
        if "gate" in item:
            result = item["gate"]
            print(
                "阶段进度",
                {
                    "curriculum": "混合进阶训练，继续培养教师",
                    "collecting": "A10 专项训练，积累九小时观察窗口",
                    "timing": "观察窗口时间不完整",
                    "truncations": "评测截断过多，暂不切换",
                    "slow": "增幅放缓，检查连续两次确认",
                    "improving_or_unstable": "胜率仍在变化或未达到稳定水平",
                    "nonconsecutive": "等待连续评测",
                }.get(result["reason"], result["reason"]),
            )
            if "gain_pp" in result:
                print("九小时平滑变化 %+.2f 个百分点" % result["gain_pp"])
        else:
            print(
                "学生三次评测均值 %.2f%%    参考教师 %.2f%%"
                % (item["student_rate"] * 100, item["target"] * 100)
            )
    print("独立评测每 30 分钟有效训练时间运行一次，排队和评测耗时另计。")


if __name__ == "__main__":
    main()
