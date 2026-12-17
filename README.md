# SpireNet-STS1

用强化学习训练《杀戮尖塔》一代铁甲战士。包含 PyTorch 策略网络、开源模拟环境的构建脚本、分阶段课程、异步双卡训练、固定种子评测和可直接恢复的训练断点。

[下载发布权重](https://github.com/ahzyang/SpireNet-STS1/releases) · [续训与协作指南](TEAM_GUIDE.md) · [评测记录](benchmarks/) · [第三方来源](NOTICE.md)

## 当前结果

**最新 4M 断点位于 452,535,040 步**。本轮新增 1 亿步用时 1 小时 8 分 32 秒，含调度 24,320 步/秒。A0 通关率提高 6.84 个百分点。A10 和平均楼层的增幅仍有不确定性。详见[八组测速、加长复测与评测区间](docs/async-452m.md)和[本轮 Release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s36-452535040)。

主线 4M 模型有 4,262,070 个参数。以下是同一条训练轨迹的固定断点，A0 和 A10 各 512 局。评测在开源模拟环境中运行，使用贪心策略，不进入第四幕。发布包不含游戏文件。

| 环境步数 | A0 通关率 | A0 平均楼层 | A10 通关率 | A10 平均楼层 |
|---:|---:|---:|---:|---:|
| 231,678,208 | 19.14% | 41.15 | 2.73% | 29.29 |
| [331,678,208](benchmarks/dual100b/evaluation.json) | 31.84% | 43.66 | 6.05% | 31.93 |
| 352,535,040 | 33.20% | 43.75 | 6.84% | 31.97 |
| [452,535,040](benchmarks/dual100c/evaluation.json) | 40.04% | 44.37 | 8.98% | 32.19 |

每档难度复用种子 62,000,000 到 62,000,511，每局上限 4,096 步。它们也是阶段评测的种子。结果只反映该训练轨迹在这批种子上的表现。运行 `python scripts/verify_results.py` 可仅用标准库核对发布的逐局数据、统计与步数。

## 下载和续训

在 Linux x86-64 上用 Python 3.10、g++、OpenMP 和 Python 开发头文件。先在 CPU 上完成一次小规模续训检查。无需 Steam、原服务器账号或显卡。

```bash
git clone https://github.com/ahzyang/SpireNet-STS1.git
cd SpireNet-STS1
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux.txt
PYTHON=python JOBS=4 bash scripts/build_linux.sh
python scripts/download.py
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
python -m unittest discover -s tests -q
```

完整断点以 `resume-` 开头，包含训练参数、EMA、AdamW、阶段进度和随机状态。以 `policy-` 开头的文件仅供评测和推理。下载脚本会核对文件大小和 [SHA-256](config/releases.json)。如网络受限，可从 Releases 手动将两个同版本文件放进 `downloads/`，再运行脚本校验。

确认拥有两张空闲的 NVIDIA 显卡且装有支持本机 CUDA 的 PyTorch 后，可显式指定本机分配到的两个物理编号。下面的 0、1 是示例。正式训练应从下载的完整断点开始，避免把 CPU 冒烟测试混入实验。

```bash
python scripts/continue_run.py downloads/resume-452535040.pt --run pilot --gpus 0,1 --mode l --updates 12
python scripts/continue_run.py checkpoints/pilot/latest.pt --run pilot --gpus 0,1 --mode l --updates 96
python -m spire1.evaluate checkpoints/pilot/policy.pt --asc 0 --n 16 --greedy --out results/pilot-a0
```

CPU 检查每次更新 128 个环境步，双卡默认每次 77,824 步。更换采样配置后不保证轨迹逐步相同。继续训练时会在新的环境种子上开始一段采样。详见[组员指南](TEAM_GUIDE.md)。

## 代码入口

| 任务 | 入口 |
|---|---|
| 模型与可见状态编码 | [model.py](spire1/model.py)、[structured.py](spire1/structured.py) |
| PPO、EMA 与课程 | [train.py](spire1/train.py)、[s36.py](spire1/s36.py)、[course.py](spire1/course.py) |
| 采样与双卡任务分配 | [rollout.py](spire1/rollout.py)、[async_pair.py](spire1/async_pair.py) |
| 续训与评测 | [continue_run.py](scripts/continue_run.py)、[evaluate.py](spire1/evaluate.py) |
| 卡牌语义对齐实验 | [card_align.py](spire1/card_align.py)、[来源与重排方式](data/来源.md) |

4M 是当前训练的教师。19M 版本有 19,446,902 个参数，约为 4M 的 4.56 倍。后续可让更大的学生先学习教师的动作分布和价值预测，再逐步减少指导并继续强化学习。这里发布的断点属于 4M 主线。
