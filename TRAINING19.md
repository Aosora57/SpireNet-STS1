# 铁甲战士 19M · A10 单卡续训

此分支用于从 **633,487,360 环境步**接手训练。自带安装与校验入口，不需要 Steam、游戏本体、原服务器或 API 密钥。请在独立目录操作，原来的 4M 演示环境可以保留。

- [训练分支](https://github.com/ahzyang/SpireNet-STS1/tree/training/19m-a10) · [固定版本源码 ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/s49-19m-633487360.zip) · [模型下载](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360) · [大小与 SHA-256](config/s49.json)
- 北京时间 2026-12-21 10:44:23，训练已完成第 8,140 轮和 78,904 次优化更新。学生为原版 19,446,902 参数模型，教师为 3,800,085,888 步的冻结 4M EMA。
- 学生文件含在线模型、EMA、AdamW 状态、KL 自适应学习率上限、课程、步数及 PyTorch CPU/CUDA 随机状态。仅清理了原机器路径与运行名。续训会重开模拟对局，不承诺逐位复现服务器后续轨迹。两台电脑各自更新，各自的步数不能相加。

## 已下载过上一版的用户

为保留之前的训练进度，请使用新目录或新运行名。若本机已检出 `training/19m-a10`，请在仓库根目录、已激活的训练环境内执行以下命令。将 GPU 编号换成本机获准使用的卡号。

```bash
git pull --ff-only
python training19.py fetch
python training19.py check
python training19.py train --gpu 0 --run a10_633m --updates 2
```

确认两轮更新完成后，沿用 `--run a10_633m` 并去掉 `--updates 2` 即可持续训练。评测和暂停子命令也要带同一运行名。旧目录的 `latest.pt` 不会被下载操作覆盖。如果想继续旧实验，请使用[上一版代码与文件](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-583057408)。

## 1. 安装与验收

建议使用 64 位 CPython 3.12 和支持原生 BF16 的 NVIDIA 显卡。训练依赖 CUDA 12.8 版 PyTorch 2.11.0 及兼容驱动。预留至少约 6 GiB 可用显存和充足的磁盘空间。Linux 需 bash、g++、OpenMP、Python 开发头文件和 venv。Windows x64 使用完整的官方 CPython，脚本会下载固定版本的 LLVM-MinGW。构建依赖及许可见 [NOTICE](NOTICE.md)。

```bash
git clone --branch training/19m-a10 --single-branch https://github.com/ahzyang/SpireNet-STS1.git SpireNet19
cd SpireNet19
```

**Windows PowerShell**

```powershell
py -3.12 setup19.py
.\.venv19\Scripts\python.exe training19.py train --gpu 0 --updates 2
```

**Linux**

```bash
python3.12 setup19.py
.venv19/bin/python training19.py train --gpu 0 --updates 2
```

示例的 0 是队友本机 `nvidia-smi` 列出的物理编号。请换成该机获准使用的编号。安装器只在项目内创建环境、编译模拟器、下载两份权重并执行 CPU 自检，不会启动 GPU 训练。只想做 CPU 验收可运行 `python setup19.py --cpu`，对应的环境名为 `.venv19-cpu`。

首次自检应显示 `CPU smoke passed`。自检对临时副本执行 32 个环境步、一次 FP32 学习更新和保存重载。GPU 两轮试跑使用正式训练配置，会保留进度。首次从发布断点跑完两轮应到 **633,643,008** 步。查看 `checkpoints/ironclad19/train.jsonl`，检查首轮 `pre_step` 为 78904、`physical_cards` 只有所选卡、`gpu_count` 为 1、`trained_rows` 大于 0。

如需手动下载，将 Release 的两个 .pt 文件原名放到 `downloads/`。进入对应虚拟环境后执行 `python training19.py fetch` 校验并补齐文件，再执行 `python training19.py check`。已有文件校验失败时会报错并保留原文件。

## 2. 持续训练与评测

在两个终端分别进入项目目录，Windows 使用 `.\.venv19\Scripts\Activate.ps1`，Linux 使用 `source .venv19/bin/activate`。也可将下面命令中的 python 换成上面的完整解释器路径。

**终端一**持续训练，自动优先恢复本机的 `checkpoints/ironclad19/latest.pt`。未设置步数上限。

```bash
python training19.py train --gpu 0
```

**终端二**独立运行 CPU 评测与教师衰减判定，建议与训练同时启动。默认 1 个评测进程，CPU 余量大时可提高到 2～8 个。评测积压时可继续运行以补完。

```bash
python training19.py watch --workers 1
```

- 每轮 304 × 256 = 77,824 环境步，PPO 批量 8,192，微批 128，BF16、CUDA Graphs、单卡异步采样。学习率 2.25e-5，教师策略与价值系数 1.5 和 0.5，EMA 0.9985，KL 反馈开启。每轮保存一次完整断点。新实验用 `--run my19`，两个终端和暂停命令须用同一个名字。
- 每跨过 1 亿步保存对应的 `milestone-*.pt`，下一次为 7 亿。每 30 分钟训练时间另存 `panel-*.pt`。评测结果在同名 .json 的 `dev["10"]` 中，`rate` 为胜率、`floor` 为平均楼层。A0 和 A10 各 512 局，种子从 62,000,000 开始，贪心动作，每局上限 4,096 步。胜利按模拟器三幕口径统计。快照会累计占用磁盘。
- 教师目前全权重参与。以本机新产生的连续三次定时评测判定，A10 平均胜率达到教师 442/512 减 1 个百分点，且每轮截断率不超过 1% 时，评测器写入 `KICK_RELEASE`，随后在 1,200 轮内线性减至零。没有开启 watch 时会继续保存快照，但不会自动判定。历史评测队列不随断点分发。
- 训练进程将 PyTorch 分配器限制在 4,096 MiB，驱动和 CUDA 上下文另占显存。启动要求剩余至少 5,746 MiB 且低于 78°C。运行中达到 84°C 或空余不足 850 MiB 时退出。发生显存分配错误时，用同一个运行名加 `--micro 96` 或 `--micro 64` 重试。此便携版没有服务器调度器或自动重启服务。
- **安全暂停**用下方命令。等待训练终端完成本轮保存并退出后再恢复。评测进程可以单独用 Ctrl+C 退出。每次重启以完整的 latest.pt 为准，异常退出时日志末行可能尚未提交。

```bash
python training19.py pause
python training19.py train --gpu 0 --resume-paused
```

## 3. 单独评测任意断点

只做推理时，可从同一 Release 下载 `policy-19m-633487360.pt` 放在 `downloads/`，将下方命令中的权重文件换成它。该文件仅含最后一轮的 EMA 权重和推理所需元数据。续训仍需完整断点和冻结教师。

```bash
python -m spire1.evaluate downloads/resume-19m-633487360.pt --panel course --asc 10 --greedy --n 512 --batch 128 --threads 4 --out results/a10-633487360
```

输出到 `results/a10-633487360/summary.json`。需要快速确认推理时可用 `--n 8` 并更换输出目录，小样本结果不等同于固定 512 局评测。
