# SpireNet-STS1 给 AI 助手的运行指南

[English](AGENTS.md) · [中文首页](README.md) · [评测记录](benchmarks/ironclad/README.md) · [Windows 实战](docs/windows.md#steam)

请在项目根目录执行命令。默认任务是在 CPU 上模拟《杀戮尖塔》一代的铁甲战士三幕对局，无需游戏本体、Steam、API 密钥、GPU 或服务器。先看任务目标，再选择入口。

## 只看结果或构建网页

- **核对公开结果**　执行 `python scripts/verify_results.py`。Python 3.10 及以上的标准库即可。脚本从逐局记录重新统计结果，不加载模型。
- **生成中英双语展示页**　执行 `python scripts/build_showcase.py`，打开 `build/site/index.html`。数据和图像均内嵌。网页源文件在 `showcase/` 和 `docs/assets/`，可用 `?lang=en#run` 或 `?lang=zh#compare` 直达指定语言和位置。
- **实际运行策略**　使用下面的非交互流程。首次安装需要联网，之后复用项目虚拟环境和已校验的模型。若环境、原生组件和所需文件均已就绪，可跳过安装。

## 非交互运行

Windows x64 准备 uv 或 Python 3.12。在 PowerShell 中执行下列命令。双击 `SpireNet.cmd` 会进入交互菜单，自动化时请带参数。

```powershell
.\setup-windows.cmd --no-pause
if ($LASTEXITCODE -ne 0) { throw "安装失败" }
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

Linux x86-64 准备 g++、OpenMP 和 uv，或带开发头文件和 venv 的 Python 3.10。

```bash
bash setup-linux.sh && .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

Linux 演示安装器使用 CPU 版 PyTorch。训练时另建匹配 GPU 的环境。下文涉及模型的 `python` 均指 Linux 的 `.venv/bin/python` 或 Windows 的 `.\.venv\Scripts\python.exe`。

## 读取输出

交互菜单输入 `5` 切换语言。命令行追加 `--lang en` 可显示英文模拟摘要。JSON 字段保持不变。

`python scripts/play.py --json` 成功时在标准输出写入一个 JSON 对象。仅在退出码为 0 时解析，出错则读取标准错误。失败的对局也能正常结束。

| 字段 | 含义 |
|---|---|
| `status` | `won` 通关，`lost` 未通关，`truncated` 触及上限 |
| `samples`、`asc`、`seed` | 权重训练步数、进阶等级、十进制种子 |
| `floor`、`decisions`、`hp` | 到达楼层、决策次数、剩余生命值 |
| `episode` | 相对项目根目录的 UTF-8 JSON 文件名。每次运行独立保存，读取 `path`、`actions`、`card_offers`、`sha256` 查看过程 |

## 其他任务

- **换模型**　追加 `--steps 4000093568 --download` 可下载缺失的 40 亿步模型。省略 `--download` 时只读本地文件。对照[清单](config/releases.json)核对文件名、大小和 SHA-256。摘要出错时先检查本地文件。
- **批量评测**　执行 `python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 8 --out results/agent-a10`。为每次评测选择新目录，报告角色、难度、目标、种子段、决策方式、样本量与截断数。[完整评测方法](benchmarks/ironclad/README.md)
- **续训**　38、39、40 亿步的权重仅供推理。用户要求训练时，运行 `python scripts/download.py --kind resume` 下载 `resume-452535040.pt`，按[续训指南](TEAM_GUIDE.md)使用新任务名。GPU 入口用于已分配的 Linux 设备。
- **实战**　仅在用户要求时使用 `--watch` 启动独立 Steam 副本。Windows 上可先执行 `python scripts/bootstrap.py --bridge`，再执行 `python scripts/play.py --protocol --seed 277343935992060`，离线核对指令，全程不启动游戏。实战中按 F5 暂停会等待人操作，勿把它当成卡死。[安装与快捷键](docs/windows.md#steam)

## 修改和验证

模型和训练代码在 `spire1/`，入口和数据核对工具在 `scripts/`。相关改动后运行 `python -m unittest discover -s tests -q` 和 `python scripts/verify_results.py`。部分测试依赖 Linux、游戏副本或外部参考权重。请勿提交游戏文件、原始实战轨迹、个人路径、密钥和存档。模型文件放在 GitHub Releases。
