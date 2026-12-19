# Windows 安装与实战

[English](windows.en.md)

[返回首页](../README.md) · [模型下载](https://github.com/ahzyang/SpireNet-STS1/releases/tag/ironclad-4m-20261220) · [评测记录](../benchmarks/ironclad/)

## 第一次打开

准备 Windows x64 和 [uv](https://docs.astral.sh/uv/getting-started/installation/) 或 64 位 CPython 3.12。完整解压源码，进入能看到 `SpireNet.cmd`、`config` 和 `scripts` 的那一层。建议直接使用 `D:\SpireNet`，以便以后连接 Steam。请在解压后的文件夹中运行。

**推荐使用 [Windows x64 快速包](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220/SpireNet-Windows-x64.zip)。** 包内已有三项本机编译的模拟器组件、38 亿步推理权重与离线展示页。首次运行需联网安装 Python 依赖。若只想查看已有对局，可直接打开 `SpireNet-explorer.html`。

**双击 `SpireNet.cmd`** 会在首次使用时调用 `setup-windows.cmd`。安装器在项目内建立 `.venv`，用 uv 或 pip 安装锁定版本的 NumPy、PyTorch、pybind11。若使用源码包，还会从上游获取模拟器、构建输入与便携编译器，编译器压缩包约 191 MB。首次编译会滚动显示源文件名称。安装最后一步核对公开统计，按需下载并检查约 17 MB 的推荐模型。安装不需要 Steam。

下载页的 `SHA256SUMS.txt` 列出了快速包和各文件的摘要。可在下载目录运行 `Get-FileHash .\SpireNet-Windows-x64.zip -Algorithm SHA256` 对照。解压后 `BUNDLE-SHA256.txt` 还列出额外组件的摘要。需要自己构建时请下载源码 ZIP，或用 `--rebuild` 运行安装器。

| 菜单 | 操作 | 磁盘或窗口变化 |
|---|---|---|
| 1 | 模拟一局。再选 1、2、3 对应 38、39、40 亿步，进阶可填 `17` 或 `A17`。 | 自动获取所选缺失模型，用随机种子。详细记录保存在 `results/demo/`。 |
| 2 | 核对统计。 | 只读已发布的逐局数据。已有 Python 时可直接运行 `python scripts/verify_results.py`，跳过安装。 |
| 3 | 配置可选的实战副本。 | 读取本机 Steam 库，下载桥接所需文件，创建 `steam/sandbox/`。 |
| 4 | 启动实战。 | 先完成 3。选择模型、进阶与速度，打开独立游戏窗口。 |
| 5 | 中文 / English | 切换本次菜单的语言。游戏内演示为简体中文。 |
| 0 | 退出。 | 不启动对局。 |

## 终端与自动化

下面命令均在项目根目录的 PowerShell 中运行。安装可重复执行。命令行带参数时不等待键盘输入，退出码非零表示遇到错误。

```powershell
# 安装或核对环境。强制重新执行构建步骤时追加 --rebuild
.\setup-windows.cmd --no-pause

# 固定种子与随机种子
.\SpireNet.cmd --seed 62000000 --asc 10
.\SpireNet.cmd --seed random --asc 17 --json

# 切换到 40 亿步。加 --download 才会在缺文件时自动下载
.\SpireNet.cmd --steps 4000093568 --download --asc 0 --seed 62000001 --json

# 英文单局摘要，JSON 字段不受语言影响
.\SpireNet.cmd --seed 62000000 --lang en

# 查看所有参数
.\SpireNet.cmd --help
```

`--seed` 接受 1 到 281474976710655 的十进制整数或 `random`。默认种子 62000000 只适用于命令行。`--json` 只用于单局模拟，输出中 `status` 是 `won`、`lost` 或 `truncated`。同一局重复运行会生成独立的文件，`episode` 给出相对路径。

### 离线验证实战指令

只需要在安装后联网获取一次配套工具，不用安装游戏。下列第二条命令在两个本地模拟器之间验证指令和状态，**不会打开游戏**。它与正式统计使用的纯贪心评测分开。

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge
.\SpireNet.cmd --protocol --seed 277343935992060 --asc 10
```

这局在测试环境中得到种子 `3I5MLEF4R0`、836 次决策、894 条指令。不同平台若产生分歧，先核对模型步数、摘要和依赖版本。离线指令每次单独写入 `results/offline-*.json`。

<a id="steam"></a>

## Steam 实战

1. 自备 Steam《杀戮尖塔》一代 V2.3.4，订阅 [ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445) 和 [BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019)。确认两项已下载到游戏所在的 Steam 库。工具会校验游戏与模组版本。
2. 项目和项目解释器的完整路径不能有空格。CommunicationMod 会按空白拆分命令。Steam 库本身可以带空格。
3. 菜单选 3。默认库为 `C:\Program Files (x86)\Steam\steamapps`。其他库填到 `steamapps` 这一层，例如 `D:\SteamLibrary\steamapps`。也可以执行下方第一条命令。它会获取固定版本的 CommunicationMod 与 ECJ，创建独立的测试副本、记录器和测试档。
4. 保持 Steam 运行，关闭普通游戏窗口，菜单选 4 或执行下方第二条命令。默认 A10、3 倍速。模型将独立操作，结束后会关闭本次测试窗口。

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge --game --steamapps "D:\SteamLibrary\steamapps"
.\SpireNet.cmd --watch --seed random --asc 10 --speed 3
```

### 演示快捷键

聚焦独立游戏窗口后操作。首次以 1600 × 900 为启动画布，根据屏幕与负载自动调整帧率。可拖边框、双击标题栏最大化或还原。窗口位置与大小保存在 `results/4M-window.properties`。AI 使用独立指针。

| 按键 | 效果 |
|---|---|
| F1、F2、F3、F4 | 切换 1、2、3、4 倍目标速度。实际耗时也受通信、渲染和推理影响。 |
| F5 | 暂停或继续。等待期间可查看 AI 即将发送的指令。 |
| F6 | 前进一条指令，收到回执后暂停。一步可能只是选目标或确认。 |
| F7 | 开关奖励选牌暂停，方便观察构筑。按 F5 继续。 |

更新旧版建议解压到新目录，重新运行菜单 3。使用 Git 更新并保留已有独立副本时，先在项目虚拟环境运行 `python scripts/bootstrap.py --bridge` 更新桥接补丁，再运行菜单 4。不要把游戏文件复制到新版快速包。

连续 12 回合未刷新敌方最低血量时，实战桥接会尝试采样以脱离僵局。每场战斗上限 100 回合，每局最多 4,096 次决策。脚本发现状态差异会停止。

**测试档会重置。** 请勿在 `steam/sandbox/` 存放个人存档或把它链接到 Steam 原目录。`results/4M实战记录.csv` 保存本次游戏结果，`results/online-*.audit.json` 保存核对摘要。未核对完的局会另行标记。原始日志和配置只留在本机。

## 常见问题

| 现象 | 处理方式 |
|---|---|
| 找不到 Python 3.12 | 安装 uv 后重开终端，或先确认 `py -3.12 --version` 能执行。已有不兼容的 `.venv` 时用新的解压目录。 |
| 下载中断或哈希校验失败 | 先重试安装。对已存在但摘要错误的文件，先检查并移出下载目录，保留备份。模型可从 Releases 手动放到 `downloads/`，保持文件名，再用下载脚本复核。[模型清单](../config/releases.json)和[源码清单](../config/sources.json)分别列出预期摘要。 |
| 找不到 `sts_env` 或 `sts_replay.exe` | 在根目录运行 `.\setup-windows.cmd --no-pause --rebuild`，确认编译完成，并使用本项目的解释器。内存紧张时可先执行 `$env:JOBS = '1'`。 |
| Steam 路径有误或模组版本不符 | 确认库中同时有 `common\SlayTheSpire` 与 `workshop\content\646570`。已建立的配置在 `vendor/toolkit/sts.config.json`，更换库后可在新目录重新配置。不要跳过校验。 |
| 游戏中出现 `DIFF` | 保留日志，先用同一模型和十进制种子执行 `--protocol`。报告问题时提供版本、种子、首处分歧和脱敏后的摘要，避免上传整个游戏目录。 |
| 只能看数据，暂时无法装依赖 | 打开[在线复盘](https://ahzyang.github.io/SpireNet-STS1/)或下载[单文件展示页](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220/SpireNet-explorer.html)后用浏览器打开。 |
