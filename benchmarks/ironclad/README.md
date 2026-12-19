# 铁甲战士 4M 评测记录

[English](README.en.md)

[首页](../../README.md) · [逐种子对照](https://ahzyang.github.io/SpireNet-STS1/#compare) · [发布清单](../../config/releases.json) · [训练起点与续训](../../TEAM_GUIDE.md)

## 复核顺序

只需 Python 3.10 或更高版本，在仓库根目录运行 `python scripts/verify_results.py`。它用每一行的种子、胜负、楼层和截断标志重算统计，检查步数、更新计数和权重摘要是否与发布清单一致。它不会下载权重，也不会重新跑游戏。

| EMA 权重对应的环境步数 | A0 胜局 / 平均楼层 / 截断 | A10 胜局 / 平均楼层 / 截断 |
|---|---:|---:|
| [3,800,085,888](3800085888.json) | 487 / 50.60 / 4 | 442 / 48.56 / 0 |
| [3,900,011,904](3900011904.json) | 481 / 50.55 / 2 | 435 / 47.89 / 0 |
| [4,000,093,568](4000093568.json) | 489 / 50.57 / 1 | 441 / 48.38 / 0 |

每格分母 512。`traces0` 和 `traces10` 中每行按顺序记录 `[种子, 最终楼层, 最终幕, 胜利, 截断, 决策数]`。每个档位都用 62,000,000–62,000,511，按 128 局分批。铁甲战士，三幕，最多 4,096 次决策，按模型贪心选择合法动作，关闭防僵持采样。截断计入分母。平均楼层包含所有对局。

三次取样来自同一训练过程。种子反复用于阶段评估，也用于挑选默认权重。38 亿步与 40 亿步在 A10 有 402 局共同获胜、40 局仅前者胜、39 局仅后者胜、31 局均未通关。**两版只差一场，无法据此确认谁在新种子上更强。** A0 表内最高分来自 40 亿步版。

## 运行模型

按[安装说明](../../README.md#quickstart)准备环境。在 Linux 上先执行 `source .venv/bin/activate`，在 Windows PowerShell 中可将下方 `python` 换成 `.\.venv\Scripts\python.exe`。完整评测需要比单局更长的时间。

```bash
python scripts/download.py --kind policy --steps 3800085888
python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 0 --greedy --n 512 --batch 128 --threads 4 --out results/course-38-a0
python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 512 --batch 128 --threads 4 --out results/course-38-a10
```

### 换一批种子复测

本次发布先选定 38 亿步模型，再在 Windows x64 上按下方命令跑 78,900,000–78,900,127。相对 `test` 起点 73,000,000，偏移为 5,900,000。该种子段与上表不重叠，未用于本次选模。没有核查整个训练历史中每个环境种子是否与它重合。

```bash
python -m spire1.evaluate downloads/policy-3800085888.pt --panel test --offset 5900000 --asc 10 --n 128 --batch 16 --greedy --threads 2 --out results/recheck-38
```

[复测汇总及 128 行结果](recheck-a10.json)记录了 109 胜、19 负、0 截断，平均 48.66 层，A10 胜率 85.16%。运行环境为 CPython 3.12.14、PyTorch 2.15.0、NumPy 2.5.5。跨平台浮点、线程与批量差异可能改变接近同分的动作。

### 追一局发生分歧的种子

种子 62,000,004 对应 `course` 的偏移 4。38 亿步通关，40 亿步停在第 50 层。一次运行传入两份策略，会把第二份与第一份做配对统计。单局仅适合检查动作，不能据此判断总体胜率。

```bash
python scripts/download.py --kind policy --steps 4000093568
python -m spire1.evaluate downloads/policy-3800085888.pt downloads/policy-4000093568.pt --panel course --offset 4 --asc 10 --greedy --n 1 --threads 2 --out results/seed-62000004
```

`summary.json` 含 SHA-256、汇总及差值，每份模型另有一个 `.jsonl`，记录每局的 `path`、`card_offers`、`actions` 等字段。再次指定相同的输出目录会更新同名文件。

## 一局 Steam 实战

[逐层摘要](steam-a10.json)来自已有的 A10 实战，种子 `3I5MLEF4R0`，对应十进制 `277343935992060`。38 亿步模型做出 836 次决策，转换成 894 条指令。对局和战斗字段共核对 895 个状态，未发现差异。实战指令含界面操作，决策数、指令数与出牌数含义不同。最后的本体画面在第 50 层，模拟器记录结算为第 51 层。

摘要取各层首末帧的血量、卡组差分、遗物和金币。升级会表现为旧牌移出、新牌增加。摘要没有原始状态和存档。它展示一局完成记录，无法单独重做原始本体核对。安装 [Windows 桥接工具](../../docs/windows.md) 后可用 `.\SpireNet.cmd --protocol --seed 277343935992060` 离线生成并核对这局的模拟指令。
