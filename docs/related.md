# 《杀戮尖塔》一代 AI 项目调研

[English](related.en.md)

[项目首页](../README.md) · [本项目评测](../benchmarks/ironclad/README.md) · [实战复盘](https://ahzyang.github.io/SpireNet-STS1/#run)

**一代已有能从开局打到心脏的公开 AI。** 如果想直接体验高难度整局，先看 Apotheosis。如果关心在相同模拟器上怎样把学习与搜索拆开，先看 sts-ironclad-agent 和 sts-rl-agent。如果只想自动打当前战斗，Steam 创意工坊也有现成的入口。

整理于 2026-12-19 至 20 日。按一代游戏、公开可访问、能辨认技术路径筛选。检索覆盖 GitHub 仓库与发布页、Steam 创意工坊、作者视频、技术报告和论文。下面的成绩来自各作者披露，未在这里复跑第三方程序。条目按用途排列，未穷尽所有项目。

## 整局决策与强化学习

| 项目与入口 | 它怎样做决策 | 读结果时要留意什么 |
|---|---|---|
| [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) · [权重](https://github.com/StS-Apotheosis/Apotheosis/releases) · [报告](https://sts-apotheosis.github.io/report-001.html) | 铁甲战士，深度强化学习与 Transformer，贪心直接用策略网。搜索另用两张价值网，每张约 14M 参数。仓库公开运行时与权重，未提供完整训练器。通过 CommunicationMod 接入本体。 | 报告给出的 A20 碎心率为贪心 93.53%（1,000 万局）、搜索 97.1%（2,048 局）。仓库首页将贪心成绩列为 93.6%，此处按报告原值。 |
| [Amber Eye](https://8e9f.github.io/amber_eye/) | AlphaZero 式自我对弈，使用 RNGFix。 | 作者披露用个人电脑训练约 1,380 万局，铁甲战士 A20 碎心 90 / 100。 |
| [STS1 Combat Solver](https://github.com/Yongzhaooo/sts1-combat-solver) · [创意工坊](https://steamcommunity.com/sharedfiles/filedetails/?id=3814773843) | 战斗支持四角色。铁甲战士全自动模式另有局外小网络与路线规则。 | 2,442 局 A20 三钥匙碎心 73.1% 是训练期数据。独立测试表现还要另看。 |
| [Spire Learn](https://github.com/klottick/spire-learn) | 自建环境，搜索教师蒸馏出战斗网，研究铁甲战士 A20。 | 历史第 8 轮 512 局中 191 局击败第一幕首领，第三幕通关 0 局。需看环境版本。 |
| [sts-ironclad-agent](https://github.com/destire-mio/sts-ironclad-agent) · [r11 对照](https://github.com/destire-mio/sts-ironclad-agent/blob/main/docs/combat-solver-r11-20261119.md) | 铁甲战士，战斗外用蒸馏网络，战斗中搜索，使用 sts_lightspeed。 | 作者报告 r11 在 512 个模拟种子上 A20 碎心 59.0%。本体 501 局的 50.1% 用的是前一版战斗搜索，两组要分开看。 |
| [sts-rl-agent](https://github.com/Jialeiv/sts-rl-agent) | 保持战斗 MCTS 相同，替换非战斗决策，附训练权重。 | 原始铁甲战士 A0 对照使用 50 个保留种子。另有独立的机器人角色实验。 |
| [Spire AI](https://github.com/EthanH3514/slay_the_spire_ai) | 用公开信息做 AlphaZero 风格的战斗搜索，另学构筑和路线。 | 与本项目均涉及 A10 铁甲战士。作者列出的 32 局里有 11 局通过第一幕，整局通关 0 局。适合查阅分幕诊断。 |
| [SpireRL](https://github.com/temper-zhong/SpireRL) | 四角色、带动作掩码的 PPO，比较奖励塑形与前瞻指导。 | 提供固定种子实验汇总和作图方法。项目说明历史权重及原始轨迹未随该实验公开。 |
| [STS-AI-Master](https://github.com/XlousMao/STS-AI-Master) | 中文说明，Java 模组采集、Protobuf、Python PPO 训练、ONNX 客户端。 | 适合查看训练和部署之间的数据接口。未据系统吞吐推断通关率。 |
| [AscensionAI](https://github.com/JustinoChan/AscensionAI) · [实验面板](https://justinochan.github.io/AscensionAI/dashboard/) | 从启发式行为克隆出发，再以 PPO 微调，提供并行采集与评测面板。 | 适合比较监督预热与强化学习的实验组织方式。 |

## 可直接体验的工具、助手与战斗代理

| 项目 | 公开形式与使用范围 |
|---|---|
| [BattleAIMod](https://steamcommunity.com/sharedfiles/filedetails/?id=2848752403) | Steam 创意工坊的自动战斗模组。玩家在战斗中点击开始，路线和构筑仍由玩家处理。 |
| [Bottled AI](https://github.com/xaved88/bottled_ai) · [作者演示](https://www.youtube.com/watch?v=vLJPlYQf-0U) | 可调策略的 Python 爬塔机器人。能设置种子和运行局数，视频展示机器人角色的一局。 |
| [spirecomm](https://github.com/ForgottenArbiter/spirecomm) · [早期演示](https://www.youtube.com/watch?v=obtg0tredJg) | CommunicationMod 的 Python 接口和示例 AI。作者 2019 年的视频展示了当时三个角色的通关过程。 |
| [AlphaStS](https://github.com/MANGO1234/AlphaStS) | 给定敌人、牌组、遗物和药水，学习解决指定战斗。单场胜率与整局通关率使用不同分母。 |
| [Spire Agent](https://github.com/AttemorySystem/spire-agent) · [发布页](https://github.com/AttemorySystem/spire-agent/releases) | 按地图、构筑和战斗分工，结合模拟器、搜索和大语言模型。作者列出铁甲战士与机器人 A20 碎心案例。单局案例不能推出总体胜率。 |
| [STSAgent](https://github.com/ifree/STSAgent) · [MCPTheSpire](https://github.com/ifree/MCPTheSpire) | 提供游戏内聊天和局面建议。配合 MCP 接口可自动操作，需配置相应模型服务。 |
| [STS-AISlayer](https://github.com/gurio-wine/STS-AISlayer) | 中文模组，使用大语言模型 API 控制角色。适合研究怎样把游戏状态交给外部模型。 |

## 评测、环境与参考实现

- [SpireBench](https://arxiv.org/abs/2610.12596) 对比 20 个大语言模型在高难度长程决策中的表现，拆开研究战斗、构筑和后期掉队。适合设计分幕指标。
- [Epoch AI 的 SpireClimb](https://epoch.ai/publications/ai-systems-are-improving-rapidly-at-slay-the-spire-and-its-sequel) 同时涉及一代和二代。做一代比较时需单独筛选版本、角色和目标。
- [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) 与 [配套工具](https://github.com/bpblakely/sts-lightspeed-toolkit) 提供模拟、回放和状态核对。[CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) 用来连接游戏与外部进程。这些工具可供不同策略复用。
- [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet) 面向**二代**。本项目参考其网络模块与训练方法，在一代环境重新训练。两个项目的权重不能直接混用。

## 怎样比较本项目

**先把目标对齐。** A10 指进阶 10。A20H 指进阶 20，要求第四幕击败心脏。本项目首页统计的是 A0 / A10 三幕通关。选取相同难度后，还要统一角色、种子集合、游戏版本、是否允许搜索、每局决策上限，以及种子是否参与过模型选择。

**再看一次决策用了什么。** 本项目用同一个 4M 模型决定战斗、选牌、商店、营火、事件和路线。评测直接取最高分合法动作，无需外部模型 API。可以先用 [512 局逐种子对照](https://ahzyang.github.io/SpireNet-STS1/#compare) 找到两版胜负不同的局，再用 [复现命令](../benchmarks/ironclad/README.md) 导出动作和路线。这比只看通关百分比更容易判断改动影响了哪些局面。
