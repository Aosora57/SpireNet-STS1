# AI projects for the original Slay the Spire

[中文](related.md) · [Overview](../README.en.md) · [Our protocol](../benchmarks/ironclad/README.en.md) · [Steam replay](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run)

For a high-ascension Ironclad agent, start with Apotheosis. To study what combat search adds, compare the two sts_lightspeed projects below. Steam Workshop has options for automating individual battles.

Surveyed December 19–20, 2026. We checked public repositories and releases, Steam Workshop, author videos, reports and papers. Results below come from their respective authors. We did not rerun these agents. The selection is illustrative.

## Run policies and reinforcement learning

| Project | Approach | What the results cover |
|---|---|---|
| [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) · [Releases](https://github.com/StS-Apotheosis/Apotheosis/releases) · [Report](https://sts-apotheosis.github.io/report-001.html) | Transformer RL for Ironclad. One policy for greedy moves, two additional value networks for search. Each has about 14M parameters. CommunicationMod connects to the game. | A20 Heart, 93.53% greedy over 10 million runs, 97.1% with search over 2,048. The README lists 93.6% greedy. We use the report value. Runtime and weights are public. The full trainer is omitted. |
| [Amber Eye](https://8e9f.github.io/amber_eye/) | AlphaZero-style self-play with RNGFix. | 90 of 100 A20 Heart wins on Ironclad. The author describes roughly 13.8 million training games on a desktop. |
| [STS1 Combat Solver](https://github.com/Yongzhaooo/sts1-combat-solver) · [Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3814773843) | Four characters in combat. Ironclad autopilot adds a small network and routing rules. | 73.1% of 2,442 A20 three-key Heart runs **in training**. A separate evaluation is needed for a held-out result. |
| [sts-ironclad-agent](https://github.com/destire-mio/sts-ironclad-agent) · [r11 study](https://github.com/destire-mio/sts-ironclad-agent/blob/main/docs/combat-solver-r11-20261119.md) | Distilled non-combat network with combat search on sts_lightspeed. | 59.0% A20 Heart across 512 simulated seeds with r11. The 50.1% over 501 actual games used an older combat solver. |
| [sts-rl-agent](https://github.com/Jialeiv/sts-rl-agent) | Holds MCTS fixed to isolate non-combat learning. Weights available. | 50 held-out A0 Ironclad seeds. The separate Defect experiment is incomplete. |
| [Spire AI](https://github.com/EthanH3514/slay_the_spire_ai) | Public-information AlphaZero-style combat search, separate deck and routing decisions. | A10 Ironclad. Cleared Act I in 11 of 32 runs with zero full clears. Useful act-level diagnostics. |
| [Spire Learn](https://github.com/klottick/spire-learn) | A20 Ironclad in a custom gym with a distilled combat policy. | Historical round 8 passed the Act I boss in 191 of 512 games, with zero Act III clears. Check the simulator version. |
| [SpireRL](https://github.com/temper-zhong/SpireRL) | Masked PPO on four characters with reward and lookahead experiments. | Fixed-seed summaries and plotting. Historical weights and raw trajectories are excluded. |
| [STS-AI-Master](https://github.com/XlousMao/STS-AI-Master) | Java collection, Protobuf, Python PPO and an ONNX client. | Useful deployment architecture. Training throughput alone cannot establish win rate. |
| [AscensionAI](https://github.com/JustinoChan/AscensionAI) · [Dashboard](https://justinochan.github.io/AscensionAI/dashboard/) | Heuristic cloning, PPO and parallel rollout collection. | Useful for studying warm starts. Boss win rate and full-run win rate use different denominators. |

## Tools and assistants

| Project | Scope |
|---|---|
| [BattleAIMod](https://steamcommunity.com/sharedfiles/filedetails/?id=2848752403) | Workshop combat automation. The player still handles routing and deck construction. |
| [Bottled AI](https://github.com/xaved88/bottled_ai) · [Video](https://www.youtube.com/watch?v=vLJPlYQf-0U) | Configurable Python bot. Choose seeds and game count. The video shows a Defect run. |
| [spirecomm](https://github.com/ForgottenArbiter/spirecomm) · [Video](https://www.youtube.com/watch?v=obtg0tredJg) | Python client and example agent for CommunicationMod. A 2019 video shows clears with three characters. |
| [AlphaStS](https://github.com/MANGO1234/AlphaStS) | Learns a specified encounter with given deck, relics and potions. An encounter is a different unit from a run. |
| [Spire Agent](https://github.com/AttemorySystem/spire-agent) · [Releases](https://github.com/AttemorySystem/spire-agent/releases) | Combines routing, deck and combat specialists using a simulator, search and an LLM. |
| [STSAgent](https://github.com/ifree/STSAgent) · [MCPTheSpire](https://github.com/ifree/MCPTheSpire) | Chat and advice with optional automation through MCP. Requires a model service for LLM decisions. |
| [STS-AISlayer](https://github.com/gurio-wine/STS-AISlayer) | Chinese mod connecting an LLM API to the game. Event, campfire and shop decisions remain incomplete. |

## Benchmarks and reusable components

- [SpireBench](https://arxiv.org/abs/2610.12596) compares 20 language models on long-horizon decisions. It separates combat, drafting and late-run failures.
- [Epoch AI's SpireClimb](https://epoch.ai/publications/ai-systems-are-improving-rapidly-at-slay-the-spire-and-its-sequel) covers both games. Filter by game, character and target.
- [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) and its [toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit) support simulation, replay and state checks. [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) connects external agents.
- [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet) targets the **sequel**. We adapted network components and trained separately on the original. The weights are incompatible.

## Reading the numbers

Match the character, difficulty, goal, simulator version, seed set, search budget, cap and selection protocol. A10 is Ascension 10. A20H requires beating the Heart in Act IV on Ascension 20. SpireNet reports A0 and A10 through Act III.

Our 4M model covers combat, rewards, shops, rest, events and routing with greedy legal moves and no external API. Use the [512-seed comparison](https://ahzyang.github.io/SpireNet-STS1/?lang=en#compare) and [replay instructions](../benchmarks/ironclad/README.en.md) to locate specific disagreements.
