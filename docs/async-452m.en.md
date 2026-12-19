# Ironclad 4M training on two GPUs, round three

[中文](async-452m.md) · [Training guide](../TEAM_GUIDE.en.md)

**The third round added 100 million environment steps in 1 h 8 min 32 s.** The final policy won 205 of 512 A0 games and 46 of 512 A10 games. The strongest evidence of improvement was the A0 win rate.

## Paired evaluation

| Metric | 352,535,040 steps | 452,535,040 steps | Change | 95% interval for change |
|---|---:|---:|---:|---:|
| A0 wins | 33.20%（170/512） | 40.04%（205/512） | +6.84 pp | +2.15 to +11.52 pp |
| A0 mean floor | 43.75 | 44.37 | +0.62 floors | −0.37 to +1.61 floors |
| A10 wins | 6.84%（35/512） | 8.98%（46/512） | +2.15 pp | −0.59 to +4.88 pp |
| A10 mean floor | 31.97 | 32.19 | +0.22 floors | −0.91 to +1.32 floors |

Each ascension used Ironclad, three acts, seeds 62,000,000–62,000,511, greedy legal moves from the EMA policy and a 4,096-decision cap. No game hit the cap in 2,048 runs. Scheduled checkpoint 27 was identical to the endpoint. All EMA tensors and 1,024 CPU evaluation rows matched, so we counted those results once.

On A0, 97 seeds won only at the end and 62 only at the start. On A10 the counts were 31 and 20. We resampled matched seed pairs 10,000 times. Only the A0 win-rate interval excluded zero. Differences use unrounded values. The intervals measure variation across seeds along one training trajectory. They exclude retraining variability. These development seeds were reused. Steam results may differ.

| Steps | A0 wins | A0 mean floor | A10 wins | A10 mean floor |
|---:|---:|---:|---:|---:|
| 352,535,040 | 33.20% | 43.75 | 6.84% | 31.97 |
| 360,083,968 | 33.59% | 44.00 | 6.84% | 32.36 |
| 406,233,600 | 42.19% | 45.07 | 8.20% | 32.00 |
| 452,535,040 | 40.04% | 44.37 | 8.98% | 32.19 |

The A0 peak at 406,233,600 led the endpoint by 11 wins. A10 gained 4 over the same period. This is insufficient to diagnose long-term regression. We published the prespecified endpoint.

## Policy sizes and distillation

4M has 4,262,070 parameters. 19M has 19,446,902, about 4.56 times as many. A trained 4M teacher can supply action distributions and values to initialize the larger student. Guidance then fades during reinforcement learning. All results here refer to 4M.

## Training time

Regular training added 20,856,832 steps after the 331,678,208 milestone. Round three ran from 352,535,040 to 452,535,040. Timing experiments ran on separate branches.

| Metric | Previous E | This round L | Difference |
|---|---:|---:|---|
| Active steps/s | 15,305 | 25,674 | +67.7% |
| End-to-end steps/s | 13,710 | 24,320 | +77.4% |
| Total time for 100M | 2 h 1 min 34 s | 1 h 8 min 32 s | 53 min 2 s saved |
| Median learning | 3.75 s | 2.21 s | About 41% less |
| Median sampling | 2.07 s | 2.39 s | About 16% more |
| Median update interval | 5.12 s | 3.04 s | About 41% less |
| Reserved peaks in MiB, learner / sampler | 3,352 / 2,426 | 3,158 / 4,050 | Sampler assisted backprop |
| Resource yields | 2 | 0 | Different background load |

All 15 segments completed without yielding or retrying. Timing excludes preliminary trials and the final evaluation. Starts, curricula and background load differed between rounds. Use the controlled trials below to isolate the scheduling changes.

- 1,270 updates used 304 × 256 steps and 15 used 303 × 256. The run completed 1,285 updates and 12,818 AdamW steps. Nine KL early stops preserved all rollout samples. There were 210,690 finished games, including one capped game.
- The sampler processed 32.57% of training examples in whole microbatches. An average of 3.69 examples per update used the dynamic path.
- Two devices were used per segment. Processes shared one scheduler. The PyTorch allocator limit was 4,096 MiB per GPU, plus driver overhead. The sampler peaked just 46 MiB below this limit. Other systems may differ.

### Utilization

The first segment had 120 device and 120 process SM readings per GPU over roughly 120 and 153 seconds respectively. Process averages exclude two missing readings per GPU.

| Role | Whole GPU | Current process | Prior process |
|---|---:|---:|---:|
| Learner | 82.33% | 50.86% | 60.92% |
| Sampler / helper | 81.79% | 43.98% | 27.46% |

Device totals include other processes. The previous process samples contained 109 and 72 usable observations compared with 118 each now. Use elapsed time and steps for throughput.

## Controlled comparisons

Twenty trials resumed the same 352,535,040 checkpoint on two RTX 5090 GPUs with seed 431, allocator caps of 4,096 MiB per GPU, 304 environments, 256-step rollouts, 8,192 optimizer batches and learning rate 0.00014. Shared runs slept for 35% of elapsed iteration time up to five seconds. All kept BF16 residuals, CUDA Graphs, asynchronous rollouts and background saves.

### Short trials

Each mode ran twice for 12 updates. Steady rates exclude the first two updates. Full rates include startup, warmup, saves and exit. We pooled steps over elapsed time. The first six modes ran in forward and reverse order, then we tested two 512-microbatch modes.

| Mode | Microbatch | Sampler cap | Steady steps/s | Full steps/s | Mean learning | Steady gain |
|---|---:|---:|---:|---:|---:|---:|
| E original | 256 | 0% | 15,208 | 12,544 | 3.77 s | baseline |
| H | 256 | 0% | 19,158 | 14,452 | 2.96 s | +25.97% |
| I | 384 | 0% | 20,705 | 15,372 | 2.74 s | +36.15% |
| J | 256 | 25% | 19,903 | 15,000 | 2.86 s | +30.87% |
| K | 256 | 40% | 19,515 | 14,778 | 2.92 s | +28.32% |
| L | 384 | 35% | 25,708 | 17,977 | 2.21 s | +69.04% |
| M | 512 | 0% | 22,097 | 16,270 | 2.58 s | +45.30% |
| N | 512 | 25% | 26,317 | 18,105 | 2.16 s | +73.05% |

### Longer checks

L, N, N, L ran for 24 updates each. We timed the last 22 updates and full process. Each mode completed 480 AdamW steps across both trials.

| Mode | Steady steps/s | Full steps/s | Peak learner | Peak sampler |
|---|---:|---:|---:|---:|
| L · 384 / 35% | **26,445** | **21,567** | 3,102 MiB | 3,266 MiB |
| N · 512 / 25% | 25,185 | 20,574 | 3,664 MiB | 3,768 MiB |

L led by 4.83% including startup. Extrapolating a full 24-update run plus 72 steady updates gives 25,029 steps/s for L and 23,849 for N over 96 updates. We chose L for the training run. Shared load and hardware affect this ordering.

### Implementation

- Four graph buckets handle 48/16, 64/16, 96/40 and 128/80 entities/actions. Remainders move to the next bucket. Oversized cases use the full dynamic path. Dynamic examples per update dropped from 1,062.4 in E to 6.4 in L.
- Sequential backward graphs reuse scratch memory. Upload microbatch indices together, then process groups. Inputs, gradients and statistics retain separate buffers.
- The sampler holds a frozen policy and assists with whole microbatches of short states. Both devices receive data from pinned memory. After advantage normalization, only the corresponding vector needs another transfer. Sum gradients using one global denominator before clipping, optimizing and updating EMA.
- The 20 trials totaled 288 updates and 2,880 optimizer steps. Each first rollout finished 56 games with mean floor 13.5 and loss from 0.929385 to 0.929425. Floating-point reduction order and later sampling may diverge. The 22,413,312 trial steps are excluded from the main run.

[Checkpoint](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s36-452535040) · [Evaluation and training data](../benchmarks/dual100c/) · [Timing records](../benchmarks/dual100c/summary.json) · [Audit script](../scripts/verify_results.py)
