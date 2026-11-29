# R3 正式训练与大 batch 对照在贵阳并行运行

北京时间 2026-11-29 22:29，344 个主体中 322 个已选方、通过审计并取得 B-formal 授权，22 个继续 Stage A。当前的 9 个显存测量已验收，等待该项授权的主体为 0。B-formal 在贵阳 NPU 运行 185 项，在本机 CPU 运行 35 项、排队 1 项，完整 B-formal 结果为 0。101 个尚待全局派发的候选都使用 CPU。[本轮现场记录](evidence/pilot-r3-batch-fragments-20261129.json)

| 执行地点 | 观测到的运行情况 |
|---|---|
| 贵阳正式作业 | 原 pool-robot 作业 1 和 pool-car 的 car-2r、car-3、car-4 各获配 8 张物理板，共 32 板。各阶段分别有 75、42、75、10 个 NPU worker 在跑。32 个原先在旧节点等位的尝试已证明从未开工，并在两个新节点接续。 |
| 本机账户 runq | 各阶段共 41 个 CPU worker 在跑，39 项在本机队列等位。 |
| 贵阳大 batch 短测 | 484、387、475 的 11 个单芯片形状全部完成。二板作业已完成 11 个参考、数值核对和计时任务并释放资源。本机双芯片复核也已结束。 |
| 贵阳大 batch 质量对照 | 两份一板作业在跑 484、387 各两个种子的 batch 2 基线。两者已选 batch 16 进入同曝光量对照。pool-car 的补测一板作业和 pool-robot 的一板作业都在各自队列第 2 位。 |

475 的贵阳训练段在每芯片 batch 8 时，双芯片全局 batch 16 达到 86.6 token/s，四芯片全局 batch 32 达到 171.8 token/s。质量判定需等 batch 2 与候选在相同种子、相同曝光量上都完成 selection 评估。试验客户端会按结果接续到 2 Mi 或 12 Mi token，并按已通过的形状提交后续实验。用 `python scripts/status.py --json` 查看 `runtime.b_formal` 和 `runtime.batch_trials`。[试验判据与恢复](portable-execution.md#碎片资源上的大-batch-实验)

匹配对照仍依赖全体主体的 A3 活动量。完整正式结果用于选出 6 个代表主体及对应对照进入 B-repeat，随后执行 B-confirmation。正式批次剩余约 5,625 物理卡时，截至北京时间 12 月 20 日 00:48:33。训练在完整更新处按 180 秒间隔保存活动检查点。[阶段与交接](portable-execution.md#从-a-逐主体进入-b)
