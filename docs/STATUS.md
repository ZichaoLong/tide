# R3 的 Stage A 与 B-formal 已并行运行

北京时间 2026-11-29 21:39，344 个主体中 321 个已选方并通过逐项审计，23 个继续 A，对照已选 0 个。312 个主体已取得 B-formal 授权，9 个等待对应形状的 HBM 短测。B 正式训练在贵阳 NPU 运行 140 项、排队 16 项，在本机 CPU 运行 34 项、排队 1 项，完整验收 0 个。查最新状态用 `python scripts/status.py`。[平台与训练现场核验](evidence/pilot-r3-pool-car-20261129.json) · [阶段定义](portable-execution.md#从-a-逐主体进入-b)

| 执行地点 | 资源和实际队列 |
|---|---|
| 贵阳 `pool-robot` 原作业 1 | 8 张物理板、16 颗逻辑芯片。全部阶段共 75 个 NPU worker 在跑，16 项在节点等位。 |
| 贵阳 `pool-car` 作业 car-3 | 已获配一个八板节点，运行上限 181 小时。75 个 NPU worker 在跑，16 项在节点等位。抽查的 10 个 B-formal worker 均已完成优化器更新。 |
| 贵阳 `pool-car` 作业 car-2、car-4 | 两份均已登记，平台分别为 `Pending / OSQueuing`、`Pending / Queuing`。获配后自动接单，运行上限分别为 365、181 小时。父池剩余 16 颗逻辑芯片分布在两台机器上，分别空 14 和 2 颗。 |
| 本机账户 runq | 全部阶段共 41 个 CPU worker 在跑，39 项等位。普通自动目标为 40 个，另可手动派发。 |

21:38:58 至 21:41:58，两台贵阳节点和本机 CPU 正在执行的 174 项 B-formal 共训练 3,766,144 token，合计约 20,923 token/s。换池前按各任务已观察到的步速估算，103 项在跑 B-formal 中有 33 项的剩余训练超过 72 小时，其中两个 d256 mixed9 主体分别还需约 300 和 275 小时。[逐任务测速、batch 与 NLL 记录](evidence/pilot-r3-large-batch-baseline-20261129.json)

A 选方、每个 B 正式或复跑种子、每个终态确认分别记评估预约。[账本与候选核验](evidence/pilot-r3-stage-b-evaluation-20261129.json)

每个已完成选方的主体通过自身审计即可开训。对照的全局匹配仍需要全体主体的 A3 活动量。对照结果齐备后才能做完整比较。6 个代表主体及匹配对照的 B-repeat，以及随后 B-confirmation 的依赖按原计划执行。[训练与终评规则](portable-execution.md#从-a-逐主体进入-b)

本批剩余约 5,644 物理卡时，全批截止为北京时间 12 月 20 日 00:48:33。控制器按实际获配节点推进，本机 CPU 独立派发。活动检查点按 180 秒在完整更新处保存，终态和科学证据归档到华东。[跨位置接续](portable-execution.md#本机-cpu-交接)
