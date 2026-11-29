# R3 贵阳四份八板作业保留，正式队列可热调整

北京时间 2026-11-29 23:26，贵阳四份八板正式作业均已按平台 ID 保留，运行中的项目 runq 可持续追加任务。至 11 月 30 日 11:26 的 12 小时需要 384 物理板时，核实时项目尚余约 5,594 板时。保留持续到用户解除，最晚交接时间由平台租期、runq 截止和项目硬预算决定。四个节点的 runq 实例均已核对，跨采样持续运行的 215 个队列任务保持相同进程身份。每个节点各抽查一条 B-formal，四条均继续完成了优化器更新。[保留及热派发实证](evidence/pilot-r3-guiyang-retention-20261129.json) · [配置与接续](portable-execution.md#贵阳-r3-正式续跑)

23:27 的项目快照显示，344 个主体中 322 个已选方并获准进入 B-formal，22 个仍在 Stage A。B-formal 运行中有 185 个 NPU worker、48 个 CPU worker，另有 1 个 CPU worker 排队、88 个待全局派发，已完成 0 项。匹配对照尚待全体主体的 A3 活动量。[状态入口](../scripts/status.py)

原贵阳作业 runq 484 和 388 已从各自验收的检查点迁至 car-4，正式任务指纹、batch、学习率和优化器状态均沿用。按迁移前后已完成的更新估算，484 的剩余时间从约 91 小时降至约 21 小时，388 从约 298 小时降至约 188 小时。415 和 475 也已在 car-4 接续为 runq 35 和 36。387 在原处运行，目的节点有符合预约的空位时由既有迁移服务接续。[迁移与恢复](portable-execution.md#正式任务迁移与-72-小时试验)

贵阳正在对 484、387 的 batch 2 与 16 做同曝光量的双种子质量比较。484 在 0.25 Mi 训练 token 处的两个 selection NLL 差值为 +0.724、+0.729。本机 475 在首个 8 Ki 配对上，保留全局 batch 2 并拆成两份的差值为 +0.000003；四芯片全局 batch 4 为 +0.220，双芯片全局 batch 16 为 +0.381。388 的双芯片全局 batch 4 为 +0.212。正式批继续采用原配方。长程质量看贵阳 1 Mi、必要时 2 Mi 和 12 Mi 端点。[质量判据](portable-execution.md#碎片资源上的大-batch-实验)

253 保持 batch 2，由本机 CPU 换至 NPU 的首个 8 Ki 配对为 15.3 → 46.2 token/s，NLL 差值 +0.0023。两个 CPU 种子的 1 Mi 对照已从同配方 A2 结果核验。新增本机 runq 283、284 各补一条 1 Mi NPU 轨迹，接在对应芯片的短测后面。查 `python scripts/status.py --json` 中的 `runtime.b_formal`、`runtime.batch_trials` 和 `runtime.time_to_completion_trials`。[原始记录与交接](portable-execution.md#正式任务迁移与-72-小时试验)
