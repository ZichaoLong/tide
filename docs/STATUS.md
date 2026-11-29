# R3 正式训练已开始按检查点重排长任务

北京时间 2026-11-29 23:09，344 个主体中 322 个已选方并获准进入 B-formal，22 个仍在 Stage A。贵阳四份八板作业上的 B-formal 为 185 个 NPU worker、12 个 CPU worker。本机有 36 个 B-formal CPU worker 运行、1 个排队，另有 88 个已获准的主体尚待全局派发。B-formal 已完成 0 项，匹配对照尚待全体主体的 A3 活动量。[本轮采样与实验端点](evidence/pilot-r3-72h-options-20261129.json)

原贵阳作业 runq 484 和 388 已从各自的已验收检查点迁至 car-4，正式任务指纹、batch、学习率和优化器状态均沿用。484 的剩余时间从约 91 小时降至约 21 小时，388 从约 298 小时降至约 188 小时。时间按迁移前后已完成更新估算。接下来 415、475、387 在原位置运行。未来八小时内，贵阳质量试验释放芯片且目的队列有实际余量时，迁移服务按这个顺序逐项接续。每次先确认上一条接续已经运行。[迁移与恢复](portable-execution.md#正式任务迁移与-72-小时试验)

贵阳正在对 484、387 的 batch 2 与 16 做同曝光量的双种子质量比较。484 在 0.25 Mi 训练 token 处的两个 selection NLL 差值为 +0.724、+0.729。本机 475 在首个 8 Ki 配对上，保留全局 batch 2 并拆成两份的差值为 +0.000003；四芯片全局 batch 4 为 +0.220，双芯片全局 batch 16 为 +0.381。388 的双芯片全局 batch 4 为 +0.212。正式批继续采用原配方。长程质量看贵阳 1 Mi、必要时 2 Mi 和 12 Mi 端点。[质量判据](portable-execution.md#碎片资源上的大-batch-实验)

253 保持 batch 2，由本机 CPU 换至 NPU 的首个 8 Ki 配对为 15.3 → 46.2 token/s，NLL 差值 +0.0023。两个 CPU 种子的 1 Mi 对照已从同配方 A2 结果核验。新增本机 runq 283、284 各补一条 1 Mi NPU 轨迹，接在对应芯片的短测后面。查 `python scripts/status.py --json` 中的 `runtime.b_formal`、`runtime.batch_trials` 和 `runtime.time_to_completion_trials`。[原始记录与交接](portable-execution.md#正式任务迁移与-72-小时试验)
