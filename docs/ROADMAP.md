# R3 当前待办

1. 在四份贵阳正式作业和本机继续 Stage A、B-formal。比较 car-4 新接续的正式任务与旧节点在真实更新间隔下的速度。八小时的定点迁移服务仅处理 415、475、387，有空位时保存原进度并逐项接续。查看 `.local/modelarts-r3/control/relocations/wave-status.json`。[迁移条件](portable-execution.md#正式任务迁移与-72-小时试验)
2. 用贵阳 484、387 的 1 Mi 同种子 NLL 与端到端速度判定是否继续到 2 Mi 或 12 Mi；用本机 388、475 的 8 Ki、32 Ki 双种子对照筛选全局 batch 与芯片组合。保留全局 batch 的加速优先用于关键路径。考察新配方时记录训练量、初始化、学习率日程及 selection 曝光量。[试验判据](portable-execution.md#碎片资源上的大-batch-实验)
3. 核对 253 的两个 1 Mi NPU 端点与已归档 CPU 参考，再评估正式 CPU→NPU 迁移的断点恢复和全程成本。贵阳已另接 12 个未开工的 CPU B-formal，按它们在 car-4、car-2r 上的实际更新速度和并行 NPU 的速度决定后续扩容。[本轮实测](evidence/pilot-r3-72h-options-20261129.json)
4. 全体主体完成 A 选方后，用完整活动量匹配对照、测量容量并进行选方。对照通过自身审计即可进入正式训练。完成 B-formal 后选出 6 个代表主体及匹配对照做 B-repeat，再核对 B-confirmation、华东归档和资源释放。[阶段依赖](portable-execution.md#从-a-逐主体进入-b)
