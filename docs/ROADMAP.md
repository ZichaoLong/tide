# R3 当前待办

1. 四份贵阳正式作业与本机继续 Stage A 和已准入的 B-formal。用全体 344 个主体的工期表检查长尾，对照数量确定后按去重模型重新核算。贵阳 CPU 原地接续、本机 CPU 迁入以及 415、475、387 的定点 NPU 迁移分别保留原进度和接续回执。[全量工期与分段试验](portable-execution.md#分段-batch-与全量工期) · [CPU 接续](portable-execution.md#贵阳-cpu-线程与检查点接续)
2. 核对 388、475 在 1 Mi 检查点切换 batch 后的两种子 2 Mi 配对及各自的稠密对照，以实际多 rank 完工时间选择至多一个 12 Mi 验证。对齐正式原端点和附近模型排名，再据实测将可推广的配方映射到其他长时主体及匹配对照。贵阳 484、387 从零起跑的大 batch 学习曲线继续独立比较。[分段判据](portable-execution.md#分段-batch-与全量工期) · [从零起跑的试验](portable-execution.md#碎片资源上的大-batch-实验)
3. 核对 253 的两个 1 Mi NPU 端点与归档 CPU 参考，评估同 batch 的跨后端恢复和整段成本。比较滚动接续前后同任务的现场速度，工期表分别保留旧环境、新环境和本机的证据。[跨后端试验](evidence/pilot-r3-72h-options-20261129.json) · [本轮实证](evidence/pilot-r3-completion-segmented-20261130.json)
4. 全体主体完成 A 选方后，用完整活动量匹配对照、测量容量并进行选方。对照通过自身审计即可进入正式训练。完成 B-formal 后选出 6 个代表主体及匹配对照做 B-repeat，再核对 B-confirmation、华东归档和资源释放。[阶段依赖](portable-execution.md#从-a-逐主体进入-b)
