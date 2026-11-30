# R3 当前待办

1. 四份贵阳正式作业与本机继续 Stage A 和已准入的 B-formal。用全体 344 个主体的工期表检查长尾，对照数量确定后按去重模型重新核算。贵阳 CPU 原地接续、本机 CPU 迁入以及 415、475、387 的定点 NPU 迁移分别保留原进度和接续回执。[全量工期与分段试验](portable-execution.md#分段-batch-与全量工期) · [CPU 接续](portable-execution.md#贵阳-cpu-线程与检查点接续)
2. 收齐 475 的 12 Mi 分段试验和对应原配方正式端点，比较 NLL、附近主体排名及实际墙钟。388 的稠密对照已超过短程质量界线。贵阳 484、387 从零起跑的大 batch 学习曲线继续独立比较。生产加速范围在审阅交互工期表后决定。[分段判据](portable-execution.md#分段-batch-与全量工期) · [从零起跑的试验](portable-execution.md#碎片资源上的大-batch-实验)
3. 核对 253 的两个 1 Mi NPU 端点与归档 CPU 参考，评估同 batch 的跨后端恢复和整段成本。比较滚动接续前后同任务的现场速度，工期表分别保留旧环境、新环境和本机的证据。[跨后端试验](evidence/pilot-r3-72h-options-20261129.json) · [本轮实证](evidence/pilot-r3-completion-segmented-20261130.json)
4. 继续用 car-2r 和 car-4 的空芯片推进 24 个暂定对照到 A1。全体主体完成 A 选方后冻结完整对照关系，复用命中的原生 A 结果，完成对照选方并逐项准入 B。全部 B-formal 完成后核对逐正式端点 B-confirmation、华东归档和资源释放。[交互工期表](../.local/modelarts-r3/stage-ab.html) · [阶段依赖](portable-execution.md#从-a-逐主体进入-b)
