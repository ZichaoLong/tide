# R3 当前待办

1. 本机窗口由账户队列和用户 systemd 继续补位。用 `~/r3-window-v6/window status` 查运行，用 `window review --details` 查单、双、四 rank 的可用测速、失败代次、逐 rank 峰值及局部 NLL。出现新峰值、故障或双种子标准初筛到齐时复核是否调整预约、优先次序或开启 D128 深测。按现场实例组合用 `window review --instances 4 2 1 1` 更新预演。默认按所选任务收尾。[本机校准与目标调整](r3-local-window.md#按校准结果调整目标站安排)
   新版 D256-X_reverse mixed9 两枚四卡标准窗已通过。继续用普通队列接续两个已让位前缀。现场如需进一步优化补位，可据两次实际保存耗时比较借用者接近自然完成时的等待代价。[四卡恢复和归还](evidence/r3-v6-reception-capacity.json)
2. 本机可交付的已验收快照是 `~/r3-window-v6/exports/tide-r3-efs-v6-3581359af65f.tar` 和同名 `.sha256`。若等本机窗口再收尾，临行执行 `window pack` 将新完成的结果打进独立版本。给目标实际获配的各实例挂同一个可写目录并执行同一条前台命令。现场核验跨主机排他发布、可用 HBM、磁盘配额，在拿到多卡实例时核验同实例多 rank。[迁出与入场](r3-target-window.md)
3. 挂卷用 `--status` 查各实例的进度和等待原因，按当前实例组合和独占读数重估工期。优先推进 D256-X_reverse、D256-K、低活动 K8 与匹配对照。有合适实例后，接续双种子选方、466 个正式终点、全批封存与独立确认。长期只有单卡或双卡时，可继续等宽实例，也可用 `--max-candidate-ranks` 让已完成双种子比较的模型进入正式阶段。现场故障按单任务和代次导出，再按原账本重试。[运行与故障取证](r3-target-window.md)
4. 只带回结果 tar 和校验文件，在本机接收端用 `python3 -B 解包目录/release/results.py --check-dir 解包目录 --require-final` 验证 466 条确认和 1,032 条匹配。验收后按保留需求整理目标 EFS、本机窗口和传输副本。[回传与留存](r3-target-window.md)
