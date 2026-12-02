# R3 当前待办

1. 本机窗口由账户队列和用户 systemd 继续补位。用 `~/r3-window-v6/window status` 查运行，用 `window review --details` 查单、双、四 rank 的可用测速、失败代次、逐 rank 峰值及局部 NLL。出现新峰值、故障或双种子标准初筛到齐时复核是否调整预约、优先次序或开启 D128 深测。按现场实例组合用 `window review --instances 4 2 1 1` 更新预演。默认按所选任务收尾。[本机校准与目标调整](r3-local-window.md#按校准结果调整目标站安排)
2. 用 `window pack` 生成一次性目标包。带 tar 和校验文件，目标第一次使用该镜像时另行登记。给实际获配的各实例挂同一个可写目录并执行同一条前台命令，任何单卡或多卡实例均可随时加入。现场核验跨主机排他发布、可用 HBM、磁盘配额，在拿到多卡实例时核验同实例多 rank。[迁出与入场](r3-target-window.md)
3. 挂卷用 `--status` 查各实例的进度和等待原因，按当前实例组合和独占读数重估工期。优先推进 D256-X_reverse、D256-K、低活动 K8 与匹配对照。有合适实例后，接续双种子选方、466 个正式终点、全批封存与独立确认。长期只有单卡或双卡时可先导出部分结果，64 个主体保留待测。现场故障按单任务和代次导出，再按原账本重试。[运行与故障取证](r3-target-window.md)
4. 只带回结果 tar 和校验文件，在本机接收端用 `python3 -B ~/r3-window-v6/software/scripts/tide_efs_results.py --check-dir 解包目录 --require-final` 验证 466 条确认和 1,032 条匹配。验收后按保留需求整理目标 EFS、本机窗口和传输副本。[回传与留存](r3-target-window.md)
