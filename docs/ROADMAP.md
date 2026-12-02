# R3 当前待办

1. 等用户给出开跑通知及八个 Device ID 后，使用 `~/r3-window-v6/window start --devices "$DEVICES"`。从第一组实际回执核对本机目标镜像的可见芯片、HCCL 多 rank、每 rank HBM/RAM、训练速率与 selection。约第 24 小时可按 `window status` 及已完成端点决定是否开启 D128 深测。默认按所选任务收尾，随时可手动暂停。[本机操作](r3-local-window.md)
2. 用 `window pack` 生成一次性目标包。带 tar 和校验文件，目标第一次使用该镜像时另行登记。用目标镜像、同一个可写目录和同一条前台命令部署实际获配的独立作业。核验跨主机排他发布、单实例多 rank、可用 HBM、磁盘配额。[迁出与入场](r3-target-window.md)
3. 在共享卷离线查询实际进度、按独占读数更新资源和工期。优先推进 D256-X_reverse、D256-K、低活动 K8 与匹配对照。现场故障按单任务和代次导出；决定重试时使用原账本。在目标站完成双种子选方、466 个正式终点、全批封存与独立确认。[运行与故障取证](r3-target-window.md)
4. 只带回结果 tar 和校验文件，在本机接收端用 `python3 -B ~/r3-window-v6/software/scripts/tide_efs_results.py --check-dir 解包目录 --require-final` 验证 466 条确认和 1,032 条匹配。验收后按保留需求整理目标 EFS、本机窗口和传输副本。[回传与留存](r3-target-window.md)
