# R3 当前待办

1. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
2. 目标站已解包 `c9456142f2f5`。从 `east:/tide-learning-lab/handoff/r3-efs-v6/` 下载 `tide-r3-910b1-b9f2cc53d356.pyz`，放在同一 EFS 的运行根，将作业入口换成它并保留原 `--run-dir`。核对首个实例的健康卡数、逐卡 HBM、任务认领和首个检查点。首次取得余量足够的同实例四卡时核对 HCCL 和逐卡峰值，尤其是 D256-X_reverse 64/4 的每卡 62,409 MiB 申请。后续实例用同一条前台命令加入。[归档摘要](STATUS.md) · [910B1 启动命令](r3-target-window.md#已解包-c9456142f2f5-的-910b1-作业)
3. 挂卷用 `--status` 查各实例的进度和等待原因，按当前实例组合和独占读数重估工期。优先推进 D256-X_reverse、D256-K、低活动 K8 与匹配对照。有合适实例后，接续双种子选方、466 个正式终点、全批封存与独立确认。长期只有单卡或双卡时，可继续等宽实例，也可用 `--max-candidate-ranks` 让已完成双种子比较的模型进入正式阶段。现场故障按单任务和代次导出，再按原账本重试。[运行与故障取证](r3-target-window.md)
4. 只带回结果 tar 和校验文件，在本机接收端用 `python3 -B 解包目录/release/results.py --check-dir 解包目录 --require-final` 验证 466 条确认和 1,032 条匹配。验收后按保留需求整理目标 EFS、本机窗口和传输副本。[回传与留存](r3-target-window.md)
