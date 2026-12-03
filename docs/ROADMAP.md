# R3 当前待办

1. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
2. 在目标站从华东二 OBS 下载最终包。账户路径为 `east:/tide-learning-lab/handoff/r3-efs-v6/tide-r3-efs-v6-c9456142f2f5.tar`，同目录有同名 `.sha256`。下载人填写目标站账号。核对归档大小和 SHA-256，解至同一可写 EFS 的新根，按手册执行 `--verify-all` 和一次 `--init`。核对卷配额、可用空间和首个实例的实际 Device、HBM、训练与检查点。先有单卡即可开工，首次取得同实例四卡时核对 HCCL 和逐卡峰值，尤其是 D256-X_reverse 64/4 的每卡 62,409 MiB 申请。动态认领通过时，后续实例均使用同一条前台命令加入。[归档摘要](STATUS.md) · [迁出与入场](r3-target-window.md)
3. 挂卷用 `--status` 查各实例的进度和等待原因，按当前实例组合和独占读数重估工期。优先推进 D256-X_reverse、D256-K、低活动 K8 与匹配对照。有合适实例后，接续双种子选方、466 个正式终点、全批封存与独立确认。长期只有单卡或双卡时，可继续等宽实例，也可用 `--max-candidate-ranks` 让已完成双种子比较的模型进入正式阶段。现场故障按单任务和代次导出，再按原账本重试。[运行与故障取证](r3-target-window.md)
4. 只带回结果 tar 和校验文件，在本机接收端用 `python3 -B 解包目录/release/results.py --check-dir 解包目录 --require-final` 验证 466 条确认和 1,032 条匹配。验收后按保留需求整理目标 EFS、本机窗口和传输副本。[回传与留存](r3-target-window.md)
