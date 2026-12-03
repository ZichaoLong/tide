# R3 当前待办

1. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
2. 目标站已解包 `c9456142f2f5`。将本次华东二交付的 `tide-r3-split-*.pyz` 放在 EFS 运行根，按约定命名为 `r3-split.pyz`。执行 `--init`、确认一条本机归属后，各实例用更新入口启动。核对首个实例的健康芯片、逐卡 HBM、任务认领和首个检查点。[双站操作](r3-split-site.md)
3. 在本机 0–3 取得 D256-X_reverse mixed9 三种配方的双种子计时，达到选方条件后递交回执。目标站独立推进其余 465 个模型，按实有实例组合预演。用 `--status --task` 查具体等待或报错，用原发布 `checkpoints.py` 取回选定的故障代次。[回执与后续阶段](r3-split-site.md) · [取证](r3-efs-checkpoints.md)
4. 交换所选配方、正式端点、全批封存与本机确认回执。目标站导出结果 tar 和校验文件，接收端用随包 `field.pyz --results --check-dir … --require-final` 复核 466 次确认和 1,032 条匹配。[回传与留存](r3-split-site.md)
