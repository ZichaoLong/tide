# R3 当前待办

1. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
2. 目标站已解包 `c9456142f2f5` 并修正 EFS 权限。910B1 的首个实际 rank 回报 Embedding 缺少 GatherV2 内核（561103）。导入完整 910B 镜像 r2，使用程序小包 `07`，已有 06 根直接升级，空根首装再取 c945 底包，各实例直接运行 `releases/r3-efs-v6/job.py`，确认 `target-npu` 和 465。由用户手工提交各实例，现场核对授权芯片、逐卡 HBM、首个训练步与检查点。[下载与开跑](r3-target-window.md#完整运行包)
3. 本机 0–3 从现有代次自然接续 D256-X_reverse mixed9。按本机双种子完成条件延长或选方、正式 B、封存和确认；本机接续服务自动导出一份终包。目标站独立推进其余 465 个模型，按实有实例组合预演。两站运行期间无交接步骤。[独立运行](r3-split-site.md)
4. 目标站完成后带回一次 `target-final.tar.gz` 和校验文件，与本机终包用 `--merge-results` 验收 466 条正式轨迹、466 次确认和 1,032 条匹配，查看三条跨站关系的双种子回顾。[结案与留存](r3-split-site.md#目标站完成后带回一次)
