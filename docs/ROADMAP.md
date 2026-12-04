# R3 当前待办

1. 在目标站现有 c945 根安装累计包 004，按操作卡登记 K1 的 `32/4` OOM 复核。核对命令输出中各代次的证据和选方状态。已认领的第三代按原会话自然运行，新增实例使用原启动命令接续。现场若提示证据缺失，可从同一行定位所需的故障回执。[目标站一页操作卡](r3-c945-site.md)
2. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
3. 本机 0–3 从现有代次自然接续 D256-X_reverse mixed9。按本机双种子完成条件延长或选方、正式 B、封存和确认；本机接续服务自动导出一份终包。目标站独立推进其余 465 个模型，按实有实例组合预演。两站运行期间无交接步骤。[独立运行](r3-split-site.md)
4. 目标站完成后带回一次 `target-final.tar.gz` 和校验文件，与本机终包用 `--merge-results` 验收 466 条正式轨迹、466 次确认和 1,032 条匹配，查看三条跨站关系的双种子回顾。[结案与留存](r3-split-site.md#目标站完成后带回一次)
