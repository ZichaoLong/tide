# R3 当前待办

1. 在目标站现有 c945 根安装累计包 006。校准和正式 B 继续运行。根据现场的 `job.py --k1`、`--status` 逐步把确认工作交给 006 实例。若旧实例已有确认阻塞，挂卷机执行 `job.py --recover-confirmations`，核对返回的 `skipped` 及 `site_final`。[目标站一页操作卡](r3-c945-site.md)
2. 现场反馈 `entry`、`share`、`handover` 初看可行，待带回 JSON 回执。核对跨作业读回的文件摘要、两个宿主的 `dynamic_claims_supported` 和 `ownership_gate=verified`，以及接管端的 `handover_verified`、`generation=2`、`late_commit_accepted=false` 和第一代保存的摘要。按需复测时使用 `~/Downloads/tide-r3-v6-site-check.tar.gz` 内的 README 和新 token。若只得到 `fixed_shards_only` 且归属检查通过，可在新运行根用固定分片，一片同时一个写者。
3. 目标站完成 465 项后带回 `target-final.tar.gz` 和校验文件。用 006 或更高版本将其与已验收的 `~/Downloads/tide-r3-local-final.tar.gz` 合并，验收 466 条正式轨迹、466 次确认和 1,032 条匹配，查看三条跨站关系的双种子回顾。[结案与留存](r3-split-site.md#目标站完成后带回一次)
