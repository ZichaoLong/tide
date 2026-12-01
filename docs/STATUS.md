# R3 当前交接

Stage A 已于 2026-12-01 00:39（北京时间）正式通过。344 个 Tide 主体与 122 个去重对照（30 Dense、92 MoE）均有两个 A3 种子终点，共 932 个终点、1,032 条匹配。九份贵阳作业已结束。本机源账本保留 `stage-a-only` 范围。[验收与最终名录](../.local/modelarts-r3/control/campaign/campaign/) · [逐主体报告](reports/r3-stage-a-subjects.html) · [资源口径比较](reports/r3-resource-comparison.html) · [质量复盘](../history/2026-12-01/r3-language-quality-retrospective.md)

| 分支 | 接续起点 |
|---|---|
| 原配方 B | 186/466 个正式 12 Mi 结果，均为 Tide。剩余 158 Tide、30 Dense、92 MoE。126 项有常规同任务断点，另有一项 Exchange CPU 已保存到训练终点 49,152 步、待终评。153 项从原冻结请求启动。 |
| A/B 分段校准 | 最终索引 466 个模型。已导入 137 个已验收端点、28 个模型、31 个绑定和 5 条暂停轨迹。m388 的共同恢复点为 1,441,792 token。 |
| 新配方 B 与独立确认 | 3 个正式种子前缀到 1 Mi。后段配方、完整 12 Mi 与独立确认均为 0。整批封存后每个正式模型进行一次 131,072 token 的确认。 |

共享 EFS 采用 v2 时，以校准、466 项新 B 和独立确认为必做。142 项预计剩余不超过 12 小时的 NPU 原配方可补位，69 项长 NPU 和 69 项 CPU 从派发范围移出。每份作业以相同的 `job.py --run-dir …` 接续。客户机可直接挂卷看进度，使用 `results.py` 导出脱离权重可读的结果包。本机验证样本单独保留，正式进度以目标运行目录为准。原批绝对截止为 2026-12-20 00:48:33（北京时间）。[EFS 运行和回传](r3-efs.md) · [原站点执行记录](portable-execution.md)

去程基础包 `~/Downloads/tide-r3-efs-v1.tar` 共 103,447,971,840 字节，SHA-256 为 `d77d0af8bfdc9fdff0138d5080db1267e9a3bf1fa68a39d65f1c7c3d004b6ed6`。同目录的 `tide-r3-efs-v2-update.tar.gz` 共 58,013,477 字节，SHA-256 为 `65311612bea8546b925c3be55d430288b41414d7e2ebfc2842252fac059c1832`。v2 复用基础包中已逐件核验的 929 个对象。训练镜像位于华东 OBS 的 `east:/tide-learning-lab/images/`。[客户机下载命令](r3-efs.md#取得训练镜像)

独立的 `~/Downloads/tide-r3-checkpoints.py` 适用于已解包的 v1 和 v2。可从客户机统计 EFS 占用、整理成功尝试的工作张量、按故障代次和 rank 导出，并在本机用冻结源码做 CPU 状态检查。[保存策略和操作命令](r3-efs-checkpoints.md)
