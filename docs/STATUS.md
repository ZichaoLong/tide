# R3 当前交接

Stage A 已于 2026-12-01 00:39（北京时间）正式通过。344 个 Tide 主体与 122 个去重对照（30 Dense、92 MoE）均有两个 A3 种子终点，共 932 个终点、1,032 条匹配。九份贵阳作业已结束。本机源账本保留 `stage-a-only` 范围。[验收与最终名录](../.local/modelarts-r3/control/campaign/campaign/) · [逐主体报告](reports/r3-stage-a-subjects.html) · [资源口径比较](reports/r3-resource-comparison.html) · [质量复盘](../history/2026-12-01/r3-language-quality-retrospective.md)

| 分支 | 接续起点 |
|---|---|
| 原配方 B | 186/466 个正式 12 Mi 结果，均为 Tide。剩余 158 Tide、30 Dense、92 MoE。126 项有常规同任务断点，另有一项 Exchange CPU 已保存到训练终点 49,152 步、待终评。153 项从原冻结请求启动。 |
| A/B 分段校准 | 最终索引 466 个模型。已导入 137 个已验收端点、28 个模型、31 个绑定和 5 条暂停轨迹。m388 的共同恢复点为 1,441,792 token。 |
| 新配方 B 与独立确认 | 3 个正式种子前缀到 1 Mi。后段配方、完整 12 Mi 与独立确认均为 0。整批封存后每个正式模型进行一次 131,072 token 的确认。 |

新环境首次开跑使用 v3，以校准、466 项新 B 和独立确认为必做。142 项预计剩余不超过 12 小时的 NPU 原配方可补位，69 项长 NPU 和 69 项 CPU 从派发范围移出。每份作业以相同的 `job.py --run-dir …` 接续。客户机可直接挂卷看进度，使用 `results.py` 导出脱离权重可读的结果包。本机验证样本单独保留，正式进度以目标运行目录为准。原批绝对截止为 2026-12-20 00:48:33（北京时间）。[EFS 运行和回传](r3-efs.md) · [原站点执行记录](portable-execution.md)

去程使用 `~/Downloads/tide-r3-efs-v1.tar` 和 `tide-r3-efs-v3-update.tar.gz` 及各自校验文件。更新包 73,978,863 字节，SHA-256 为 `4ced305381412e02cedd695f15d03172f7a19ea19dc8df78489b96ffee282d9e`，解包后的发布清单摘要为 `b6c7cd96498e4bc31aad914f6bbf9c97b3c6eb38ebbb512de0139ff62c2d9b3e`。929 个冻结输入已全部回读。镜像位于华东 OBS 的 `east:/tide-learning-lab/images/`。v3 使用新的运行目录，旧版现场进度以各自账本为准。[镜像与解包](r3-efs.md#解包与启动)

冻结起点的 `~/Downloads/tide-r3-efs-v3-tasks.csv` 有 8,886 个唯一任务 ID，2,425 个初始就绪 ID 与派发入口逐项一致。剩 951 个前缀、2,796 个筛查、60～2,796 个延长、466 个正式后段和 466 个确认。现场 `--plan` 可结合实际选方、接受的速度和当前认领更新估算。故障用 `--task ID --retry-blocked GEN` 显式接续已排查的阻塞代次。[任务与工期](r3-efs.md#具体任务与调度) · [带回与复核](r3-efs.md#从-efs-带回结果)

按同模型 A3 保存大小给每个 rank 计一份固定端点，“原 batch、只延长代表”和“最大 batch、全部延长”分别新增约 0.46 和 0.80 TiB。另计冻结输入 95.91 GiB、滚动点、失败现场及写盘重叠。149 个真实校准 rank 的大小与该模型 A3 的比值中位数为 1.02，最大为 2.68。挂卷后以 `checkpoints.py usage` 和卷配额核实。初始无权重结果包实测 5,373,672 字节，已在独立目录复核 186 份原配方结果。目标现场待核对跨宿主机 EFS、实际驱动和多 rank HCCL。[本轮验收与容量估算](evidence/r3-efs-handoff-20261202.json)
