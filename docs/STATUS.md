# R3 当前交接

Stage A 已于 2026-12-01 00:39（北京时间）正式通过。344 个 Tide 主体与 122 个去重对照（30 Dense、92 MoE）均有两个 A3 种子终点，共 932 个终点、1,032 条匹配。九份贵阳作业已结束。本机源账本保留 `stage-a-only` 范围。[验收与最终名录](../.local/modelarts-r3/control/campaign/campaign/) · [逐主体报告](reports/r3-stage-a-subjects.html) · [资源口径比较](reports/r3-resource-comparison.html) · [质量复盘](../history/2026-12-01/r3-language-quality-retrospective.md)

| 分支 | 接续起点 |
|---|---|
| 原配方 B | 186/466 个正式 12 Mi 结果，均为 Tide。剩余 158 Tide、30 Dense、92 MoE。126 项有常规同任务断点，另有一项 Exchange CPU 已保存到训练终点 49,152 步、待终评。153 项从原冻结请求启动。 |
| A/B 分段校准 | 最终索引 466 个模型。已导入 137 个已验收端点、28 个模型、31 个绑定和 5 条暂停轨迹。m388 的共同恢复点为 1,441,792 token。 |
| 新配方 B 与独立确认 | 3 个正式种子前缀到 1 Mi。后段配方、完整 12 Mi 与独立确认均为 0。整批封存后每个正式模型进行一次 131,072 token 的确认。 |

新环境首次开跑使用 v5。目标 ModelArts 的独立 NPU 作业共用一个可写 EFS，本机 CPU 从另一份运行目录接入账户 runq。正式链首次认领锁定权重持有地。选方、端点、封存和确认通过可重发的小包交接。两端用 `--status` 查看各自账本，用 `--plan` 更新工期；全批按实验终点收尾。[两站部署与交接](r3-hybrid.md) · [具体任务、工期和实测](reports/r3-hybrid-schedule.md)

本机交付目录为 `~/Downloads/`。`tide-r3-efs-v5-no-checkpoints.tar.gz` 为 249,293,020 字节，SHA-256 为 `7039dcf26f3daa58efee1368055f2e01770c5b5b594722546633a63ccc3f6473`。内附 14 个数据对象、两站初始对象清单、8,886 行任务 CSV/JSON、两种配方情景、统一入口及固定 runq。默认本机需要 14 个对象，目标站共需 500 个对象。历史检查点沿用已有 SHA，可从 `tide-r3-efs-v1.tar` 仅提取缺件。训练镜像在 `east:/tide-learning-lab/images/`；华东 OBS 原有 v4 交付见旧手册。[v5 实物验收](evidence/r3-hybrid-v5-acceptance.json) · [原镜像和 v4 交付](r3-efs.md)

冻结起点有 2,283 项必做就绪及 142 项可选短旧 B，任务清单与实际派发入口逐项核对。初始本机承接 1 条正式链，465 条归目标。134 个单 rank、CPU 来源模型可以审阅是否扩大本机范围。两站同一份新 B 正式或确认结果都尚未产生。本机验证使用开发测量、模拟拓扑和独立测试账本。[任务与归属](r3-hybrid.md#任务与归属) · [后续动作](ROADMAP.md)

按同模型 A3 保存大小给每个 rank 计一份固定端点，“原 batch、只延长代表”和“最大 batch、全部延长”分别新增约 0.46 和 0.80 TiB。另计冻结输入 95.91 GiB、滚动点、失败现场及写盘重叠。149 个真实校准 rank 的大小与该模型 A3 的比值中位数为 1.02，最大为 2.68。挂卷后以 `checkpoints.py usage` 和卷配额核实。[冻结输入、工时与容量估算](evidence/r3-efs-handoff-20261202.json)
