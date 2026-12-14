# 当前待办

1. 在原自管慢机安装累计 005，核对 `installed=5 running=5`。比较同一 PID 的累计开工及可开工等待，并从剩余作业确认实际训练 step/tokens。[安装与现场核验](r4-005-start.md)
2. 在挂载机用 `job.py errors --by-reason` 核对当前阻塞，用 `job.py retry` 按原因选组。观察失联代次回收及剩余作业开工后，再按待领数与可用卡决定是否增加作业。
3. 挂载机用 `status --brief` 和故障短码做现场调整；带回累计 `.json.gz` 后，用发行包 `job.py import` 与 `r4_report.py` 核对口径。根据独立端点、同配方配对、强基线、实际局部流量和物理成本判断是否继续至 192/384 Mi。最终封存及本机复核后再回收站内文件。

[现场操作](r4-field.md) · [本批预算、研究表和选择程序](r4-research.md)
