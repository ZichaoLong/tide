# R3 当前待办

1. 让本机账户 runq 和已就绪的贵阳作业继续运行 A 与 B。每个新选方的主体单独审计，通过后生成 B-formal。用 `python scripts/status.py --json` 查 `runtime.b_formal.queues` 的真实排队和运行数、`waiting_hbm` 的待测形状以及 `review` 中需要补证的主体。[状态与运行入口](portable-execution.md#从-a-逐主体进入-b)
2. 控制器已接入 `pool-robot` 的原作业 1 和 `pool-car` 的 car-3。car-2、car-4 在 `pool-car` 等待整节点，获配后自动接单。优先派未认领的长任务，在剩余 HBM 上补位。跨节点改派等旧端提供从未开工的证明，已经运行的任务继续在原处执行。按实况复查物理卡时和截止前能完成的工作。[平台登记与分工](portable-execution.md#贵阳-r3-正式续跑)
3. 全体主体完成 A 选方后，按完整活动量匹配对照、测量容量并进行对照选方。每个对照通过自身审计即进入正式训练。完整 B-formal 结果用于选出 6 个代表主体及其匹配对照进行 B-repeat，随后执行 B-confirmation。[原生阶段控制器](../pilotlab/cloud_campaign3.py)
4. 到达单节点交接窗口时，验证原尝试终态、检查点和剩余评估预约，在可用节点继续。终验按每个正式与复跑终态核对确认评估、华东归档、已释放的节点和实际物理卡时。[接续与归档](portable-execution.md#本机-cpu-交接)
