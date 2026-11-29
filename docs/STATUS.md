# R3 贵阳正式队列与全批工期

北京时间 2026-11-30 00:55，四份贵阳八板作业均在运行，平台作业 ID 和各自的 runq 实例均已复核。与补位前快照重叠的 198 个运行任务保持了相同的队列号、PID 和进程启动时钟。按当前 32 块物理板连续占用计算，剩余板时可供约 173.3 小时。当前政策保留这四份分配。[运行实证](evidence/pilot-r3-completion-segmented-20261130.json) · [保留配置](evidence/pilot-r3-guiyang-retention-20261129.json)

344 个主体中，324 个已完成选方并获准进入 B-formal，20 个仍在 Stage A。B-formal 已完成 12 项，173 个 NPU worker 和 117 个 CPU worker 正在运行。CPU 数含本机和贵阳。本机各阶段合计 64 个项目 CPU worker。完整匹配对照须等待全体主体的 A3 活动量，工期表已列出 1,032 个匹配关系，生成对照模型后会去重。B-repeat 的六个主体及其对照按正式端点选取，B-confirmation 对冻结名单中每个正式端点和复跑端点各评估 131,072 个 token。当前完整批次 ETA 待定。[状态入口](../scripts/status.py) · [全量工期](portable-execution.md#分段-batch-与全量工期)

## CPU 正式训练

贵阳同一冻结任务的前 16 个 Adam 更新已与原生产检查点逐步配对。限线程环境在第 2 至 16 个优化器更新达到 59.94 token/s，原记录为 1.54 token/s。两条轨迹的数据流、RNG 和曝光量相同，模型、优化器和内部状态存在浮点差异。两套权重在相同 16,384 个 selection token 上的 NLL 差值为 -8.94e-08。另外的同场三步对照中，原环境在 900 秒内完成两步，其独立终态已归档。[数值与时间对照](evidence/pilot-r3-completion-segmented-20261130.json)

| 贵阳原地接续 | 验证的首步 | 原任务 token/s | 后继实际 token/s | 按后继步速外推剩余训练 |
|---|---:|---:|---:|---:|
| car-2r · runq 83 | 53 → 54 | 2.85 | 176.75 | 19.7 小时 |
| car-4 · runq 77 | 42 → 43 | 2.37 | 113.66 | 30.7 小时 |

表中步速取后继首步至采样时最后一次更新之间的墙钟。每个接续都验证了指定父检查点、第一步重载、进程环境和 runq 身份。新发贵阳四线程 CPU 任务已使用经过测量的设置。其他慢任务按节点逐项转换。本机 runq 306 和 344 也已分别验证来自华东检查点的第一步。[资源预约与接续规则](portable-execution.md#贵阳-cpu-线程与检查点接续)

## 小 batch 前缀与多芯片后段

从 1 Mi 训练 token 的检查点分叉后，再训练 8 Ki，主体 388 两枚种子的 ΔNLL 为 -0.00616、-0.03938，主体 475 为 -0.02691、待配对。ΔNLL 取切换后减原配方。388 使用全局 batch 1 → 4、两芯片，475 使用全局 batch 2 → 4、四芯片。累计 2 Mi 处，475 的匹配稠密对照两枚种子的 ΔNLL 为 +0.00707、+0.00079。主体的 2 Mi 双种子配对和 12 Mi 正式质量仍在验证。388 的一个真实端点已从华东读到另一目录，原生加载验证了 1,056,768 个训练 token 和 8,256 次更新。[分段试验、晋级和恢复](portable-execution.md#分段-batch-与全量工期)

继续运行 `python scripts/status.py --json` 可核对 `runtime.b_formal`、`completion_plan`、`cloud_cpu_thread_restarts` 和 `segmented_batch`。两个控制器由本机 systemd 用户服务在 `background.slice` 接续，四个云端 runq 分别持有在途 worker。[当前待办](ROADMAP.md)
