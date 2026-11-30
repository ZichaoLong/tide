# R3 当前待办

1. 收齐 timed-k8 最后一枚原生 CPU A3。与同种子的既有 NPU batch 2、batch 4 比较 2 Mi 处的 selection NLL 和活动量，冻结 344 个主体的正式对照匹配。
2. 收齐 Device 5、7 上长 MoE 对照的两个 A3。按最终清单复用已完成的同指纹结果，若匹配引入新对照，由本机控制器自动接续必要的 A 任务。对照齐备后通过 Stage A 审计并归档报告。[当前交接](STATUS.md) · [工期表](../.local/modelarts-r3/stage-ab.html)
3. A/B 校准、旧 B、后续新 B 和留出评估保持暂停。后续恢复时使用已验收的断点清单。此前 SIGBUS 中止的旧 CPU 基线 `exchange-d128-x_reverse-pool-26a8635043-b-2026112011` 另有第 49,152 步检查点待恢复终评。[切换与接续](portable-execution.md#当前只执行-stage-a) · [异常恢复凭证](evidence/pilot-r3-guiyang-consolidation-20261130.json)
