# R3 当前待办

1. 收齐 timed-k8 的两份原生 CPU A3，比较同种子的原生、NPU batch 2 和 batch 4 在 2 Mi 处的 selection NLL、活动量和匹配差异。收齐较长 MoE 对照的两次 A3，按最终匹配目录复用同指纹回执，补齐变更对照并完成 Stage A 验收。[Stage A 接续](portable-execution.md#本机-stage-a-npu-接续) · [工期表](../.local/modelarts-r3/stage-ab.html)
2. 本机原生控制器按账户 runq 的空位接续已保存的旧 B。对 `exchange-d128-x_reverse-pool-26a8635043-b-2026112011`，从已校验的第 49,152 步检查点补做此前 SIGBUS 中断的终评，核对评估曝光再更新基线账本。[异常恢复凭证](evidence/pilot-r3-guiyang-consolidation-20261130.json)
3. 在本机继续 A/B 校准，覆盖 388、475、低活动、exchange、快模型及匹配对照。代表模型和双种子分歧较大的配置延长到 2 Mi，比较质量、速度、显存和匹配排序。独立的早期 m475 试验已暂停，其四个 rank 的共同检查点已保存在华东。[分段接续](portable-execution.md#全批迁回本机)
4. 通过 A 审计的主体可各自开跑新 B 正式种子的小 batch 前缀，逐主体冻结后段配方，接续到 12 Mi 并与同种子旧 B 比较。在所有主体和最终去重对照的正式端点验收后，封存名单，每个端点评估 131,072 个留出 token。[逐模型端点与封存](../scripts/tide_calibration_finish.py)
