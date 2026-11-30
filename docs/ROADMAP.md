# R3 当前待办

1. 收齐最后一个主体 timed-k8 的两份原生 A3。四份贵阳作业继续给能解锁下一梯级的原配方对照补位。贵阳 batch 4 的两枚种子在 2 Mi 通过验收后计算 1,032 个暂定关系，提前派发新增对照。本机计算使用 CPU。两枚原生 A3 验收后冻结正式关系、逐项复核，复用同指纹回执，补齐最终对照。T+2、6、9、12 小时的快照保存在校准目录的 `milestones/`。[Stage A 接续](portable-execution.md#贵阳全批分段校准)
2. 核对 timed-k8 两枚种子在 2 Mi 时的原生 CPU、NPU batch 2、NPU batch 4，重点看 selection NLL、活动量及其对选方和匹配的影响。服务会采集完整端点并将各份检查点归档到华东。[接续方法](portable-execution.md#timed-k8-的-a3-后段接续) · [工期表](../.local/modelarts-r3/stage-ab.html)
3. A/B 校准继续比较 388、475、低活动、exchange、快模型及匹配对照。代表模型和双种子分歧较大的配置按计划延长到 2 Mi，比较质量、速度、显存和匹配排序。通过 A 审计的模型可各自开跑正式种子的小 batch 前缀。[配方校准](portable-execution.md#贵阳全批分段校准)
4. 本机独立 m475 分支暂停在四个 rank 的共同检查点，索引在华东私有 OBS 的 `control/local-cpu-only-20261130/verified-pause.json`。贵阳原计划已完成的正式 1 Mi 前缀等待本模型后段配方冻结，再接续到 12 Mi 并与同种子原 B 比较。全名单封存后，为每个主体和去重对照评估 131,072 个留出 token。[分段派发](../scripts/tide_calibration.py) · [封存与留出](../scripts/tide_calibration_finish.py)
