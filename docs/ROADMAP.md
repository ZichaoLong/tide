# R3 当前待办

1. 推进剩余 4 个主体和 122 个暂定对照的 A1 至 A3。收齐 344 个主体的活动量后冻结 1,032 个最终关系，按任务指纹复用已完成的对照结果，对新增对照补齐原生选方。T+2、6、9、12 小时的自动快照记录逐主体尾项、对照各梯级、排队与实际端点。超过目标时间的尾项接续到验收。[Stage A 与 B 交接](portable-execution.md#贵阳全批分段校准)
2. 核对两枚开发种子的同父短程配对，优先查看 388、475、低活动、exchange、快模型及其匹配对照。475 四芯片的修复复跑在 car-2r 的 runq 595–598 运行，须核对该代次四个 rank 的检查点和终态。代表和有争议的配置继续至累计 2 Mi，记录 NLL、耗时、HBM 和主体与对照排序。[工期表](../.local/modelarts-r3/stage-ab.html) · [首轮故障证据](evidence/pilot-r3-guiyang-calibration-20261130.json)
3. car-4 的 runq 407 正从正式种子的 963,072-token 检查点跑完前 1 Mi。各模型通过 A 审计后依次开跑，后段配方冻结后接续至 12 Mi。将已到达的同种子原 B 作为基线，逐项比较 selection NLL。全名单封存后运行每个主体及去重对照的 131,072-token confirmation，并核对华东端点归档。[分段派发](../scripts/tide_calibration.py) · [封存与留出](../scripts/tide_calibration_finish.py)
