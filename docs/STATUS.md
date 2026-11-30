# R3 已全部迁回本机

2026-11-30 晚，贵阳最后一份作业 `tide-r3-20261129-car-4` 已确认 `Terminated`，释放 8 张物理板、16 颗芯片。21:35 的贵阳平台查询显示账户活动训练作业为 0。原生和分段控制器都已在本机接续，共用账户 runq。21:36 核对了更新控制器前后的全部 53 个在途 worker，其 PID、启动时钟与代次均一致。[迁回凭证](evidence/pilot-r3-local-return-20261130.json) · [运行入口](portable-execution.md#全批迁回本机) · [交互工期表](../.local/modelarts-r3/stage-ab.html)

## Stage A

343/344 个主体已完成正式选方。最后一个主体 timed-k8 的两个原生 A3 使用本机 CPU runq 247、248。11 月 30 日 21:35 按最近 32 步和同种子评估耗时估算，两次 2 Mi 终评约在 21:45 和 23:02 结束。贵阳同种子的 batch 2、batch 4 四个独立端点已完成。暂定匹配覆盖 1,032 个关系，与此前窗口取并集共 123 个去重对照。正式匹配在原生双种子验收后重算。[k8 与对照接续](evidence/pilot-r3-local-stage-a-npu-20261130.json)

新增 MoE 对照 `control-moe-abd6a65b96df9ecd` 已完成 12 项 A1、4 项 A2 和 2 项 A3。本机 runq 413、415 于 21:38 前后均自然结束，各自训练到 2 Mi 并评估 16,384 个 selection token，NLL 分别为 5.33509、5.31178。较长的 `control-moe-2a2280dbdab7d354` 在 Device 5、7 上继续运行（runq 411、408）。21:38 按最近 50 次更新外推，训练约至 12 月 1 日 02:05–02:28，随后进行终评。最终对照清单和 Stage A 验收仍待原生结果。[本机 Stage A 接续](portable-execution.md#本机-stage-a-npu-接续)

## 基线、校准与新 B

迁回时，旧 B 的 7 个 NPU 和 6 个 CPU 任务全部从源作业的最终检查点完成下一次更新，并精确重载本机刚保存的模型和优化器。m388 分段校准在 Device 14（runq 428）从最近共同检查点 1,441,792 token 恢复，云端最后观测到 1,465,344 token，需重算 23,552 token。15 个检查点或日志包共 2,716,656,625 字节，在贵阳 OBS、华东 OBS 及本机私有 SFS 均已校验。华东的 `control/local-retirement-20261130/local-first-updates.json` 留存逐任务凭证。[迁回凭证](evidence/pilot-r3-local-return-20261130.json)

21:38 在本机共有 41 个 CPU 和 10 个 NPU worker 运行。旧 B 基线已准入 343 个主体、完成 186 个。A/B 校准累计验收 137 个端点。新 B 有 3 个正式种子的 1 Mi 前缀，12 Mi 端点和留出评估均为 0。另有一份此前因 SIGBUS 中止的旧 CPU 基线待恢复终评。后续数量和估时用 `python scripts/status.py` 与工期表查看。[待办](ROADMAP.md) · [交互工期表](../.local/modelarts-r3/stage-ab.html)
