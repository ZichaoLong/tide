# R3 v5 超过 240 小时的后段

## 两项正式后段

冻结清单按实际申请工时 `expected_seconds > 240 * 3600` 筛出六行。每个模型有三个互斥配方，最终各训练一个正式种子。后段从 1 Mi 到 12 Mi，还要训练 11,534,336 个 token，终点用 16,384 个 selection token 评估。两个模型的权重都归目标站。这里的工时从后段开工起算，排队、开发选方和全批封存后的独立确认另计。

| 模型 | 默认后段 | 全局 batch / 同实例 rank 数 | 估时依据 |
|---|---:|---|---|
| `multiscale_timed-d256-k-mixed9-fa94f99487` | 385.21 小时 | 1/1、4/2、16/4 | A3 单 NPU 两种子各跑 1,048,576 个 token，中位 8.32 token/s |
| `low-activity-multiscale_timed-mixed-n16-d128-k8-c75f97de35` | 318.92 小时 | 2/1、4/2、16/4 | A3 四线程 CPU 两种子各跑 1,048,576 个 token，中位 10.05 token/s |

缺少新站同配方计时时，初始表对三个候选采用同一参考速度。按“剩余训练 token ÷ 训练速度 + 终评 token ÷ 评估速度”计算，两个模型要压到 240 小时内，分别需持续达到 13.361 和 13.356 token/s。下一条新 B 是 `multiscale_timed-d256-x_reverse-mixed9-e7d7132220`，预计 231.99 小时。原预测的 422.18 小时包含开发筛查、延长、正式后段和确认。

## 已经测过的 NPU 配方

**D256-K。** 旧贵阳作业对同一模型、两个开发种子、相同的 131,072 个新增训练 token 做过配对。每行的两次评估均使用 16,384 个 selection token，NLL 越低越好。

| 种子 | 1/1 速度 | 4/2 速度 | 1/1 NLL | 4/2 NLL | 按 4/2 速度推算后段 |
|---|---:|---:|---:|---:|---:|
| 2026112001 | 13.11 | 17.27 | 5.41601 | 5.36061 | 185.75 小时 |
| 2026112002 | 11.25 | 39.67 | 5.43360 | 5.36146 | 80.97 小时 |

速度单位为 token/s。第一种子的 4/2 分母含 4,474 秒重试，第二种子无重试。历史实例和共载条件也有差异。4/2 在两个种子都较快、NLL 都较低，值得优先在目标站复测。沿用初始 A3 终评速率，1/1 两个端点对应约 245～285 小时。

**低活动 K8。** 旧贵阳两条开发轨迹从成熟 CPU 权重接入 NPU，到达 2,097,152 token。原 batch 2 单卡实测 26.03、15.10 token/s，对应约 123～212 小时。batch 4 单卡分别为 19.14、27.22 token/s，两个种子的 NLL 分别改善 0.0535、0.0726，只有一个种子更快。

本机还跑过正式候选同形的 **batch 4 / 两卡**。两个种子在切换边界后分别跑了 90,112、86,016 个训练 token，全组为 48.87、47.64 token/s，若能持续则后段约 66～67 小时。四个 rank 的队列回执均为人工停止，两条轨迹均缺该终点的开发评估。另一次固定 8,192 个训练 token 的单种子测试中，batch 8 / 两卡达 53.59 token/s，batch 8 / 单卡发生 OOM。两模型均缺同配方 16/4 的双种子端点。[K8 开发配对](../evidence/pilot-r3-k8-a3-handoff-20261130.json) · [本机同片和跨片容量](../evidence/pilot-r3-k8-chip-comparison-20261130.json)

## 新 CPU 短测

本机账户 runq 450、451 分别测 D256-K 与 K8，固定原 batch、同一开发种子与输入。D256-K 从一次更新后的 128 token 初态开始，K8 恢复已验摘要的 1,893,376 token 原生 CPU 断点。每个模型在两个不重叠 NUMA 节点中的一个运行，分别申请最多 16 线程和 32 GiB RAM。按 4、8、16、16、8、4 线程各跑独立进程，每个窗训练四步，再进行一次小型 selection 评估。四线程第一窗为数值参考，其他窗口逐项检查输入、损失、梯度、参数、优化器、模型跨步传递的内部状态和 NLL。沿用原短测的绝对容差 0.00001、相对容差 0.0001。

| 模型 | 4 线程 | 8 线程 | 16 线程 | 与四线程参考的复核 |
|---|---:|---:|---:|---|
| D256-K，batch 1 | 10.31 | 13.87 | 16.55 | 四线程重复完全一致，两个八线程窗均通过。两个十六线程窗的内部状态超差 |
| K8，batch 2 | 13.70 | 21.59 | 28.02 | 四线程自身的重复、两次八线程和两次十六线程均出现内部状态超差 |

数值为两次训练速度的中位数，单位 token/s。D256-K 八线程比四线程快 35%，若从头到尾维持此速度，后段约 231 小时，比 240 小时门槛仅快约 4%。短窗只有 512 个训练 token，现有的目标站父权重来自 NPU。K8 每窗训练 1,024 个 token，四线程重复时内部状态最大绝对差为 0.00179，宽线程最大为 0.00453。输入相同，参数、梯度、优化器、各步标量与 NLL 均在容差内，12 个计时窗全部跑完。K8 的差异在相同线程数下已经出现，单凭这组数据无法归因于加线程，也不能用 28.02 token/s 签发正式 CPU 移交。其两条百万 token 的旧 CPU 长窗分别为 9.91、10.19 token/s。[逐窗数值、队列峰值、历史端点和模拟明细](../evidence/r3-v5-tail-calibration-20261202.json)

复测可在仓库使用 `scripts/measure_r3_cpu.py --release REL --objects OBJECTS --work NEW_DIR --output NEW_JSON --model MODEL`。指定成熟 CPU 初态时加 `--parent FILE --parent-sha256 DIGEST`。本次的 REL 为 `~/r3-v5/releases/r3-efs-v5`，OBJECTS 为 `~/r3-v5/objects/sha256`。正式账户队列的 `runq --json show 450`、`runq --json show 451` 保留实际 CPU 亲和设置、解释器、命令及资源回执。[测量入口](../../scripts/measure_r3_cpu.py)

## 对整批完工的影响

从同一份 8,886 行初表重放。默认 1 个本机正式模型、8 芯片实例、目标短任务可共享。只换两个模型的正式后段，再按所选配方给确认分配资源。开发工作、其他 464 个模型、双种子门禁和默认派发顺序均按原表计算。下表单位为天，终点为全批确认齐备。

| 条件情景 | 16 芯片 | 32 芯片 | 64 芯片 |
|---|---:|---:|---:|
| 冻结初始估时 | 50.58 | 25.26 | 17.59 |
| D256-K 选 4/2 并达到 17.27 token/s，K8 保持 2/1 并达到 15.10 token/s | 50.14 | 25.09 | 12.62 |
| D256-K 同上，K8 选 4/2 并达到 47.64 token/s | 50.06 | 24.98 | 12.54 |

64 芯片情景可提前约五天，16 芯片约提前半天。前者原本有约 7,724 个空闲芯片小时，主要出现在批尾。16 芯片基线只有约 128 个空闲芯片小时，大部分时间已经用满。情景采用较慢种子的速度，K8 双卡情景还依赖本机短窗速度能在目标站持续。现场的选方、延长、再试与可用芯片数都可能改变结果。在仓库用 `python3 -B scripts/replay_r3_tail_scenarios.py ~/r3-v5` 可从初始包和逐窗证据复算。[完整排程假设](r3-hybrid-schedule.md) · [重放入口](../../scripts/replay_r3_tail_scenarios.py)

## 下一次测什么

1. 目标站开工即有 D256-K 两个开发种子的 1 Mi 父权重可用于筛查。把其 1/1、4/2 及匹配对照排到前面。K8 需先并行得到两个目标站的 1 Mi 开发前缀，再对 2/1 和 4/2 做同源比较。本机正式的 Settle 也需目标站的选方回执，其两个开发前缀各约 0.62 小时，六个初筛各约 0.08 小时。早些做完并把回执带回，本机即可接续。
2. 如果晚些启用本机 NPU，先用同实例两颗逻辑芯片、成熟开发权重，为每个模型测原 batch 单卡和 batch 4 双卡。每个种子、配方先固定 8,192 个训练 token 和相同的 16,384 个评估 token，记录整组墙钟、重试、HBM、共载和 NLL。可以把第一次占用限在 90 分钟，到时带回完成的窗口。已有更充分双卡证据时，四颗芯片优先补 16/4 的缺口。短测用于决定正式筛查的优先顺序。
3. K8 的 v5 默认预约按 2/1、4/2、16/4 分别为每芯片 10、10、12 GiB。既有 4/2 四个 rank 的 runq 实际峰值为 18.20～18.75 GiB。16/4 每 rank 四行，同局部 batch 的 8/2 旧试验实测每芯片约 34～35 GiB。初次现场校准建议对 K8 的前缀、筛查、延长和后段按这三种形状分别申请 **24、24、48 GiB/芯片**，观察到更高峰值时再更新。可先从现场 `--show-policy` 导出完整配置，合并到 `sites.target-npu.hbm_mib_by_task`，通过 `--set-policy` 对下一次认领生效。采用现场更高的已有预约时保留该值。
4. 目标站以 131,072 个新增训练 token 的同站独占双种子筛查、必要的延长和对照排名确定配方，正式训练延续至 12 Mi。若两个种子都更快且质量满足冻结规则，就能用实测值重算 `--plan`。想先看开发指标时，可在每个筛查端点读 selection NLL。全批 466 个正式终点封存后进行独立确认。[派发、看进度与跨站送回执](../r3-hybrid.md)

本机已只读回验四个开发父权重的 SHA-256。D256-K 两个 1 Mi 父权重均在 `~/Downloads/tide-r3-efs-v1.tar`，可按证据中的成员名只取所需对象。K8 两个成熟父权重在本仓 `.local/r3-k8-handoff-20261130/local-full/<种子>/parent.pt`，分别到 1,893,376、1,859,072 个 token。本机晚些测试可以直接从这些权重开始。

若选择采用 K8 的初测预约，可在目标站挂卷客户机从已经初始化的目标账本导出当前配置。以下命令使用本报告附带的证据 JSON，逐项合并 18 个训练任务的预约，并保留已设置的更高值。写出的两个 JSON 可先用 `diff -u` 复核。

```bash
evidence=docs/evidence/r3-v5-tail-calibration-20261202.json
python3 -B "$job" --run-dir "$run" --show-policy > before-k8.json
python3 - "$evidence" before-k8.json > with-k8.json <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
with open(sys.argv[2]) as f:
    policy = json.load(f)
site = policy["sites"]["target-npu"]
model = data["models"]["k8"]["model"]
floor = site.get("hbm_mib_by_model", {}).get(model, 0)
requests = site.setdefault("hbm_mib_by_task", {})
for task, amount in data["suggested_k8_hbm_mib_by_task"].items():
    requests[task] = max(floor, requests.get(task, 0), amount)
print(json.dumps(policy, indent=2))
PY
diff -u before-k8.json with-k8.json
```

应用这份配置用 `python3 -B "$job" --run-dir "$run" --set-policy with-k8.json`。在目标站查看当前派发偏好用 `--strategy`。热调时可以用 `--strategy finish --prefer-model` 后接模型 ID，原有偏好与补位开关在同一条命令中一并指定。

## 超过 240 小时的旧 B

原始 `hours` 列还保留下列八项的历史预算。它们的 `expected_seconds` 都为零，此轮不会派发。

| 模型 | 历史剩余小时 |
|---|---:|
| `multiscale_timed-d256-x_reverse-mixed9-e7d7132220` | 373.06 |
| `multiscale_timed-d256-s-mixed9-b15cc248ef` | 360.71 |
| `low-activity-multiscale_timed-mixed-n16-d128-k8-c75f97de35` | 354.46 |
| `multiscale_timed-d256-k-mixed9-fa94f99487` | 350.84 |
| `low-activity-multiscale_timed-singleton-n16-d128-k8-ae40078b73` | 316.20 |
| `low-activity-multiscale_timed-mixed-n16-d128-k4-ae78164f7a` | 273.26 |
| `multiscale_timed-d64-s-mixed9-9be2af0261` | 255.98 |
| `low-activity-multiscale_timed-singleton-n16-d128-k1-bf730d9c03` | 240.50 |
