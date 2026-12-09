# 在本机和 ModelArts 接续冻结的 R3 任务

项目负责冻结原始任务、源码、数据、科学门禁和检查点。账户工具 `maflow` 记录执行地点、作业、尝试编号、区域制品和资源回收情况。两者使用同一个任务 ID 及原始 `task.json` 字节的 SHA-256。

## 全批迁回本机

2026-11-30 晚，最后一份贵阳作业 `car-4` 已终止。此前已在本机运行的 Stage A 与旧 B 继续训练。该作业最后的 7 个 NPU 和 6 个 CPU 基线从各自最终检查点接续，m388 分段校准从最近完整的共同检查点接续。三地按 SHA-256 核对了 15 个对象。逐任务的来源、步数、设备和首步回执见[迁回凭证](../../../docs/evidence/pilot-r3-local-return-20261130.json)。

本机原生控制器 `tide-r3-guiyang-controller-20261128.service` 和分段控制器 `tide-r3-calibration-20261130.service` 读取生产摘要和主机名绑定的 `control/local-execution.json`。前者受理 Stage A 与旧 B 基线，后者受理校准、新 B 和留出评估。两者都在本机账户 runq 提交，worker 独立运行。自动补位读取 runq 当前的卡数、CPU、线程和主存限额，按实际设备活动及剩余 HBM 选卡。本轮迁回时超出自动目标的在途任务各自运行至终点。新检查点按摘要归档华东。旧 k8、m475 独立试验仍按各自的暂停记录接续。[原生控制器](../scripts/tide_cloud_controller.py) · [分段任务本机入口](../scripts/tide_calibration_local.py)

运行 `python scripts/status.py --json`，查看 `runtime.execution_site`、`local_cpu`、`local_npu`、`b_formal` 和 `calibration.new_b_formal`。本机原生 NPU 数见 `local_npu.counts.running`，分段 NPU 数见 `local_npu.calibration_running`。用 `runq --json show ID` 核实某个 worker 的设备与 PID，用 `maflow job list --target guiyang --type train --state active --json` 独立查询账户在贵阳仍活动的训练作业。[交互工期表](../../../.local/modelarts-r3/stage-ab.html)

### 当前只执行 Stage A

`control/execution-scope.json` 将本次派发范围绑定到冻结生产清单，华东同路径留存副本。当前 `stage` 为 `a`，原生控制器只为 Stage A 认领和提交任务，包括最终匹配新增的对照。对已有设备指定的长 A3，保留其原位置；其他 A 任务可在账户自动卡数目标内，从本机所有健康芯片按实际余量和利用率选卡。校准控制器在此范围内退出。原生控制器核对通过的 `stage-a-report.json` 已归档后正常退出。旧 B 的容量测量即使标记为 `preflight` 也随旧 B 暂停。[阶段选择实现](../scripts/tide_cloud_controller.py) · [暂停与设备凭证](../../../docs/evidence/pilot-r3-stage-a-only-20261130.json)

设置本轮派发范围用 `.venv-pilot-r3/bin/python -B scripts/tide_cloud_allocation.py --control .local/modelarts-r3/control --execution-stage a`。该命令控制后续认领。在途原生任务的检查点退出由项目单独请求，分段任务按已核验的共同 rank 检查点暂停。恢复全批时，将同一命令的参数改为 `--execution-stage all`，然后运行 `bash scripts/tide_cloud_service.sh` 和 `bash scripts/tide_segmented_service.sh .local/r3-calibration-20261130 --cloud`。后一个参数选择本轮全批分段控制器，执行地点由本机交接配置决定。[派发范围与归档](../scripts/tide_cloud_allocation.py)

## 贵阳 R3 正式续跑

贵阳正式作业各自申请单机，每张物理板有两颗逻辑芯片。每份作业用 `python3 -B -u tide_cloud_node.py serve` 启动自己的 runq。统一项目 ID 为 `tide-learning-lab-c1dd49b83311`。11 月 28 日的初始清单还记录了原路径别名 `tide-learning-lab-eb9313f37e43`。换池时保留了运行时限、镜像、runq 和冻结输入。原 car-2 在首次开工前退队，同规格的 car-2r 已获配。[初始登记](../../../docs/evidence/pilot-r3-guiyang-production-20261128.json) · [换池回执](../../../docs/evidence/pilot-r3-pool-car-20261129.json) · [碎片申请与获配证据](../../../docs/evidence/pilot-r3-batch-fragments-20261129.json)

| 贵阳作业 | 逻辑资源池 | 物理板 | 平台 ID | 获配后最长运行时间 | 11 月 30 日缩容后 |
|---|---|---:|---|---:|---|
| tide-r3-20261128-1 | pool-robot | 8 | `c4a30523-cc7d-42c6-9b60-0ef3f4143ccc` | 365 小时 | 已退（Terminated） |
| tide-r3-20261129-car-2r | pool-car | 8 | `7dea0b69-5b3a-4905-8258-01aa50beedc6` | 365 小时 | 已退（Terminated） |
| tide-r3-20261129-car-3 | pool-car | 8 | `7101089e-a940-405a-903e-b5b54d21a151` | 181 小时 | 已退（Terminated） |
| tide-r3-20261129-car-4 | pool-car | 8 | `894f37bd-7513-4023-877b-299ab6a5ebb2` | 181 小时 | 已退（Terminated） |

四板正式申请 car-half1（`ef41a752-07d6-4467-b149-b26a669484b4`）曾排第 2。旧节点的 32 项待派 NPU 任务已由两个新节点接收，余下未认领的 101 项均需 CPU，正式节点仍有 6 颗芯片可用。这份申请在首次启动前退出，后方的一板质量试验随后升至第 2。[排队记录](../../../docs/evidence/pilot-r3-batch-fragments-20261129.json)

`python scripts/status.py` 显示平台采样时间、主体选方、B 正式训练授权、本机 CPU 和各节点队列。正式预算按每份作业实际获配的物理板数乘以运行时间累计。用 `runq --json status` 查本机，用 `maflow job show guiyang/平台ID --json` 重新采样作业，用 `maflow job queue status guiyang/作业名 --json` 查已就绪的节点队列。

2237 在贵阳 NPU 从第 1,312 步前进到 1,313 步，2907 在贵阳 CPU 从第 1,770 步前进到 1,771 步。两项均通过旧末态验证、有限更新、保存与模型及优化器重载。第一次完整验收的是 2733 的 NPU 容量测量，控制器已读回原始结果、更新记录和健康指标，贵阳与华东已分别校验其 21,904,367 字节的检查点。后继批次沿用各任务的种子、后端、配方、累计曝光和逐主体评估预约。[双后端真实恢复](../../../docs/evidence/pilot-r3-guiyang-first-updates-20261128.json) · [首次完整结果与跨区回传](../../../docs/evidence/pilot-r3-guiyang-first-result-20261128.json)

客户端的用户服务为 `tide-r3-guiyang-controller-20261128.service`。控制器按任务 SHA 和尝试号在华东预约一次，并行发布已预约尝试的描述符和运行计划。它验证节点的 SSH、挂载及 runq 身份，将任务送入该节点的私有 SFS 队列。仅 OBS 可达的节点使用作业内置扫描器。每次尝试固定入口和任务键。挂载尚未显示的输入可用该文件专属的短时 GET 在节点取回，核对完整 SHA-256 与长度后进入私有缓存。队列终态的原始产物可恢复迟到的项目回执。提交控制器修订后运行 `bash scripts/tide_cloud_service.sh`，在途 worker 继续由其原贵阳作业或本机账户 runq 管理。[服务入口](../scripts/tide_cloud_service.sh) · [队列派发](../scripts/tide_cloud_submit.py) · [回执恢复](../scripts/tide_cloud_relay.py)

控制器按阶段交错提供 A 依赖和 B 正式训练，结合历史耗时、HBM 预约和已分配工作量选择节点。每个节点最多预排约一轮逻辑芯片宽度的 NPU 任务。节点内 runq 为长时或大 HBM 任务保留开工机会，其他任务按剩余容量补位。CPU 配方在本机账户 runq 执行，贵阳主机线程供 NPU worker 使用。[派发优先级](../scripts/tide_cloud_dispatch.py) · [跨节点分工](../scripts/tide_cloud_controller.py)

新增节点就绪后自动领取未分配任务。如果全局没有适合的未分配任务，控制器也可从旧节点取回尚在排队的任务。旧 runq 在同一写事务内核对任务键、队列 ID、代次和原命令，并确认没有开始记录、进程或尝试目录。如果原节点已开始启动，当前 worker 继续执行。只有原节点的终态和 SFS 证据均确认从未启动，控制器才在新节点登记下一次尝试并沿用原评估预约。[改派事务](../scripts/tide_cloud_submit.py) · [原节点证据](../scripts/tide_cloud_relay.py)

**此前的作业合并。** 11 月 30 日第一次缩容时保留了 `pool-car` 的 `car-4`，云端原生队列、配方校准和新 B 当时共用该作业的 runq。Stage A 优先使用 8 颗芯片，已占用的 A 芯片计入其中。两枚长 MoE A3 各预约 61,952 MiB。训练进程以原生回执和检查点移交，未启动请求以原 runq 的取消回执和 SFS 检查确认零曝光。保留节点可以从同一私有 SFS 读取退作业的输出。正式结果仍由原项目校验器逐份验收。三份退作业的证据在华东批次前缀下的 `control/consolidation/<作业名>-release.json`，未开工凭证在 `withdrawals/<作业名>/`，异常恢复凭证在 `failed-attempts/`。作业 ID 和生产摘要均须与 `control/allocation-consolidation.json` 核对。[本轮移交记录](../../../docs/evidence/pilot-r3-guiyang-consolidation-20261130.json) · [回收判定](../scripts/tide_cloud_controller.py)

保留清单绑定本批生产清单摘要、作业名和平台 ID。控制器每轮读取华东 `control/allocation-retention.json`。`python scripts/status.py --json` 的 `runtime.allocation_retention` 给出来源、最近一次回读是否成功及实际匹配的作业。读取失败时继续派发，在重新核实配置前暂缓主动释放。更新名单可运行 `.venv-pilot-r3/bin/python scripts/tide_cloud_allocation.py --control .local/modelarts-r3/control --retain-only 平台ID1 平台ID2`，列出本次要保留的全部 ID。用户明确解除全部保留时，同一命令使用 `--clear-retention`。配置在下轮生效。在 `maflow job queue status` 中，`mode=project` 的项目经自己的控制器向节点 runq 提交，`accepting` 描述 maflow 的公共追加入口。[保留配置入口](../scripts/tide_cloud_allocation.py) · [项目热派发](../scripts/tide_cloud_submit.py)

控制器每轮读取作业登记。用 `maflow job pools --target guiyang` 查看父池逐主机空闲芯片数，用 `maflow job show guiyang/平台ID --json` 核对逻辑池和获配结果。贵阳 `pool-car` 已登记一、二、四、八板规格。追加时核对预览、平台实际规格与分配芯片数。需要新增四板正式作业时，将 `R3_NEW_JOB` 设为以 `tide-r3-` 开头的新作业名。新节点已有少量 worker 时也可取回其他节点上从未开工的任务，按各节点的逻辑芯片数均衡分配。[追加登记入口](../scripts/tide_cloud_allocation.py)

```bash
r3_maflow_dir=$(dirname "$(realpath "$(command -v maflow)")")
.venv-pilot-r3/bin/python -B scripts/tide_cloud_allocation.py \
  --control .local/modelarts-r3/control \
  --runq-manifest "$r3_maflow_dir/vendor/runq/release.json" \
  --spec r3-board4-car --boards 4 --add "${R3_NEW_JOB:?请设置新作业名}"
```

华东权威前缀为 `east:/tide-learning-lab/production/r3-20261128/`。`control/rollout.json` 保存两份初始作业，追加作业各自在 `allocations/作业名/registration.json` 绑定平台 ID、平台清单和生产输入摘要。`control/status.json` 给出最近观察，`control/state.json` 记录已预约与已收的尝试。`dispatch/` 保存原任务字节和有序的断点历史，`attempts/` 保存原始结果、运行时计划和逐项产物凭证。热输入经 OMS 进入贵阳，每个节点按摘要取用。贵阳产出的待续检查点在区域内读取正文复核，再由 OMS 回传华东。本机的新检查点直接在华东读回校验。`science/current.json` 标识最近一次原生选方、评估报告和门禁快照。新客户端可以先取以下轻量文件。

```bash
maflow fs cp east:/tide-learning-lab/production/r3-20261128/control/rollout.json ./rollout.json --verify sha256
maflow fs cp east:/tide-learning-lab/production/r3-20261128/control/status.json ./tide-status.json --verify sha256
maflow fs cp east:/tide-learning-lab/production/r3-20261128/science/current.json ./tide-science.json --verify sha256
```

恢复已追加的登记时，先恢复同一批初始 `payload/production.json` 和尝试账本，在恢复目录运行下列命令。接续本次缩容时，把华东批次的 `control/allocation-consolidation.json` 恢复到本机控制目录的 `consolidation/plan.json`，从华东 `control/consolidation/` 同名恢复三份退作业回执及其 `withdrawals/`、`failed-attempts/` 凭证。控制器会核对原批、作业 ID 和逐项摘要。[登记验证](../scripts/tide_cloud_allocation.py)

```bash
R3_CONTROL=.local/modelarts-r3/control
for job in tide-r3-20261129-3 tide-r3-20261129-4 \
           tide-r3-20261129-car-2 tide-r3-20261129-car-2r tide-r3-20261129-car-3 \
           tide-r3-20261129-car-4 tide-r3-20261129-car-half1; do
  src="east:/tide-learning-lab/production/r3-20261128/allocations/$job"
  dst="$R3_CONTROL/allocations/$job"
  mkdir -p "$dst/payload"
  for receipt in submitted.json runtime-allocation.json; do
    maflow fs cp "$src/$receipt" "$dst/$receipt" --verify sha256 || exit 1
  done
  maflow fs cp "$src/production.json" "$dst/payload/production.json" --verify sha256 || exit 1
  maflow fs cp "$src/registration.json" "$dst/registration.part" --verify sha256 || exit 1
  mv "$dst/registration.part" "$dst/registration.json"
done
```

### 碎片资源上的大 batch 实验

`python scripts/status.py --json` 的 `runtime.batch_trials` 包含独立实验的采样时间、平台与 runq 状态、逐形状速度与峰值 HBM、逐种子质量判定。484、387、475 分别对应 d64 group5、d128 reverse mixed9、d256 mixed9。单芯片短测沿用正式 worker。多芯片短测先用同一批数据核对 logits、梯度、参数更新与每个 rank 的私有状态恢复，再计 5 个热训练步。完整训练的速度判据包含 worker 内的验证和存盘耗时。[试验记录](../../../docs/evidence/pilot-r3-batch-fragments-20261129.json)

单芯片候选先与 batch 2 按两个种子各训练 1 Mi token，每个终点评估相同的 16,384 个 selection token。两种子的候选 NLL 增量均不超过 0.02 nat/token，且各自达到 48.545 token/s，才提交一份 12 Mi token 的验证。两种子差值均在 0.08 内的边界结果可在相同 batch 和种子的断点继续到 2 Mi。12 Mi 使用原正式种子 2026112011，从初始化开始。较慢的对照可复用本批次已授权的对应 B-formal 全程结果。首个全长比较通过后，另一主体也通过自身双种子短程比较时，自动提交该主体的大 batch 新轨迹并与其原 B-formal 对照。每条实验轨迹有独立身份。[判据和派发](../scripts/tide_batch_trials_controller.py)

本机试验控制目录是 `.local/r3-fragment-20261129`。权威归档位于 `east:/tide-learning-lab/production/r3-20261128/batch-trials/20261129-fragments/`。其中 `inputs/manifest.json` 绑定计划、启动器、轻量发行包和本机数值结果，`r3-frag-20261129-dev2/dispatch-state.json` 保存认领、提交和回执。在另一客户端接手时先停旧的试验客户端，将 `inputs/controller-plan-with-project.json` 恢复为这个控制目录的 `controller-plan.json`，并恢复 `inputs/native-prepared-v2/study.json` 与同目录的 `tide_batch_trial.py`，按本机位置填写计划的 `production_control`。运行 `bash scripts/tide_batch_trials_service.sh .local/r3-fragment-20261129` 即可从华东账本接续。正式作业仍由自己的 runq 调度。[试验服务入口](../scripts/tide_batch_trials_service.sh)

### 正式任务迁移与 72 小时试验

每条 B-formal 有 12 Mi 个训练 token。从零起步要在 72 小时内达到终点，端到端平均至少要有 48.55 token/s。从检查点接续时按剩余 token 计算，并计入验证、保存和等待。旧作业的 runq 编号只在该作业内有效，迁移前后用正式任务的 SHA-256 和前序检查点核对身份。[实测与样本口径](../../../docs/evidence/pilot-r3-72h-options-20261129.json)

`tide_cpu_handoff.py --control 控制目录 --relocate-to 目标作业 --hbm-mib 预约 --attempt 原尝试键` 可重复指定尝试。命令核对目的作业的空闲芯片，把意图写入华东，向指定的训练 worker 请求保存。原生控制器验收检查点、原配方和累计训练进度后，创建同一正式任务的下一次尝试。贵阳新增 CPU 派发使用 `control/fresh-cloud-cpu.json` 中列出的正式任务与平台作业 ID，原 CPU 接续任务继续使用既有认领。[定点迁移](../scripts/tide_cpu_handoff.py) · [正式队列与 CPU 分配](../scripts/tide_cloud_controller.py)

`runtime.batch_trials` 提供贵阳 1 Mi、2 Mi 和 12 Mi 判定。借用正式节点的四个 1 Mi 候选与两个小作业上的四个基线共享试验账本。借用范围按作业 ID、实验键、空闲芯片和截止时间绑定。正式节点由正式控制器结束。另查 `python scripts/status.py --json` 的 `runtime.time_to_completion_trials`，读取本机 388、475 的逐种子逐 rank 端点及 253、415 的原生 worker 对照。此处的 8 Ki 和 32 Ki 结果用于筛选形状。每个 DDP 端点核对各 rank 的权重摘要，比较两种配方时还核对初始化、学习率日程及训练窗口多重集。共享芯片上的并发 HCCL 作业使用独立的 `HCCL_NPU_SOCKET_PORT_RANGE`，根信息服务使用独立的 `HCCL_HOST_SOCKET_PORT_RANGE`。本次本机证据归档在华东 `time-to-completion/20261129/{initial,final}.json`，相对于本批次前缀。[本机对照读取](../../../scripts/tide_72h_pilots.py)

253 的两个 1 Mi NPU 验证沿用正式模型的 batch 2、12 Mi 学习率日程和两个已有 A2 种子。原 A2 的任务、结果与初始化摘要已归档为 CPU 参考。本机 runq 283、284 完成后，各自向华东 `time-to-completion/20261129/backend-253/` 发布结果、检查点和配对回执；`runtime.time_to_completion_trials.backend_1mi` 给出逐种子差值。正式作业中后续三项迁移的限时分配表在 `control/checkpoint-wave-20261129.json`，本机进度在 `.local/modelarts-r3/control/relocations/wave-status.json`。[有限迁移队列](../scripts/tide_checkpoint_wave.py)

### 贵阳全批分段校准

本批于北京时间 2026-11-30 12:44 开始，完整 A 目标为 12-01 00:44。A 继续使用原生双种子选方与活动量测量。根据已完成的 340 个主体提前计算了 1,020 个暂定匹配关系，car-4 先接续这 122 个去重对照及随后由 timed-k8 暂定匹配新增的一个 MoE 对照，余项已迁回本机，覆盖容量、初始化、A1、A2 和 A3。对照 A3 可提前于短 A1 派发，保留主体和长时高显存任务的优先级。暂定选方写入 `provisional-selections/`。全部 344 个主体到齐后重新全局匹配，复用同指纹的任务和检查点，验收最终去重对照及三类共 1,032 个关系。T+2、6、9、12 小时的自动检查存于校准目录的 `milestones/`，12 小时后继续推进尾项。[原生阶段推进](../../../pilotlab/cloud_campaign3.py) · [运行证据](../../../docs/evidence/pilot-r3-guiyang-calibration-20261130.json)

贵阳校准使用两枚开发种子 2026112001、2026112002。每枚种子的原 batch 和候选均从该种子的同一个 1 Mi 检查点分叉，保留 Adam 状态、token 学习率和文档顺序。先增加 131,072 个训练 token，评估相同的 16,384 个 selection token。代表模型和短程质量有争议的配置延长到累计 2 Mi。配对核对父检查点、模型、种子、文档顺序、数据 RNG 和曝光量。NLL 差值取切换后减原配方。自动选择要求两枚种子均加快，最差 NLL 增量在该主体原 batch 两枚种子的 NLL 跨度内。0.02 nat/token 保留作读数参考。两枚种子在同一组配置下持续出现匹配排名互换时，后段冻结会考虑该证据。报告保留后来到达的比较和排序。[冻结输入与判据](../../../scripts/tide_calibration_plan.py) · [排名与封存](../scripts/tide_calibration_finish.py)

每份贵阳作业的 runq 统一核算原生 A、在途基线与分段任务的线程、主存和每颗芯片的 HBM。runq 报告计算结束后，原生控制器即可用空位派发下一项。原任务的身份和科学预算保留至结果验收，归档期间可继续补位。缩容前的 Stage A 容量目标为 32 颗芯片。缩容后的 car-4 共有 16 颗芯片，Stage A 的目标为 8 颗，校准和 B 根据已有 A 的占用及实时资源余量补位。看板分别显示已推进训练的 rank 数和实际占用的去重芯片数。小单路任务优先选能容纳它的较小余量。多路任务须在同一作业中找到不同物理板，每颗芯片扣除实占和未用预约后均须容纳该 rank。runq 已将等待任务预约到一颗芯片时，同板另一颗可独立派发。整板预约覆盖该板两颗芯片。[分段调度](../scripts/tide_calibration.py)

队列中整组尚未开工且其他作业有余量时，可原子撤回并迁移。已开工的完整团队继续训练，未能组齐的尝试单独记账。主 rank 评估期间，同伴在 SFS 等待该代次的完成标记，随后一同进入 HCCL 同步。每个端点均核对全部 rank、检查点和对应 runq 终态。某个候选反复失败时，优先采纳可完成配对的配置，或沿用通过 A 审计的原 batch。[训练与同步](../../../scripts/tide_segmented_worker.py) · [端点验收](../../../scripts/tide_calibration_node.py)

通过 A 审计的模型可先运行正式种子 2026112011 的小 batch 前 1 Mi。已有同种子检查点距切换点至多 131,072 token 时，可用一个校准空位优先跑完前缀。后段配方逐主体冻结，再训练 11 Mi。完成的原 B 提供同种子、同 selection 窗口的基线。全部主体及最终去重对照的新正式端点到齐后封存名单，独立核对 12 Mi 数据流、权重和因果性，每个端点评估 131,072 个 confirmation token。B-repeat 已取消。研究账本在 `.local/r3-calibration-20261130/`。贵阳 OBS 保存各 rank 按 SHA 寻址的检查点，OMS 传至华东。华东的 `segmented/20261130/` 保存模型请求、运行版本、端点回执和确认名单。[端点归档与留出评估](../../../scripts/tide_calibration_products.py)

查看运行状态用 `python scripts/status.py --json`，交互页面的「分段校准与新 B」提供逐模型的新旧预计工期、配对读数、匹配排序和各尝试的实际配置。重新安装本轮校准控制器使用 `bash scripts/tide_segmented_service.sh .local/r3-calibration-20261130 --cloud`，原生控制器使用 `bash scripts/tide_cloud_service.sh`。两个命令从当前提交安装独立快照，已有云 rank 持有自己的输入和可执行版本。[交互工期表](../../../.local/modelarts-r3/stage-ab.html)

### timed-k8 的 A3 后段接续

本机 runq 247、248 继续用原配方完成 A3。两枚种子的独立分支分别从原生第 7,124、7,006 步的检查点恢复。加载时核对模型、Adam、模型私有状态、文档流、主机 RNG、步数和 token 数。贵阳 NPU 按原种子初始化设备 RNG。到下一个完整文档边界，CPU 与 NPU 各按 batch 2 跑 32 步，NPU 的另一条分支按 batch 4 跑 16 步。三者各增加相同的 8,192 个训练 token，在原配方相同的 16,384 个 selection token 上测 NLL。独立重放从父检查点到各端点的训练文档及数据 RNG，同时核对原生 CPU 同步数窗口的学习率、重置位置、损失和梯度范数。活动量取最后一次更新，batch 2 和 4 分别取 256 和 512 个 token。[训练分支](../scripts/tide_a3_handoff.py) · [比较与接续](../scripts/tide_a3_handoff_study.py)

独立控制器在两个种子的同曝光短测到齐后，对每个候选分别比较原生 CPU 剩余时间和 NPU 从短端点到 2 Mi 的用时。两地都计入实测终点评估用时，NPU 另计提交开工及每三分钟存盘的开销。预计可在 12 月 1 日 00:44 前提早完成的分支继续计算。两种 batch 的结果和原生 CPU 最终端点分别保留，生产选方使用原生 A 回执。两地检查点按 SHA 归档，小型结果在 `east:/tide-learning-lab/production/r3-20261128/stage-a-handoffs/k8-20261130/`。最终比较或 01:14 截止后，独立控制器退出。

两枚贵阳 batch 4 长程在原 runq 作业内提高 HBM 预约，预约随任务退出释放。客户端核对每枚种子的 runq 完成回执、2,097,152 token 终点、文档顺序和数据 RNG、selection 评估、检查点 SHA-256 与贵阳对象回读，再按末次更新的实际 token 数加权汇总活动量。该汇总与另外 343 个主体的原生 A3 活动量一起进入同一套全局结构匹配。查 `.local/r3-k8-handoff-20261130/projection/status.json` 可见双端点等待、暂定匹配或原生复核状态。[端点核验与匹配](../scripts/tide_a3_projection.py)

原生队列读取独立的 `campaign/campaign/early-control-k8.json`。两个端点到齐后，122 个早期对照之外新增的结构，可以从容量、初始化、A1 接续到 A3。相同请求沿用其训练指纹。原生主体先完成时，直接按正式目录派发。当原生 CPU 两枚结果和正式匹配目录都到齐，`projection/native-comparison.json` 记录全部关系的逐项差异、对照增减以及两枚种子的 NLL 和活动量。[原生派发](../../../pilotlab/cloud_campaign3.py) · [对照回执调度](../scripts/tide_cloud_controller.py)

本机两个较晚切换的 k8 独立分支已停止，0/2 到达 2 Mi。它们的原始 CPU 检查点、切换边界和队列回执已封存。此前的单芯片、双芯片短测保留作性能和质量比较。贵阳的暂定匹配与本机原生 CPU 结果继续由 `bash scripts/tide_a3_handoff_service.sh` 从原账本接续。

旧 m475 和 k8 独立试验读取 `.local/modelarts-r3/control/local-placement.json`。本轮原生生产与全批分段校准读取上文的 `local-execution.json`。华东私有 OBS 的 `control/local-cpu-only-20261130/verified-pause.json` 记录 m475 在 2,228,224 token 的四份检查点及本机 A3 分支的两个切换边界。已完成的核绑定测量继续见本机运行记录。[本机调度与检查点](../scripts/tide_segmented_study.py)

贵阳的原配方对照 A2、A3 可从区域私有 OBS 直接取已核验的父检查点。通过 SSH 给节点提交前按冻结描述符核对 SHA-256 和大小，节点从缓存、挂载或签名的区域对象读取并校验内容。仅通过作业挂载接单的节点仍使用作业目录内的副本。[贵阳原生派发](../scripts/tide_cloud_controller.py) · [节点取件](../scripts/tide_cloud_submit.py)

保留原 CPU 配方时，可在在途进程上试验 NUMA 核绑定。`scripts/tide_cpu_affinity.py report <目录>` 读取实际训练速率，`restore <目录> --jobs ID` 按原 TID 和启动时钟恢复核集合。原始集合在修改前写入 `plan.json`。本轮的 `cpu-placement`、`b-cpu-placement` 和 `b-numa-placement` 分别记录两枚 A3、两个最长原 B，以及五个内存与计算线程原先分处不同 NUMA 节点的原 B。观察器按绑定前后各 16 次更新比较，实测速率提高至少 2% 时保留，其他情况自动恢复。[CPU 放置与逐项复核](../scripts/tide_cpu_affinity.py)

本机独立测速使用种子 2026112001 的同一 CPU 检查点和本机 PyTorch 2.12 栈。单芯片在同一份 runq 预约内顺序测 batch 2、4、8。双芯片试验在两个空位获配后测全局 batch 8、每芯片 4。各配置重放到共同文档边界 1,826,816，再训练 8,192 token，评估相同的 16,384 个 selection token。训练计时包括同步和最后一步的采样，报告还保存分配器峰值和设备进程抽样。用 `python scripts/tide_a3_chip_trial.py report .local/r3-k8-handoff-20261130` 查看。试验的冻结计划、队列号、进程观测和每种 batch 的回执分别在 `same-chip/`、`two-chip/`，归档索引为 `chip-archive.json`。[试验入口](../scripts/tide_a3_chip_trial.py)

工期表「概览」按作业显示整板与芯片空闲数，「分段校准与新 B」显示 k8 各分支的阶段、速度、显存、NLL 和活动量。运行 `python scripts/status.py --json` 查看 `runtime.stage_a_k8_handoff`，最近的派发或归档问题见 `.local/r3-k8-handoff-20261130/controller.json`。在本机用 `systemctl --user stop tide-r3-k8-a3-20261130.service` 暂停这个观察器和后续派发，已开工的 runq 任务继续至各自端点。用 `bash scripts/tide_a3_handoff_service.sh` 从同一账本接续。[交互工期表](../../../.local/modelarts-r3/stage-ab.html)

### 分段 batch 与全量工期

用 `python scripts/status.py --json` 查 `runtime.segmented_batch` 和 `runtime.completion_plan`。逐任务表在 `.local/modelarts-r3/control/completion-plan.json`，本机原生控制器每 10 分钟重新采集。表中有 270 个主线主体、74 个早期主体，以及每个主体的总参数稠密、活跃参数稠密、联合 MoE 三个对照关系。全局名单生成后按模型 ID 去重。本批已取消 B-repeat。全部正式端点完成后冻结确认名单，每个正式端点评估 131,072 个 confirmation token。尚未确定的依赖在表中保留条件，逐任务的预计运行、排队和预计结束时间分别记为小时。[工期表生成器](../scripts/tide_completion_plan.py)

本机可直接打开[交互工期表](../../../.local/modelarts-r3/stage-ab.html)。在「任务明细」点任务看本段起点、预算、已完成 token 和每次尝试。点模型看各梯级的总曝光，在「配置测速」可按场地、全局 batch、逻辑芯片数、CPU 线程筛选实测。阶段增量、累计端点、训练段、尝试墙钟及短测窗口分别记账。接续重读同一检查点时只计该轨迹到达的曝光。尚无速度记录的格显示「—」，运行中尚无步记录的曝光取已知下界。条件任务随原生请求冻结而替换。工期试算只更新打开的页面。[HTML 生成器](../../../scripts/render_r3_schedule.py)

本机手动生成用 `python -B scripts/render_r3_schedule.py`。控制器随工期表更新，将同一份离线 HTML 上传华东私有 OBS。另一个配置好 maflow 的客户端可下载后直接用浏览器打开。

```sh
maflow fs cp east:/tide-learning-lab/production/r3-20261128/reports/stage-ab.html ./stage-ab.html
```

首次补位取 339 个已选主体的真实 A3 活动量，使用正式匹配器生成暂定清单，选取匹配关系数最多的 24 个去重对照。两份指定作业按现场进程表、可用显存及在途预约提供空芯片，执行原生容量、初始化和 A1。全体 344 个主体的活动量到齐后冻结正式清单，命中相同任务 SHA 的检查点和回执可直接接续。暂定关系和最终关系分别保留。[补位清单](../../../scripts/prepare_tide_control_fill.py) · [原生阶段推进](../../../pilotlab/cloud_campaign3.py)

工期优先使用同一尝试的连续优化器记录，含相邻步间实际发生的验证与存盘。缺少实时步速时使用同模型 A3、原请求估时或当前 A 形状，逐项登记来源。核算贵阳 CPU 时还按当地与本机同 batch 实测的速度比校正。调度模拟固定当时的各站点并发宽度。转移情景让原任务工作到目标槽位可用，传输时间尚待实测。完整对照清单或某项依赖待定时，整批工期留空。单条剩余时长和条件情景均有自己的采样时间。[跨站步速](../scripts/tide_hybrid_forecast.py)

本机控制器先给 NPU 分配线程和主存，再按贵阳节点 runq 的 CPU 名额、线程和 RAM 给待派 CPU 任务分配地点。账户本机有线程和主存余量时，可把已经排队的 A 依赖和经核准迁入的 CPU 尝试按原 ID 定向到 CPU。运行中的 NPU、待开工的 NPU 请求、已定向的 CPU 都计入预约。当前批四份保留作业持续接单。慢云 CPU 与本机有同模型、同 batch 数据且实测窗口超过 10 分钟时，控制器比较两地预计完工时间。当前配方剩余超过 72 小时、迁移收益达到两倍并至少节省 24 小时，本机预期半小时内有空位或实有可定向资源，才对单个已保存检查点的源进程请求保存退出。控制器取得终态和已在华东核验的检查点后提交后继，验证本机第一步后才办理下一项。单一尝试账本记录源、目的地与预算。[生产派发](../scripts/tide_cloud_controller.py) · [本机放行](../scripts/tide_local_cpu.py)

11 月 29 日本机分段试验从两枚种子各自原配方的 1 Mi token 检查点分叉。388 从全局 batch 1 切到 4，用两颗芯片。475 从 2 切到 4，用四颗芯片。切换选在完整文档流重置处，保留权重、Adam 状态和按 token 计的学习率。增大 batch 后，每次更新处理的 token 增加，同曝光量的优化器步数相应减少。两主体的稠密总参数对照由同一匹配器产生，各自沿用主体的学习率、原 batch 和种子。原方案的 2 Mi 端点来自本批已经审计过的 A3。短端点在切换后增加 8 Ki 训练 token，用 4,096 个 selection token 评估。2 Mi 和 12 Mi 端点各用 16,384 个。每对核对父摘要、有序训练文档与数据 RNG。[冻结试验](../scripts/prepare_tide_segmented.py) · [分段训练](../../../scripts/tide_segmented_worker.py)

11 月 29 日本机试验的正式验证设一个代表名额。主体和对应对照的两枚种子在 2 Mi 的 NLL 增量须各自不超过 0.02 nat/token。按 runq 首个 rank 开工至最后一个 rank 退出估算切换后 11 Mi 的耗时，优先选择两枚种子均在 72 小时内的主体。对略超目标的主体，冻结的补充判据要求两枚种子均不超过 96 小时，比已观察到的较快原配方至少快 1.5 倍且节省 24 小时，并能在研究截止前完成剩余前缀和正式后段。12 Mi 比较等待同正式种子的原生产结果，逐项核验初始化、数据、曝光、selection 窗口和终态权重，标注明显接近或互换的排名。计时从有检查点的切换点起，新种子从零开工还需计入小 batch 前缀。通过研究判据的配方保留独立结果，正式训练版本由批次显式冻结。[晋级与配对](../scripts/tide_segmented_study.py) · [12 Mi 审核](../scripts/tide_segmented_formal.py)

服务 `tide-r3-segmented-20261129.service` 使用 `.local/r3-segmented-20261129/plan.json` 的绝对截止。恢复本机调度用 `bash scripts/tide_segmented_service.sh .local/r3-segmented-20261129`，贵阳控制器用 `bash scripts/tide_cloud_service.sh`。两者从维护分支当前提交安装控制器快照，运行中的训练使用自己的冻结源码。华东归档保存研究输入、每个已完成端点的所有 rank 检查点、选择读数和队列计时。将已封存端点读到新的空目录可运行下列命令。研究中的 12 Mi 验证和生产 B 的原始记录可独立到达，贵阳控制器持续对齐两者。[恢复程序](../scripts/tide_segmented_archive.py)

```bash
.venv-pilot-r3/bin/python scripts/tide_segmented_archive.py \
  --plan 8272e436df5a120f2a856a5c784273bf136e153a198664b33bc9274fb6437afd \
  --restore m388-s2026112001-short --to /path/to/new-directory
```

### 贵阳 CPU 线程与检查点接续

正式 CPU worker 每项申请 4 个主机线程。项目先用同一冻结任务比较平台继承环境与 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0`。再从原种子回放已归档的 16 次 Adam 更新，逐步核对损失、梯度范数，逐项核对模型、优化器、内部状态、数据流、RNG 和曝光量。模型或优化器摘要不同时，原始差异保留在华东。独立的有限精度试验使用训练前冻结的阈值，对两套权重在同一环境各测 16,384 个相同的 selection token，要求 NLL 绝对差不超过 0.001、权重相对 L2 差不超过 1e−5、权重最大绝对差不超过 1e−4，逐步损失和梯度范数差均不超过 1e−5，且流、RNG、步数和 token 计数一致。该试验比较 4,096 个训练 token 处的端点。[比较和归档程序](../scripts/tide_cpu_thread_probe.py)

控制器验证华东的试验结果、生产回执与原始步日志，才会给新建的贵阳四线程 CPU 尝试绑定环境和证据摘要。旧作业通过原节点 runq 的 SSH 入口接收新参数。原地切换优先处理按实际步速预测还需 72 小时以上、并且已经写出检查点的训练任务。每个节点一次只向一条训练进程发保存信号，先收齐其原生终态，再接续同一个任务指纹。发布回执时给继任任务留一个自动 CPU 名额。若名额已被占用，就实时核对主机 RAM、线程及所有已排队的 CPU/NPU 预约，对该继任队列号单独定向派发。后继首步重新加载，控制器再从训练进程本身核对 runq ID、环境和至少三个更新间隔的实际速度。若速度改善低于 1.5 倍，该节点保留同模型、同 batch 的在途轨迹供复核，其他形状继续逐项比较。工期表按实际线程环境分别统计步速。[原地接续](../scripts/tide_cpu_rollout.py) · [派发参数](../scripts/tide_cloud_submit.py)

当前批次的选择与结果可从 `python scripts/status.py --json` 的 `runtime.cloud_cpu_thread_trial`、`cloud_cpu_thread_policy` 和 `cloud_cpu_thread_restarts` 查看。各次改动均保留原训练 batch 与种子。初次迁回本机的任务另用 `cpu_performance_handoffs` 记录，按源端终态、华东检查点和本机真实首步逐项接续。[实验与生产实证](../../../docs/evidence/pilot-r3-completion-segmented-20261130.json)

### 从 A 逐主体进入 B

Stage A 包含原 270 个主体、74 个早期主体及匹配对照。4 个沿用旧选方的主体保留原证据身份。一个主体选定配方后，控制器立即核对其冻结来源、初始化、A1→A2→A3 的真实父子断点、固定种子、活动量及有限验证结果。通过的主体各有一份 `model-admissions/主体ID/formal.json`，绑定审计报告、清单和正式任务摘要。每项 B-formal 以新种子 `2026112011` 从头训练 12 Mi token。存在证据问题的主体出现在 `b_formal.review`，取得可验证证据后会重审。NPU 使用同来源、同形状的实测峰值，缺测项出现在 `waiting_hbm`，单独安排短测。准备测量沿用 48 物理卡时和 64 Mi token 的累计上限。[逐主体发放授权](../../../pilotlab/cloud_campaign3.py) · [审计依据](../../../pilotlab/gate3.py)

本轮贵阳 NPU 和本机 CPU 使用同一份评估账本。A 阶段按配置累计选方与重试的预约，上限为 1,048,576 个评估 token。B 阶段按已授权的任务和种子单独预约，数据与观测点由冻结配方决定。

| 每条 B 轨迹 | 预约的评估工作 | 计划 token |
|---|---|---:|
| B-formal | 起点、11 个中间点、终点各 16,384，另含因果检查 32 | 213,024 |
| B-confirmation | 每个入选终态的确认集 131,072，两次选参集观测各 256，另含因果检查 32 | 131,616 |

交接时沿用同一任务的未用预约；有终态证据的重试按实际已评估量和剩余固定观测点计算新增预约。超出原计划的重试开销单列。可用 `python scripts/status.py --json` 查看 `runtime.evaluation_budget` 中 A 的累计预约、B 各阶段已预约的任务数、token 和重试开销。单项实际评分量见原生结果的 `evaluation` 字段。[派发记账](../scripts/tide_cloud_dispatch.py) · [断点后的剩余评估量](../../../pilotlab/runtime_migration3.py)

只有一台获配时，这台就能接续 A 和 B。剩余工期和卡时预测写入 `forecast.json` 供调整优先级。已经消耗的评估 token、实际物理卡时、单节点租期与绝对截止继续记账。云端物理卡时耗尽时，本机 CPU 可以在全批实际截止前继续运行。完整匹配对照要用全体主体的 A3 活动量。正式训练结果齐备后直接冻结名单，对每个主体及去重对照的正式终态做 B-confirmation。[完整比较和后续阶段](../../../pilotlab/cloud_campaign3.py)

活动检查点按经过 180 秒后的下一个完整更新保存，长步会拉长实际间隔。首步验证、阶段结束及请求保存退出各有独立保存点。活动文件留在执行地点，终态检查点和结果按摘要归档。迁回后的抽样中，周期保存附近的步间额外停顿中位数为 NPU 约 0.25 秒、CPU 约 0.16 秒，按观测训练时间加权约占 0.24% 和 0.40%。本次又从活动或已归档的检查点代次核对了 118 个 NPU 和 120 个本机 CPU 样本，步间停顿中位数分别为 0.44 秒和 0.24 秒。该口径包含相邻步间的其余工作。[保存与重载入口](../../../pilotlab/worker3.py) · [上线记录](../../../docs/evidence/pilot-r3-rolling-formal-20261129.json)

## 本机 Stage A NPU 接续

11 月 30 日晚，剩余原生 Stage A 转到本机账户 runq。华东批次的 `control/stage-a-local-npu.json` 将任务、芯片和资源量绑定到本机主机名及冻结批次。本机控制目录内的同名文件由控制器热读。两枚长 MoE 各用一个指定 Device，其他 A 的 NPU 任务从已登记的芯片中按实际 HBM、AICore 和 AICPU 选择。原生 A 的 CPU 请求也交给本机，timed-k8 双种子继续在原 CPU 进程中计算。同日晚些时候，B 基线、容量测量和分段校准也迁回本机。[全批迁回本机](#全批迁回本机)

迁移以原生产者的保存退出回执为准，核对正式任务指纹、检查点文件和状态摘要、累计步数及 token。每个任务由原有认领账本生成下一次尝试。账户 runq 固定物理芯片，训练进程使用逻辑 `npu:0`，按原 batch、优化器和数据游标继续，首步保存后在全新模型和优化器中重载。结果记录实际运行时、物理芯片、runq ID 和父检查点。本机优先读取已校验的私有缓存或已归档的华东对象，尚在贵阳的检查点可按同一摘要直读。本机输出经原项目验收并归档华东。查看 `python scripts/status.py --json` 的 `runtime.local_stage_a_npu` 和 `runq --json show ID`。[本机提交与验收](../scripts/tide_local_cpu.py) · [跨地点恢复](../../../pilotlab/runtime_migration3.py)

## 本机 CPU 交接

本次活动标记在华东的 `control/cpu-handoff.json`。本机控制器持有唯一的任务 SHA 与尝试账本，原迁回清单的 CPU 请求交给本机账户 runq，这次交接后，本轮的 CPU 和 NPU 请求均由本机按实测预约派发。候选仍使用冻结任务中的设备类型、种子、线程数和科学预算。本机每项 CPU 作业申请 4 个线程和自己的主存，设置 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=1`。本机输出通过项目验收、上传华东并复核正文后，控制器回收活动检查点。[本机提交与验收](../scripts/tide_local_cpu.py) · [两地交接验收](../../../docs/evidence/pilot-r3-local-cpu-handoff-20261128.json)

| 云端 CPU 的实际进度 | 本机如何开工 |
|---|---|
| 排队，尚未开工 | 核对节点终态、进程记录和工作目录，从原阶段起点派发，沿用原预约。 |
| 已开始初评，原任务从零开始，优化器更新为零 | 核对信号终态，登记已经读过的评估 token。本机直接使用原种子和配方从第 0 步开工，可跳过检查点回传。 |
| 已训练，获准回退且华东已有原断点或阶段父端点 | 核对原端点 SHA，记录放弃的贵阳训练量及已经发生的评估，只把预约的未用部分带到本机。 |
| 已训练，需要贵阳的新进度 | 保存原生结果和检查点，经 OMS 回传华东，核对摘要后恢复同一优化器、随机状态和数据游标。 |

每项迁移等到旧尝试有可核验终态，再登记同一任务的新尝试。第一次本机更新会校验父摘要、步数、有限损失和梯度，再在新的模型和优化器中重载。4 个零更新 A1 在直接从种子开工的约定生效前已完成回传，现有尝试继续使用各自已验证的检查点。要检查具体尝试，按 `control/state.json` 中的 `local_runq_id` 运行 `runq --json show ID`。运行中的任务需要暂停时，核对训练子进程和本次尝试的输出目录，向该子进程请求保存退出，让外层队列完成收讫。[云端定向交接](../scripts/tide_cpu_handoff.py) · [回退与评估记账](../scripts/tide_cloud_results.py)

用 `.venv-pilot-r3/bin/python -B scripts/tide_hybrid_forecast.py` 只读采样两地的生产步速。它比较同一 CPU 任务在两个地点的相同步数，并给出每个在跑形状按当前速度训练 12 Mi token 的条件估算。单任务训练时间之外，完整完工时间还含排队、阶段依赖、选方、评估、归档及后续对照。`python scripts/status.py --json` 的 `allocation_handoffs` 给出单作业时限、绝对截止及剩余卡时共同决定的最早交接时间。到达该窗口后，控制器停止给该节点分配新请求，让在途训练保存并把可以接续的任务交给可用节点。交接提前量使用已实测的优化器步耗时和信号到终态回执的耗时。[生产窗口测量](../scripts/tide_hybrid_forecast.py) · [预算和到期控制](../scripts/tide_cloud_controller.py)

## 准备已有任务

在维护分支使用已安装 NumPy 的项目解释器运行以下命令。把两个修订替换为任务采用的实现。冻结的数据目录包括 R3 视图及其原始 article corpus。阶段 B 还会复制任务引用的 gate、manifest、report 和确认授权。另有要保留的外部证据时重复传入 `--evidence 文件`。

```bash
.venv-pilot-r3/bin/python -B scripts/make_tide_batch.py \
  --output "$BATCH_DIR" --project "$PROJECT" --batch "$BATCH" \
  --foundation ../graph-execution-foundation \
  --experiment-revision "$EXPERIMENT_COMMIT" --foundation-revision "$FOUNDATION_COMMIT" \
  --task "$TASK_JSON" --data "$R3_DATA" --site modelarts --backend npu \
  --nodes 1 --ram-mib 8192 --hbm-mib 8192 --worker-seconds 420 --run-seconds 900
```

按每项实际配方填写申请量与时限。对同一冻结来源的多项任务可重复使用 `--task`。本机使用 `--site local`，`--python-command` 可指定目标解释器。混合运行时，把分别准备好的组放在同一个计划中，为组指定各自的地点、输入目录和唯一任务 ID。云组内 runq 使用已获配的实例与卡，本机组沿用账户 runq 已分配的设备。

生成器调用账户的 `maflow admin runq freeze --directory PAYLOAD`，将当前 runq 发行包、Git commit 及 SHA-256 装入 `payload/.maflow/runq/`；指定候选版本时传生成器 `--runq-manifest /路径/release.json`。云端启动器优先解包该冻结版本，TIDE 通过 `MAFLOW_RUNQ` 执行并核对身份。只有项目驱动向自己的队列提交、排空并封存科学回执；`maflow job queue status` 可查看该队列。需要由客户机持续追加独立命令时，按账户工具的约定创建可追加队列会话。以前已封存的批次继续使用各自的快照。

以下命令中的 `SITE` 取本批约定的 `modelarts`、`local` 或 `hybrid`。云组可在生成计划时用 `--target` 指定计算目标，`--spec` 指定资源规格，`--authority` 指定存放整批计划及结果索引的 OBS 别名。多目标计划中，每个云组分别固定目标与资源申请。`project run --dry-run` 显示依据当前回执预计新增的分配，去掉该选项后提交。新客户端用 `project list` 发现各地项目及批次，用 `项目/批次` 定位结果。同一引用在多处登记时以 `--authority` 指定权威存储。

```bash
maflow project run --site "$SITE" --plan "$BATCH_DIR/plan.json" --dry-run
maflow project run --site "$SITE" --plan "$BATCH_DIR/plan.json"
maflow project list --site "$SITE" --project "$PROJECT"
maflow project show "$PROJECT/$BATCH" --site "$SITE" --json
maflow project collect "$PROJECT/$BATCH" --site "$SITE"
maflow project resume "$PROJECT/$BATCH" --site "$SITE" --dry-run
maflow project resume "$PROJECT/$BATCH" --site "$SITE"
```

`payload/frozen/freeze.json` 将原路径映射到包内相对路径，并列出文件大小和 SHA-256。原始 JSON 中的路径、原始字节及源码身份继续参与校验。运行适配只在该 worker 子进程内将已登记的路径解析到本地副本。原任务声明的 Python、依赖、后端与训练轨迹约束均由冻结的 worker 再次检查。原配方绑定的运行时版本与云镜像不兼容时，在项目中单独审阅新配方。已有任务继续以冻结字节为准，`release.json` 还登记适配程序、runq 与用于交接的 Git 修订。

## 恢复与项目复核

活动检查点先在本次作业的 SFS 发布，随后复制到本次作业 OBS。所有制品读回核对后，才发布 `products/tasks/<任务 ID>.json`。独立尝试使用各自的工作目录和输出前缀。接续时，账户层将上一尝试的 checkpoint 复制到新作业输入，项目按 SHA-256 和长度复核后换名装入新工作目录。冻结 worker 还会验证底层状态摘要、模型、优化器、私有状态、数据流和 RNG。恢复回执记录所选代、起始步以及实际前进步数。设备序号可以变化，同一轨迹的后端必须符合原契约。

项目 worker 和队列各自写执行状态。计划中断会使训练 worker 在完整更新处收到 SIGTERM，留下完整检查点及 R3 原始的 `budget_exhausted/signal`，项目回执标为 `interrupted`。已完成项还须通过项目原有的健康、暴露量、验证损失和恢复检查。跨作业精确恢复本身只验证了加载与后继执行，数值轨迹比较沿用项目独立的实验范围。

将各次作业的 `products/` 按原相对布局下载到独立目录，重复传入各次目录即可重算项目汇总。相同回执重传会去重。汇总会逐文件验证哈希和长度，报告缺项、被改写的证据、同一尝试的不同回执、多个完成项和缺失的检查点前驱。

```bash
python3 -B scripts/tide_batch.py aggregate --frozen "$BATCH_DIR/payload/frozen" \
  --attempt-root "$DOWNLOADED_FIRST_JOB" --attempt-root "$DOWNLOADED_RESUME_JOB" \
  --output "$REVIEW_DIR/aggregate.json"
```

换到新客户端时，在已安装账户 `maflow` 的机器进入实验仓维护分支。下面的命令从所选权威存储取回默认 `tide-workers` 组的全部尝试和冻结输入，适用于单地点及混合批次。独立 CPU 检查、其他项目模型等同批分组各自使用其项目的验收程序。

```bash
mkdir -p "$HOME/.local/state/tide-reviews"
REVIEW_DIR=$(mktemp -d "$HOME/.local/state/tide-reviews/$BATCH.XXXXXXXX")
maflow project collect "$PROJECT/$BATCH" --site "$SITE" --group tide-workers --to "$REVIEW_DIR/download" --inputs --json > "$REVIEW_DIR/checkout.json"
python3 - "$REVIEW_DIR" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

review = Path(sys.argv[1])
checkout = json.loads((review / "checkout.json").read_text())["checkout"]
source = checkout["source_archives"]["tide-workers"]
subprocess.run(["tar", "-xzf", source, "-C", str(review), "frozen"], check=True)
command = [sys.executable, "-B", "scripts/tide_batch.py", "aggregate", "--frozen", str(review / "frozen")]
for directory in checkout["attempt_roots"]:
    command.extend(["--attempt-root", directory])
subprocess.run(command + ["--output", str(review / "aggregate.json")], check=True)
PY
```

`$REVIEW_DIR/aggregate.json` 记录任务状态、缺项、冲突以及已验证的本地证据路径。保留该目录即可再次审阅。只关心特定任务时，可给 `collect` 重复传 `--task 任务ID` 以下载其完整尝试链。整组汇总会将未下载的任务列入 `missing`。

完成项的 `evidence` 可交给 `pilotlab.gate3.read_evidence` 及上层科学审阅。复核时用本地副本核对原 worker 结果声明的检查点 SHA-256。原 worker 的绝对路径与原始结果文件仍可从制品追溯。

同一 A2/A3 任务跨尝试时，`portable_attempts` 按顺序绑定每份实际结果、尝试回执和检查点。审阅读回每段的中断原因、私有状态摘要、真实起始步、token 暴露量和父尝试。阶段门禁据此恢复该梯级的最初起点，末次尝试的实际计数按原记录保留。

## 两份短作业验收

生成时省略 `--task` 和 `--data` 会建立一份独立的 R3 迁移验收批，使用固定的合成整数 token 和两个真实项目模型。第一份双实例各跑一个任务。TIDE 在第一个完整更新保存后中断，独立 Transformer 完成三个更新。第二份单实例仅恢复未完的 TIDE 任务，累计完成三个更新。每项任务的原始 target 均为 12 个 token。首份可留最多 300 秒检查两个节点，向本作业 OBS 写入 `control/client-confirmed.json`，内容为 `{"attempt":"当前作业名"}`，可提前结束这个窗口。两份作业分别使用自己的截止。验收只覆盖这组小输入的执行、转移和接续。

云端 `products/tide-queue.json` 记录队列终态，各 `products/tide-node-<序号>.json` 记录节点进程的 PID、Linux 启动 ticks、队列实例身份和排空时间。任务回执记录所在物理板、芯片、独立 worker 的 PID 及其启动 ticks。
