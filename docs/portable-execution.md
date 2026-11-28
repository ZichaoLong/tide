# 在本机和 ModelArts 接续冻结的 R3 任务

项目负责冻结原始任务、源码、数据、科学门禁和检查点。账户工具 `maflow` 记录执行地点、作业、尝试编号、区域制品和资源回收情况。两者使用同一个任务 ID 及原始 `task.json` 字节的 SHA-256。

## 贵阳 R3 正式续跑

这次迁移使用两个单节点 ModelArts 作业。每个作业申请 8 张物理板、16 颗逻辑芯片，各运行自己的 runq。维护分支中的 TIDE 控制器保管全批任务、尝试和科研结论。登记身份为 `tide-learning-lab-c1dd49b83311`。11 月 28 日提交时 maflow 在平台清单中写入了路径别名 `tide-learning-lab-eb9313f37e43`，两份原始清单与统一项目 ID 的对应关系已登记。两份作业的输入包按 SHA-256 冻结。[作业 ID、输入摘要与预算](evidence/pilot-r3-guiyang-production-20261128.json)

在本机从项目状态入口查看平台采样时间、Stage A 选方数、本机 CPU 进度和每个贵阳节点的队列计数。可按作业 ID 向贵阳重新采样。进入排队状态的作业在平台分配整节点后才开始计卡时。

```bash
python scripts/status.py
runq --json status
maflow job show guiyang/c4a30523-cc7d-42c6-9b60-0ef3f4143ccc --json
maflow job show guiyang/f0f47300-b53c-441e-95b4-91e245f0b5d0 --json
maflow job queue status guiyang/tide-r3-20261128-1 --json
maflow job queue status guiyang/tide-r3-20261128-2 --json
```

2237 在贵阳 NPU 从第 1,312 步前进到 1,313 步，2907 在贵阳 CPU 从第 1,770 步前进到 1,771 步。两项均通过旧末态验证、有限更新、保存与模型及优化器重载。第一次完整验收的是 2733 的 NPU 容量测量，控制器已读回原始结果、更新记录和健康指标，贵阳与华东已分别校验其 21,904,367 字节的检查点。后继批次沿用各任务的种子、后端、配方、累计曝光和逐主体评估预约。[双后端真实恢复](evidence/pilot-r3-guiyang-first-updates-20261128.json) · [首次完整结果与跨区回传](evidence/pilot-r3-guiyang-first-result-20261128.json)

客户端的用户服务为 `tide-r3-guiyang-controller-20261128.service`。控制器按任务 SHA 和尝试号在华东预约一次，并行发布已预约尝试的描述符和运行计划。它验证节点的 SSH、挂载及 runq 身份，将任务送入该节点的私有 SFS 队列。仅 OBS 可达的节点使用作业内置扫描器。每次尝试固定入口和任务键。挂载尚未显示的输入可用该文件专属的短时 GET 在节点取回，核对完整 SHA-256 与长度后进入私有缓存。队列终态的原始产物可恢复迟到的项目回执。提交控制器修订后运行 `bash scripts/tide_cloud_service.sh`，在途 worker 继续由其原贵阳作业或本机账户 runq 管理。[服务入口](../scripts/tide_cloud_service.sh) · [队列派发](../scripts/tide_cloud_submit.py) · [回执恢复](../scripts/tide_cloud_relay.py)

控制器结合历史耗时、HBM 预约和阶段依赖排序，按两节点已分配的工作量选择目标。每节点给尚未开工的 NPU 任务预留一轮逻辑芯片宽度。本轮的 CPU 请求在本机账户 runq 排队，贵阳主机线程供各 NPU worker 使用。节点内 runq 为长时或大 HBM 任务保护一颗芯片的开工机会，其他任务按可用资源及预计结束时间补位。第二份作业获配后自行接单。卡时按获配的物理板与实际时间结算，同卡并发和 CPU 作业另列。每份作业的平台运行上限为 365 小时。[派发优先级](../scripts/tide_cloud_dispatch.py) · [跨节点分工及预算](../scripts/tide_cloud_controller.py)

华东权威前缀为 `east:/tide-learning-lab/production/r3-20261128/`。`control/rollout.json` 绑定两份平台作业，`control/status.json` 给出最近观察，`control/state.json` 记录已预约与已收的尝试。`dispatch/` 保存原任务字节和有序的断点历史，`attempts/` 保存原始结果、运行时计划和逐项产物凭证。热输入经 OMS 进入贵阳，每个节点按摘要取用。贵阳产出的待续检查点在区域内读取正文复核，再由 OMS 回传华东。本机的新检查点直接在华东读回校验。`science/current.json` 标识最近一次原生选方、评估报告和门禁快照。新客户端可以先取以下轻量文件。

```bash
maflow fs cp east:/tide-learning-lab/production/r3-20261128/control/rollout.json ./rollout.json --verify sha256
maflow fs cp east:/tide-learning-lab/production/r3-20261128/control/status.json ./tide-status.json --verify sha256
maflow fs cp east:/tide-learning-lab/production/r3-20261128/science/current.json ./tide-science.json --verify sha256
```

Stage A 包含原 270 个主体、74 个早期主体及匹配对照。旧源沿用的 4 个配方保留原证据身份。控制器从冻结的 A1/A2/A3 轨迹逐步生成下一批。A 门禁还要核对来源、恢复链、初始化、匹配质量、活动量、评估预算和可用卡时。满足后进入 B 正式训练，再按原规则选 6 个主体及对应对照做多种子复跑，最后对列入清单的正式终态做独立确认评估。B 的 NPU 预约引用同来源、同形状的实测峰值，缺测的形状在有容量的芯片上先做有限的准备测量。准备任务沿用原有的 48 物理卡时和 64 Mi token 上限，其已用量跨迁移累计。[阶段推进](../pilotlab/cloud_campaign3.py) · [独立门禁](../pilotlab/gate3.py)

## 本机 CPU 交接

本次活动标记在华东的 `control/cpu-handoff.json`。本机控制器持有唯一的任务 SHA 与尝试账本，CPU 请求交给本机账户 runq，NPU 请求分给已经获配的贵阳节点。候选仍使用冻结任务中的设备类型、种子、线程数和科学预算。本机每项 CPU 作业申请 4 个线程和自己的主存，设置 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=1`。本机输出通过项目验收、上传华东并复核正文后，控制器回收活动检查点。[本机提交与验收](../scripts/tide_local_cpu.py) · [两地交接验收](evidence/pilot-r3-local-cpu-handoff-20261128.json)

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
