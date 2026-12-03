# R3 本机 8 Device 校准

本机在八颗获准的 Device 上运行，默认按所选任务收尾。48～60 小时仅供估算资源占用。任务跨过这两个时点时会继续训练、保存检查点和补位。准备目录为 `~/r3-window-v6`，镜像已按 Docker config 摘要绑定。开跑前可核验对象、查看工期和逐项申请。

```bash
~/r3-window-v6/window status
~/r3-window-v6/window plan
~/r3-window-v6/window verify
```

## 拿到设备后

将 `DEVICES` 设成实际获准的八个 Device ID，用英文逗号分隔，执行一次。设备号指本机 `npu-smi info -m` 的物理 Device，计算进程内按获准位置映射到逻辑设备。

```bash
~/r3-window-v6/window start --devices "$DEVICES"
```

每个 rank 向本机账户 runq 申请指定 Device、线程、主存、HBM，同一臂全部 rank 获配后启动。一个测量独占所分配的芯片。开局依次尝试 D256-K 四 rank、低活动 K8 的两枚单 rank 前缀、D256-X_reverse 的两枚单 rank 前缀。更大局部 batch 的 HBM 仍需实测，例如 D256-X_reverse 的 64/4 申请每颗 60 GiB；一次 OOM 记录在对应任务与代次。其他有条件的任务继续派发。可在 `tasks.csv` 查看每种形状的申请和依据。

多 rank 测量在同一只本机容器中执行。容器只挂入该组已获配的计算设备。各进程分别验证逻辑 `npu:0` 对应的物理 Device，独立记录 rank、runq 作业号、日志和峰值。控制器根据在途 token 进度预测整组开工时间。能及时结束的任务先补位，预测仍有至少 30 分钟的空档时，再借给能保存并恢复的单卡训练前缀。工程测速和初筛使用连续窗口。

`window backfill 30` 热调最短预测空档（分钟），门槛包含恰好 30 分钟。`window backfill off` 关闭后续借用，已有借用仍遵守原预约。就绪组实际能获得足够的卡、HBM、线程和主存时，控制器请求必要的借用者在数据块边界保存并退出。它只计入能归属到本次借用容器的可回收显存，派发前再查一次物理设备。窗口固定账户 runq 的规划器版本，runq 选择最少需要归还的任务并承载各次派发。项目控制器记录请求代次、核验检查点并重新排入同一逻辑任务。预估开工时刻随实测进度更新。

查询 `window status` 的 `backfill`、逐项 `loan`、`last_yield`。若第四张卡的释放时间暂时缺测，已有预约保留，`holds` 中的 `opens_at` 为 `null`，恢复预测后再决定新借用。人工单项让位用 `window yield 任务ID --generation 代次`。各次回执在 `run/attempts/任务ID/g代次/yielded.json`。进程在读取保存点时核对模型、优化器、模型私有状态、数据流、随机状态、步数与 token 的完整摘要。后续 NPU 更新的数值复现和跨代速度分别核验。

控制器由用户 systemd 管理，rank 通过账户队列运行。退出终端后仍运行。所选项全部验收后状态变为 `completed`，控制器退出。剩余项全被失败前件阻断，或就绪项在这些卡的物理显存容量下均无法启动时，控制器以 `blocked` 收尾。其他作业暂时占用显存时会等待空位。下列命令可查看进度、手动暂停并从完整同代检查点恢复。

```bash
~/r3-window-v6/window status
~/r3-window-v6/window stop
~/r3-window-v6/window start --devices "$DEVICES"
```

如设备有明确归还时刻，可在首次 `start` 加 `--max-hours 小时数`。这会登记一次绝对截止并给入队 rank 设置剩余时限。暂停和恢复沿用首次指定的截止。普通启动没有定时收尾服务，`status` 的 `deadline` 为 `null`。

`status` 可在不接触作业容器的情况下读取。约第 24 小时可按已收回端点、实测速率、每 rank HBM 和剩余工作量判断是否扩测。默认队列有 106 项。开启 D128-X_reverse 双种子标准初筛及对应对照可用 `window optional on`，撤回后续补位用 `window optional off`。若还需要在本机推进某条延长，在 `tasks.csv` 查该臂的 `tier=anchor` 后用 `window anchor 任务ID`。一项会启用该臂所需前件。失败项可查 `run/attempts/` 的 rank 日志、队列记录与采样，再用 `window retry 任务ID`。

## 按校准结果调整目标站安排

`window status` 适合看此刻正在运行哪一项。`window review` 从同一份控制器回执核验当前可移交的前缀、可用于资源估算的工程端点、各宽度有独占采样的端点数、已失败代次和本机双种子初筛进度。每次复核只临时生成目标发布目录和证据清单。训练权重留在原处。

```bash
~/r3-window-v6/window review
~/r3-window-v6/window review --details
~/r3-window-v6/window review --instances 4 2 1 1
~/r3-window-v6/window review --instances 1x8 --instances 4 2 1 1 --instances 4x25
```

`--details` 给出种子、batch、rank 数、训练 token/s、selection NLL、训练进程的峰值和驱动采样。驱动按计算 PID 的 cgroup 与容器身份核对归属。每个 rank 都采到自有进程、且未采到其他进程时，该端点的速度可作目标工期先验。可以从 `driver_samples` 查每个 rank 有几次干净、干扰或未知的采样。跨代累积了先前训练的用时、又无法核实整个计时区间时，保留峰值和质量读数，速度留待复测。只在初始化阶段失败的旧代可以从原起点重试并重新取得合格计时。

可在下列时机复核，无须按分钟盯队列。

| 现场变化 | 可以作出的调整 |
|---|---|
| 首次遇到 HCCL、OOM 或数值报错 | 从 `run/attempts/任务/g代次` 查各 rank 日志、设备映射、驱动采样与退出码。核对故障层次后重试该任务。成功代次和以前的失败可同时在 `review` 中查到。 |
| 出现新的双卡或四卡速度、每 rank 峰值超过冻结预约 | 重新按现场实有组合预演。`resource_requests_above_window_floor` 列出工程测量推高的目标默认申请。目标现场可用 `--set-policy` 调整后续认领的 HBM、主存或并发。 |
| 两种子的标准初筛到齐、模型间优先次序变化 | 按相同训练量、评估样本与对照复核局部 NLL。本机可选择是否扩测。目标站可用 `--strategy finish --prefer-model 模型 …` 调整后续优先级，正式选方仍由目标双种子实测决定。 |
| 下批只拿到单卡或双卡，或者新到了四卡以上实例 | 用 `--instances` 输入每个实例各自的卡数。多次传入时，各组合共用这次核验的回执。看 `days` 能否全批结案。值为空时，看 `last_completion_days`、可完成的阶段数及超出实例宽度的就绪项。候选需要的多个 rank 在同一实例认领。 |

预演默认假定尚未选方的模型采用原 batch，已确定需要延长的模型进入延长。加 `--formal-choice largest` 可看另一种正式配方情景。在目标站开工前可多次复核，准备迁出时再打一次包。开工后从目标 EFS 的 `job.py --plan --instances …` 读该站的认领与进度。调整策略和预约会保留在途任务。若要改变科学实现、候选形状或输入，则冻结新发布并使用新的目标运行根，分别保存两个发布的证据。

维护本机工具时，在实验仓库运行以下两条命令。第一条发布客户端、核验器及文档，第二条为未来认领固定启动器版本。正在运行的 rank 继续读各自代次冻结的源码，原窗口和检查点保留。

```bash
.venv-pilot-r3/bin/python -B scripts/prepare_r3_window.py --update-tools --root "$HOME/r3-window-v6"
~/r3-window-v6/window upgrade-launcher
```

## 实验清单和工期

`models.csv` 按原配方新 B 后段预计耗时排列 25 个主体，并给出两枚种子的已到位置、所选种子和候选配方。`tasks.csv` 列出本机每个 ID、前件、每 rank 资源、工作量和速率出处，`window.json` 是机器读取的冻结版本。超过 120、144、168、240 小时的唯一主体分别有 25、17、11、2 个。具体安排如下。

| 默认项目 | 数量 | 训练和评估口径 |
|---|---:|---|
| 所需的 1 Mi 开发前缀 | 10 | 8 个主体缺首选种子父权重，K8 与 D256-X_reverse 还各补一个第二种子。已有暂停点续到 1 Mi。 |
| 三臂工程端点 | 78 | 24 个主体各一枚种子，两个原长尾各补第二枚。每个种子的三臂都从同一个 1 Mi 父权重出发。 |
| 标准初筛 | 18 | D256-X_reverse mixed9 及其两个去重匹配对照，各两种子 × 三臂。它的首枚标准窗直接覆盖工程测量。 |

工程窗口给最大 batch 八次优化器更新。一次更新为全局 batch × 128 token，每四次更新跨一个完整文档流边界。最大 batch 16、32、64 的 15、7、3 个主体分别测 16,384、32,768、65,536 个新增训练 token，各臂另测相同的 16,384 个 selection token。标准初筛为 131,072 个新增训练 token。第二档升级增加 18 项。另有 12 个可逐项选择的 1.875 Mi 延长起点，全部启用预计另需约 388 芯片小时。

按冻结 A3 速率、八颗持续可用、申请能装下、每项启动五分钟和任务依赖重放，默认预计约 **41.9 小时**，加入 D128 升级约 **45.6 小时**。实测速率为参考的 80% 时分别约 51.5、56.4 小时，这两种情景均可自然跑完。当地配额、其他进程、HCCL 和高 batch 的显存会影响实际工期。窗口之外的开发、选方和确认由目标站继续。

## 单独验证基座改动

D256-X_reverse mixed9 的原 `64/4` 在两个开发种子的相同反向位置发生 OOM。新验证从该模型原来冻结的源码出发，移入基座提交中的 `scaled_arithmetic.py` 和 `weighted_mean.py`。独立目录记录这两项的 SHA、组合源码摘要、任务表及两枚原始 1 Mi 父检查点。新轨迹从已核验的模型、AdamW、私有状态、数据流和随机状态继续。两枚种子的标准窗各新增 131,072 个训练 token。首枚在第四次更新后保存整组权重，由新进程验证并接续。旧窗口的其他训练继续读取本代冻结代码。

在实验仓可按下列方式复用这一验证。把 `revision` 设置为待验收的基座提交，`validation` 指向新的独立目录，`devices` 是获准让出的四张卡。原窗口对已借出的任务沿用检查点让位，普通在途任务自然结束。验证结束后原窗口自动收回选卡。

```bash
kit="$HOME/r3-window-v6"
py=.venv-pilot-r3/bin/python
"$py" -B scripts/r3_window_fork.py --kit "$kit" --foundation "$HOME/llm/graph-execution-foundation" --revision "$revision" --output "$validation"
"$py" -B scripts/r3_window_run.py start --run-dir "$validation/run" --release "$validation/release" --objects "$validation/objects" --plan "$validation/window.json" --devices "$devices"
"$py" -B scripts/r3_window_run.py lend --run-dir "$kit/run" --peer "$validation/run"
"$py" -B scripts/r3_window_run.py status --run-dir "$validation/run"
```

`window status` 的 `foundation_validation` 单列当前借卡验证或已打包验证的两枚种子，主窗口保留原始失败记录。双种子通过后执行 `"$kit/window" pack --foundation-window "$validation"`。打包时重新校验源文件、各 rank 端点和四卡恢复前件。目标包中的 `foundation-fork.json` 可查旧父 SHA、新模型绑定和两枚实测。目标正式选方使用同站、同实现的配对数据。以后在同一客户机执行 `window pack` 会自动采用已登记的验证版本，并带入其间新增的合格结果。

## 一次带到新环境

本机窗口收尾后执行下面一条命令。输出 JSON 给出准备好的发布根、归档路径和摘要。账本中的失败、缺 rank 等情况可从发布内 `window-handoff.json` 核对；每个采用的训练前缀和计时起点带有来源记录。已完成的工程读数用于预约和工期先验，目标站从本批两个开发种子的独占计时和匹配质量完成选方。

```bash
~/r3-window-v6/window pack --output "$HOME/Downloads/tide-r3-efs-v6.tar"
```

将 tar 及旁边的 `.sha256` 带到新环境。可省略 `--output`，让程序按发布摘要自动命名。运行中也可取包，程序会选取已经完成并通过核验的部分。之后再次取包时用新的输出文件名和目标根。本机 A3 使用 `~/Downloads/l00580095-torch2.10-cann9.1-r1-arm64.tar`。目标站 910B1 使用 [现场手册](r3-split-site.md) 中的完整 910B r2 镜像。准备阶段另有 `~/Downloads/tide-r3-efs-v6-baseline.tar` 与校验文件，可直接从未做本机校准的起点开工。目标的所有作业只使用选定的一份发布。

现场启动、跨机共享卷检查、调整策略、故障取证和最终小包回传见目标包中的 `FIELD-GUIDE.md`。[目标站手册](r3-target-window.md)

原冻结 tar 和镜像留在 `~/Downloads`。准备目录的 `objects/sha256` 存输入，`run/jobs` 存本机按代次的权重，`run/attempts` 存每次派发的日志与资源读数，`exports` 存校验过的目标发布。同一文件系统内的目标输入以硬链接复用。清理本机窗口前，先在接收端对选定 tar 执行 `sha256sum -c`，并用其 `job.py --verify-all` 回读。需要本机故障排查时另留相应任务和代次。项目长期保留的文档与冻结清单可定位这些副本。
