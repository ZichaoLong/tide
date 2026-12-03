# R3 v6 目标站操作

已解包的 `c9456142f2f5` 使用双站更新入口。本机 0–3 负责 D256-X_reverse mixed9，目标 EFS 接续其余 465 个模型。启动命令、两站的累积回执与回传验收见[双站操作](r3-split-site.md)。

基础包提供 466 个正式模型。正式后段配方由同站的双开发种子、独占计时和冻结质量规则选出。每个模型跑一条 12 Mi 的新 B。466 条正式轨迹封存后，分别用 131,072 个保留 token 独立确认。已有的 186 个原配方 B 用于对照，其余旧 B 已退出派发。Settle 的正式 1 Mi 前缀在目标站从头开始。训练镜像为 `l00580095-torch2.10-cann9.1-r1-arm64:r1`。

## 直传小包

已解包 `c9456142f2f5` 的站点可从源机 `~/Downloads/tide-r3-v6-target-update-01.tar.gz` 直接取件。包内含已核验的 `r3-split.pyz`、目标站激活脚本和本机前三条初筛回执。归档为 177,057 字节，SHA-256 为 `e0c3ccb613084ec8a382e810274994d1536939da75650ec3f1f516188b08a690`。

在挂卷裸金属进入下载文件所在目录，将 `root` 换为原 EFS 运行根，执行以下两步。

```bash
root=/mnt/efs/tide-v6
tar -xzf tide-r3-v6-target-update-01.tar.gz -C "$root"
sh "$root/r3-update/activate.sh"
```

激活脚本初始化目标账本并导入截至 12 月 3 日 19:17 的回执。重复激活会跳过已收记录。自定义目录和固定分片的参数见包内 `r3-update/README.md`。各动态作业使用下列前台命令，按容器内的挂载位置替换路径。

```bash
exec python3 -B -u /mnt/efs/tide-v6/r3-split.pyz --run-dir /mnt/efs/tide-v6/runs/r3-ab-v6
```

## 收到单个目标包

在挂载 EFS 的客户机上解到新的运行根目录。镜像按目标工作空间正常登记一次。各作业可用不同的挂载名，但需要同一份可写账本、结果与检查点。

```bash
pkg=tide-r3-efs-v6.tar
root=/mnt/efs/tide-v6
sha256sum -c "$pkg.sha256"
mkdir -p "$root"
tar --no-same-owner --keep-old-files -xf "$pkg" -C "$root"
rel="$root/releases/r3-efs-v6"
run="$root/runs/r3-ab-v6"
python3 -B "$rel/job.py" --run-dir "$run" --verify-all
python3 -B "$rel/job.py" --run-dir "$run" --init
```

每个目标实例用同一条前台命令，单卡、双卡、四卡或更大的实例均可随时加入。各实例从自己的 runq 读取实际获配的 Device，共用 EFS 上的任务、认领代次和检查点。多个作业可以同时启动，启动命令无需指定总卡数、分片或其他作业地址。

```bash
exec python3 -B -u /mnt/efs/tide-v6/releases/r3-efs-v6/job.py --run-dir /mnt/efs/tide-v6/runs/r3-ab-v6
```

### 已解包 c9456142f2f5 的 910B1 作业

现场的 910B1 映射省略物理 ID 列。双站更新包同时包含设备适配、控制器、跨站验收器和离线指南。设备检查用更新入口的 `--devices`。制作入口为 `python scripts/r3_window_target.py device-update --root 已解包根 --output 输出目录`。[目标站启动及原账本接续](r3-split-site.md)

## 挂卷查询、诊断和收尾

下列基础包命令适用于单站账本。已启用双站分工的批次使用更新入口查询和导出，见[对应命令](r3-split-site.md)。

```bash
python3 -B "$rel/job.py" --run-dir "$run" --status
python3 -B "$rel/job.py" --run-dir "$run" --plan --instances 4 2 1 1
python3 -B "$rel/job.py" --run-dir "$run" --plan --chips 8 16 32 64 100 --tasks-csv remaining.csv
python3 -B "$rel/job.py" --run-dir "$run" --status --task "$task"
python3 -B "$rel/job.py" --run-dir "$run" --drain-session "$session"
python3 -B "$rel/results.py" --run-dir "$run" --output results.tar.gz
python3 -B "$rel/checkpoints.py" --run-dir "$run" usage
```

按需给每条命令传 `--state-dir`、`--checkpoint-dir`、`--results-dir`、`--object-dir`。查结果的 `results.py` 只使用前三项。查看项目优先级用 `--strategy`，按 `--strategy finish --prefer-model 模型 … --fillers off` 热调。导出资源策略用 `--show-policy`，发布修改用 `--set-policy 文件.json`。进程继续完成既有认领。

`--status` 的 `target_capacity` 列出最近报告的实例各自有多少健康卡、最大单实例卡数、各 rank 数的就绪未认领任务数。比如 `ready_beyond_observed_width_by_ranks` 中的 `"4": 12` 表示已有 12 项可做，但最近观测到的每个接单实例都不足四卡。无新鲜实例采样时该字段为 `null`。卡数足够后仍须逐项满足独占、HBM、主存、线程条件。用 `--status --task "$task"` 的 `waits_by_session` 看各实例最近的等待原因。

各实例退出后，仍可在挂卷客户机查询进度或用上述 `results.py --output` 导出当前小包。接收端解包后用 `python3 -B 解包目录/release/results.py --check-dir 解包目录` 重算部分结果。全批完成后加 `--require-final` 验收全部 466 次确认和 1,032 条匹配。如需故障权重，按发行内 `CHECKPOINTS.md` 用 `checkpoints.py export` 选择任务、代次与 rank。

作业被平台收回后，新的作业用相同入口接管。训练从最近一组可验证的完整检查点继续，尚未保存的训练步需要重算。多 rank 任务要重新凑齐该配方的 rank 数。中断的独立确认从已封存的正式权重重新评估该模型的 131,072 个保留 token，已接受的其他模型结果继续有效。本机校准窗口可主动收回借用卡，目标控制器当前按其 EFS 策略自然补位与失联接管。

## 本机窗口与冻结

`window-handoff.json` 列出本机窗口已验收、未完成及退回项，`window-measurements.json` 给出每项峰值和纯训练速度的来源。只接纳能按冻结输入回验的两个开发种子的完整 1 Mi 前缀。本机 1.125 Mi 及工程短窗只用于资源和速度估算。目标站重新执行两个种子的独占筛查。其后若冻结规则要求延长，每个候选先核对目标自身 1.125 Mi 端点的各 rank 状态、曝光量及数据覆盖；与本机锚点的前件完全相符时，可以从 1.875 Mi 的同代完整 rank 组接续，并在目标站测量最后 131,072 个 token。缺件、状态不符或首次恢复失败时，从目标站自身的筛查点继续。目标站新产生的配对计时和验收进度以其 EFS 回执为准。

在本机准备目录运行下列命令，自动从窗口账本筛选可移交的完整项，并带齐目标端用到的数据和权重。两份输入不同的目标发布应在各自的新运行根部署。

```bash
~/r3-window-v6/window pack --output "$HOME/Downloads/tide-r3-efs-v6.tar"
```

## 任务与资源波动

初始空窗口版本有 8,886 个唯一任务 ID，含互斥配方与条件延长。951 个待跑前缀、2,796 个双种子初筛、60～2,796 个延长、466 个已选正式后段和 466 个确认合计约 4,739～7,475 项。目标站读取本机移交的合格开发前缀后，前缀待跑数随之减少。原 280 个未完成的旧 B 已从补位范围剔除。完整具名任务表可从上述 `--plan --tasks-csv` 命令导出。三条优先长链均含相应匹配对照。

8～100 卡是多个作业合计的可能规模。可从一个单卡实例开始，也可以只使用多卡实例。初始有 2,159 个单 rank 任务就绪，另有 62 个双 rank 和 62 个四 rank 任务就绪。派发优先 D256-X_reverse、D256-K、低活动 K8 与匹配对照。在完工优先策略下，用户优先级和关键路径权重相同的任务会优先尝试较宽的一项。每个实例跳过自身装不下的任务，用能接的任务填充。筛查和条件延长按候选独占，允许共享的短任务按 HBM 预约补位。

双 rank 或四 rank 的一次训练要在**同一个实例**内同时拿齐各 rank 的 Device。四个单卡实例可以同时跑四项独立工作。四卡实例可以跑一个四 rank 任务、两个双 rank 任务或多项独立工作，具体取决于资源和就绪任务。被回收的多 rank 任务等下一个能容纳它的实例，从已发布的同代整组检查点接续。账本中的资源等待不会消耗失败重试次数。在途任务跑完、连续 300 秒无适配任务时，该实例默认自然退出。全部实例退出后，有新资源时由用户在平台再次提交相同的启动命令。

466 个模型中，402 个的全部候选都可单卡执行。余下 64 个 Tide 主体都有单卡基线、双 rank 和四 rank 候选，本机首轮校准的 25 个长模型均在其中。始终只有单卡时，这 64 个主体可先做前缀和单卡基线。

### 容量复核和选方

6 个模型登记了全局 batch 64、同实例 4 卡的候选。双站部署的 D256-X_reverse mixed9 在本机测，另五个模型在目标站测。每个模型先由一项首种子初筛承担容量复核，共享 EFS 给一次认领分配唯一代次。通过后再派第二枚种子。被收回的作业可从已发布的整组检查点接续。原始本机独占 OOM 的栈、型号、准入、采样及原实现摘要随 `study.json` 中的 `capacity_watch` 保存。

挂卷运行 `job.py --run-dir "$run" --status`，查看 `capacity_reviews` 内各候选的种子状态、等待条件、排除证据及正式选择。其他进程挤占、准入资源不足、算子数值异常分别登记。同一模型和配方在目标站有可归属到独占 rank 的分配器 OOM 后，相同卡型、运行栈、驱动及分配器配置的实例共享容量回执。单卡可用 HBM 向下按整 GiB 分档，卡组取最低档。相同或更小档位复用结果，更大档位或不同硬件环境可在正式选方前重试。已冻结的正式轨迹继续原配方。普通回传包的 `capacity.json` 汇集目标故障、排除和两地来源。

本机校准的逐卡最大峰值会抬高整个 rank 组的每卡预约。四张标称 64 GiB 的卡在空载时也可能有不同的实际余量。遇到 HBM 准入等待，用 `--status --task "$task"` 核对本站分配器、空载余量与本地预约。可以等待余量更大的卡组，也可根据现场实测，在 `--show-policy` 导出的策略中只改对应任务的 `sites.target-npu.hbm_mib_by_task`（MiB），用 `--set-policy` 应用于后续认领。

若 12 Mi 正式后段才出现 OOM，控制器保留该任务的检查点、代次和已选配方。普通失败累计两次会阻塞这一条任务，其他模型继续推进。可用 `--status --task "$task"` 定位失败代次，按需用 `checkpoints.py export` 取回现场，找到有足够余量的实例或修复运行条件后用 `--retry-blocked 代次 --task "$task"` 接续。若要改变已选配方，需要登记新的实验轨迹。

默认等待合适的实例。若接下来只打算使用单卡、双卡实例，可在挂卷客户机设置本轮候选宽度。以下命令使用完工优先策略。第一条允许用已完成校准的候选选方，尚缺实测的更宽候选记为“本轮未测”。第二条让仍未锁定配方的模型继续等待宽实例。单卡回退也需要目标站两枚开发种子的基线回执。

```bash
python3 -B "$rel/job.py" --run-dir "$run" --strategy finish --max-candidate-ranks 2
python3 -B "$rel/job.py" --run-dir "$run" --strategy finish --max-candidate-ranks wait
```

可在同一份账本、同一个四卡实例上，仅改变一个模型的正式配方假设，比较这个长任务独用四卡和分给它两卡、其余两卡调度其他任务的工期。以下两次预演使用相同的双种子校准、优先次序及其他模型配方。已锁定的配方沿用原决定。读 `scenarios["npu+sharing"]["4"].tracked_formals` 中关注模型到达 12 Mi 正式终点的天数，同一情景中的 `days` 给出全批完成独立确认的天数。从本次预演起算，已到达的终点为 0，无法到达为 `null`。若想比较全批统一限制候选宽度的效果，预演时可另加 `--max-candidate-ranks 2`。现场新增配对端点后可重新预演。

```bash
model=multiscale_timed-d256-x_reverse-mixed9-e7d7132220
python3 -B "$rel/job.py" --run-dir "$run" --plan --instances 4 --assume-recipe "$model=64/4"
python3 -B "$rel/job.py" --run-dir "$run" --plan --instances 4 --assume-recipe "$model=16/2"
```

下表为双站分工前的单站预演，使用空窗口基线、八张卡和同一份任务清单。假设资源持续可用、预约能满足、按 A3 参考速率、使用原 batch 做正式后段，只执行已知必要的延长，短项最多两路共享。表中天数为条件估计。

| 持续可用的实例 | 完成初筛 | 完成正式 12 Mi | 完成独立确认 | 预计进度 |
|---|---:|---:|---:|---|
| 8 个单卡 | 2,540 / 2,796 | 402 / 466 | 0 / 466 | 约 53.9 天跑完可执行部分，双 rank 和四 rank 项待接 |
| 2 个双卡 + 4 个单卡 | 2,668 / 2,796 | 402 / 466 | 0 / 466 | 约 56.9 天跑完可执行部分，余下需要四卡 |
| 1 个四卡 + 1 个双卡 + 2 个单卡 | 2,796 / 2,796 | 466 / 466 | 466 / 466 | 约 127.6 天到全批确认 |
| 1 个八卡 | 2,796 / 2,796 | 466 / 466 | 466 / 466 | 约 109.0 天到全批确认 |

`--plan --instances 1x8` 表示八个单卡实例，`--instances 4 2 1 1` 表示上述四个混合实例。这些参数只影响本次只读预演。看 `full_batch_days` 判断给定组合能否结案，值为 `null` 时看 `scenarios` 中 `npu+sharing` 的 `completed_tasks_by_stage`、`last_completion_days` 和 `ready_beyond_instance_width_by_ranks`。`--chips` 按策略中的实例大小分组，默认每组八卡、末组取余。按该假设持续有 8、16、32、64、100 卡时，全批确认约需 109.0、50.6、25.3、17.6、17.6 天。现场有新端点或实例组合变化时，可从当前账本重新预演。

跨主机共享试验应从两个不同实例或主机同时使用同一个新名称和各自的 peer 序号。若选固定分片，部署到独立的新运行目录，用 `--init --shard 1/N` 初始化，并给各实例固定 `--shard I/N`，一片同时一个写者。不要在已开工的动态账本上切换协调方式。

在目标返回的普通小包之外，需要排查失败时可执行下面的命令。多 rank 精确复现需要同一代的全组权重。确认全部完成前，先以 `checkpoints.py usage` 和共享卷实际配额跟踪用量。`compact` 的预览、应用与滚动整理，以及单 rank 检查方法均在随包 `CHECKPOINTS.md` 中。

```bash
python3 -B "$rel/checkpoints.py" --run-dir "$run" failures
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --rank 0 --output fault.tar
```
