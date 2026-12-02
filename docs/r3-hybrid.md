# R3 v5 两站运行手册

v5 从已验收的 Stage A 和 v4 冻结清单出发，在目标 ModelArts 的 NPU 与本机账户 CPU 上接续。目标站的独立作业共用一个可写目录。本机使用另一份运行目录。程序随包固定，训练镜像仍为 `l00580095-torch2.10-cann9.1-r1-arm64:r1`。启动、离线查看和传小包均可从挂卷客户机操作。

## 部署和启动

现场准备 `tide-r3-efs-v5-no-checkpoints.tar.gz` 和同名 `.sha256`。包里有程序、冻结基座、14 个数据对象、逐项任务清单、条件工期及操作手册。915 个历史检查点沿用原摘要，按站点挑需要的对象。若卷已经有 v4 的数据和权重，只从新包提取 `releases/r3-efs-v5/` 和 `runs/r3-ab-v5/manifest.json` 即可。首次部署示例使用一个新的卷目录。

```bash
pkg=tide-r3-efs-v5-no-checkpoints.tar.gz
root=/mnt/efs/tide
sha256sum -c "$pkg.sha256"
mkdir -p "$root"
tar --no-same-owner --keep-old-files -xzf "$pkg" -C "$root"
rel="$root/releases/r3-efs-v5"
run="$root/runs/r3-ab-v5"
job="$rel/job.py"
python3 -B "$job" --run-dir "$run" --role target-npu --inputs > target-inputs.json
```

`objects` 字典按 SHA-256 列出 `size`、`roles` 和 `present`。将缺少的指定正文放在 `$root/objects/sha256/<摘要>`，或在所有命令传同一个 `--object-dir`。本机用 `--role local-cpu --inputs` 取另一份清单。初始本机配置只需数据对象。两端都按职责回读并校验所需输入。

包的根目录附 `r3-efs-v5-target-npu-inputs.sha256` 与 `r3-efs-v5-local-cpu-inputs.sha256`。如果携入的是已有的 `tide-r3-efs-v1.tar`，可只提取缺少的目标站对象。将下面的 `base` 指向原包。已有同一份可读 SHA 对象目录的站点可直接使用 `--object-dir`。

```bash
base=/path/to/tide-r3-efs-v1.tar
awk '{print $2}' "$root/r3-efs-v5-target-npu-inputs.sha256" |
  tar --no-same-owner --skip-old-files -xf "$base" -C "$root" -T -
```


```bash
python3 -B "$job" --run-dir "$run" --role target-npu --verify
python3 -B "$job" --run-dir "$run" --role target-npu --init
```

动态认领依赖同一共享卷的排他硬链接。若要在现场作业已有挂载上复核，可在两个不同客户机用相同名称执行 `--probe-share NAME --peer 1/2` 和 `--probe-share NAME --peer 2/2`。若采用固定分片，必须在新的目标运行目录用 `--init --shard 1/N` 初始化，每份实例固定使用 `--shard I/N`，一片同时一个写者。站点归属的首次认领与撤销互斥还需要共享卷支持排他创建符号链接。目标 EFS 的跨主机语义、驱动与 HCCL 以现场回执核实。

每个目标实例用同一条前台命令。平台会把进程退出作为实例收尾依据。目标镜像使用 PyTorch 2.10.0、torch-npu 2.10.0.post4、Python 3.12.3 和 NumPy 1.26.4。

```bash
exec python3 -B -u "$job" --run-dir "$run" --role target-npu
```

本机在独立目录解包，或给同一只读发布配置另一份独立模式的运行清单和对象目录，按上述步骤将角色换为 `local-cpu`。训练解释器使用本机冻结栈，PyTorch 2.12.0+cpu、torch-npu 2.12.0.post3、Python 3.12.13、NumPy 2.5.2。本账户的常用入口如下，其他客户机换成与本批匹配的解释器。队列命令为 PATH 中的账户 `runq`，目标作业内使用发布自带的 runq。

```bash
exec env TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=-1 \
  "$HOME/llm/tide-learning-lab/.venv-pilot-r3/bin/python" -B -u "$job" --run-dir "$run" --role local-cpu
```

每个角色在本批只用一套持久的 state、checkpoints 和 results。该角色的所有作业、接续客户机和离线汇总机都指向这一套目录。换客户机可以换挂载路径，用 `--state-dir`、`--checkpoint-dir`、`--results-dir` 和 `--object-dir` 指向原卷。断线后另起一份同角色可写账本会出现双写，两份账本之间缺少相互排他的手段。运行目录已经绑定角色时，只读查看可省略 `--role`。

本机同时用一个调度进程往账户队列提交。已提交的本机 worker 独立于前台调度进程，强停调度器后用相同命令接续，按原任务键等待或收取结果。实例有任务时持续补位，空闲超过 `--idle-exit` 的秒数自然结束，默认 300。后续导入选方或封存清单开放更多任务时，可用相同命令重新接入。全批按验收终点收尾。

## 任务与归属

冻结清单有 466 个模型，共 8,886 个唯一任务 ID。剩余 951 个前缀、2,796 个双种子筛查、60～2,796 个条件延长、466 个已选正式后段和 466 个独立确认。已有的 186 份原配方 B 留作对比，另有 142 个短旧 B 可选补位，69 个长 NPU 和 69 个旧 CPU 项在本批范围外。从冻结起点共需新增约 4,739～7,475 项必做。

目标站的筛查和延长独占芯片计时，每个 rank 的实际物理位置、共载和可观察窗口从 runq 取证。多 rank 在同一实例一次获配。优先推进最长的依赖链及其匹配对照。独立短前缀和短正式项可按 HBM 与现场收益共享。首版按参考不超过两小时、同芯片最多两路启动。调低上限只影响新的认领，已选 batch 和 rank 数随轨迹固定。

134 个模型有原站 CPU 速率、正式前缀尚未开工、三个候选均为单 rank。初始在本机承接其中有精确 CPU 原 batch 短训证据的 `multiscale_settle-d64-k-group5-4eb83f52ae`。不同模型的归约、路由和反向传播可能有不同表现。本机的跨后端对照检查覆盖四个冻结权重的开发评估；进一步扩大 CPU 正式组时，按执行后端分层报告。另 16 个有 CPU 历史的模型含多 rank 候选，先在目标站校准，选中单 rank 后可考虑移交未开始的正式链。

要移交未开工的正式链，在原持有站签发带代次的撤销回执，送达新站后才能认领。**该链第一次被认领就锁定站点**，包括还在等待 runq 或尚未写出首份权重的情况。此后正式后段和确认随权重在同站完成。查看某模型的归属或批量移交时，在当前持有站执行下列命令。列表是模型 ID 的 JSON 数组。`--cpu-candidates` 是冻结起点的 134 个模型名册。开始后以 `--ownership` 和移交命令返回的逐模型结果核对当下可转移项。先审阅或缩小名单。重复移交按模型报告已完成、冲突或当前归属。

```bash
python3 -B "$job" --run-dir "$run" --ownership "$model"
python3 -B "$job" --run-dir "$run" --cpu-candidates > cpu-candidates.json
python3 -B "$job" --run-dir "$run" --transfer-list approved-models.json --to-site local-cpu --expect-epoch 0
python3 -B "$job" --run-dir "$run" --exchange-export target-001.json.gz
```

如果整批只使用目标 NPU，可在本机角色初始化后、正式派发前，用该角色签发唯一默认 CPU 模型的反向移交，再在目标站导入。这样目标站就拥有全部 466 条正式链。示例中的两端可以是挂卷客户机，无需先启动训练实例。

```bash
# 本机角色的运行目录
model=multiscale_settle-d64-k-group5-4eb83f52ae
python3 -B "$job" --run-dir "$run" --transfer-model "$model" --to-site target-npu --expect-epoch 0
python3 -B "$job" --run-dir "$run" --exchange-export cpu-to-target.json.gz
# 将小包带到目标站，在目标角色的运行目录执行
python3 -B "$job" --run-dir "$run" --exchange-import cpu-to-target.json.gz
```

将小包送到另一站，执行 `--exchange-import target-001.json.gz`。改派、选方、正式终点、全批封存和确认沿同一条进出路径。两端异步运行，只在依赖跨站证据时等待。目标站负责选方和生成唯一封存清单。**作业均已退出时，有挂卷权限的客户机也可推进选方、封存和结案**。按对应角色访问其持久目录并运行导入、导出命令即可，这些操作只读取或写入小记录。

```bash
python3 -B "$job" --run-dir "$run" --exchange-import other-001.json.gz
python3 -B "$job" --run-dir "$run" --exchange-export mine-002.json.gz --since mine-001.json.gz
```

`--since` 指向同一发布、本站上一次导出的包。按各自的发送方向分别保留上一份导出。接收端允许重发和乱序导入；缺少前件时，`--status` 的 `exchange.pending` 显示等待选方、封存或确认的记录，`exchange.last_import.missing_from_snapshot` 显示该次累计目录尚缺多少事件。缺件到达后再推进。首次传输或需补齐缺包时导出不加 `--since` 的全量小包。466 个正式终点经封存后，两个站点才可用本地权重独立确认。最后把双方回执汇回，保留完整清单及其摘要。

## 线程、共享与工期

将当前完整策略导出到新文件，编辑后用 `--set-policy` 发布，对后续认领生效。每个站点读取自己的策略文件。两边需要相同预测参数时，可在两端导入同一份 JSON。权重归属单独使用带代次的移交回执。

```bash
python3 -B "$job" --run-dir "$run" --show-policy > execution.json
python3 -B "$job" --run-dir "$run" --set-policy execution.json
python3 -B "$job" --run-dir "$run" --plan --chips 16 32 64 \
  --compare-candidates --tasks-csv current.csv --tasks-json current.json > current-forecast.json
```

每项认领的 `site.json` 和已接受结果的 `product.execution.policy_revision` 都注明该代使用的资源策略。发布默认值在 `release/execution-policy.json`，热调过的版本在 `state/execution-policies/<摘要>.json`。跨站增量随回执带上对应的策略快照。结果包完整保留这些记录，解包后可用这两个路径追溯任意已接受任务。

- `sites.local-cpu.thread_budget` 是所有本批 CPU worker 的合计预算，默认规划值 160。单项实际可申请任意正整数。默认 `default_threads` 为 `auto`，按 `threads_by_task`、`threads_by_model`、`threads_by_stage`、站点默认的优先顺序取值。例如在 `threads_by_task` 对象加入 `"<任务ID>": 12` 或 `160`。运行回执区分申请和实际运行配置。
- 对能对应相同模型和 batch 的读数，自动选择用单项时间和排队量比较线程宽度。无相应读数时参考 A3 四线程，并标出估时来源。已开始的轨迹默认沿用保存配置。若确需跨线程恢复，设置 `allow_thread_change` 为 true。派发前和 worker 加载时都核对模型、父代和后段的 batch、运行栈及线程对。缺少匹配证据时按父代线程数派发，在 `thread_source` 里给出原因。原配方 B 补位沿用冻结的 worker 线程数。
- 各站支持 `ram_mib`、`worker_limit`，按任务或模型可设置 `ram_mib_by_task`、`ram_mib_by_model`。目标站同样支持 `hbm_mib_by_task`、`hbm_mib_by_model`。每 rank 的主存和线程求和，每芯片独立核算 HBM。runq 用真实剩余量扣除尚未兑现的本队列预约。具体位置及 rank 在 runq 回执可查。
- `workers_per_chip`、`short_hours` 控制本批短工作共享。账户队列另有独立的自动 CPU worker 上限，可在用户希望整个账户按线程和主存补位时用新版 `runq limits --cpu auto`，用 `runq limits --threads N` 设置账户总线程预算。项目自己的配置始终与账户约束一同生效。
- 预测器逐项模拟依赖、线程/主存、实例形状、成组预约、芯片共享和交换等待。默认每实例 8 芯片，也可在 `forecast.instance_chips` 指定如 `[2,4,8]` 的实例容量排列，重复至情景总量。用 `capacity_events` 的有序 `{"hour": 24, "chips": 32}` 记录可用量变化，收缩仅限制新工。`shared_slowdown`、`exchange_hours`、`rate_range` 是可编辑情景假设。输出包括实际归属四种情景、工期区间、最后的依赖链、芯片闲置小时和 CPU 线程时。条件情景额外估算 134 个候选都获批准并完成初次改派时的工期。
- `--formal-choice original|largest`、`--candidate-speedup` 和 `--follow necessary|all` 选择预测情景。随包的 `tide-r3-efs-v5-forecast.json` 使用原 batch 回落、必要延长和 1 倍未知速率的假设。`tide-r3-efs-v5-larger-batch-forecast.json` 单列「均选最大候选、候选吞吐 2 倍」的假设。现场真正选方使用同站独占、双种子及冻结的质量规则。目标现场的独占速度和实测同卡收益会影响实际日期。

## 查看、缩容和带回

```bash
python3 -B "$job" --run-dir "$run" --status
python3 -B "$job" --run-dir "$run" --status --task "$task"
python3 -B "$job" --run-dir "$run" --list
python3 -B "$job" --run-dir "$run" --strategy finish --prefer-model "$model" --fillers off
python3 -B "$job" --run-dir "$run" --drain-session "$session"
```

`--status` 显示各实例心跳、已认领任务的 token、交换状态和等待原因。单项状态附代次、依赖和可用的 runq 回执。也可读取 `results/sessions/<会话>/waiting.json` 中带采样时间的明细。单实例排空完成后自动退出，仍在运行时可用 `--refill-session` 撤回。全站排空及恢复用 `--drain`、`--refill`。若一个任务反复失败，先按任务和代次取回证据，修复后用 `--task "$task" --retry-blocked "$gen"`。其他独立任务继续运行。

```bash
python3 -B "$rel/results.py" --run-dir "$run" --output results.tar.gz
python3 -B "$rel/checkpoints.py" --run-dir "$run" usage
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --rank 0 --output fault.tar
```

结果包可以在没有训练设备的接收端重算。用包的校验文件核验传输，解包后运行 `python3 -B results.py --check-dir 解包目录 --require-final`。查看中期结果时省去 `--require-final`。正常回传带结果和验收记录，权重留站。检查点保留和故障检查的完整用法见发布内 `CHECKPOINTS.md`。本批的输入检查点清单为 `r3-efs-v5-checkpoints.sha256`，带齐全部 929 个对象时可以另用 `--verify-all`。

重建发行包从已核验的 v4 正文、其任务 CSV、本仓 CPU 短测结果和选定提交的 runq 归档入手。运行 `python3 scripts/r3_efs/export.py --help` 查看开发入口。发布清单记录科学输入、实验 worker、运行策略和实际随包的 runq，不需要在目标作业访问 GitHub。
