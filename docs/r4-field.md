# R4 目标站操作卡

本卡对应独立的新一批 706 个模型。镜像沿用 `l00580095-torch2.10-cann9.1-910b-r2-arm64` 完整 910B 镜像。固定大输入位于 `site-base.zip`，002 由一台挂载机统一派发。以下示例把共享卷中的本批安装目录记为 `$R`。

## 开跑前在慢挂载机测 EFS

把单文件脚本复制到慢挂载机，进入脚本所在目录。把第一行换成这台机器实际挂载的、已有且可写的 EFS 目录。只需 Linux 和 Python 3.6 或更新版，可以在提交作业之前运行。[bench_efs.py](../scripts/bench_efs.py)

```bash
R=/shared/tide-r4
python3 -u bench_efs.py "$R" --json "$HOME/tide-efs-bench.json"
```

默认模拟 200 个作业，每份上报 4 KiB。读并发为 1、4、8、16，各用单独一组文件，依次做首读和复读。另测一次合并读取和两种单写者发布。样本约 4 MiB 加文件系统元数据。脚本在 `$R` 下建独有临时目录，结束时清理，平时的账本、训练和检查点目录都可以继续使用。准备、各档读取和清理都会打印进度。如果测速进程被硬杀，可以按开头打印的完整目录名清理残留。次数固定，`hard` 挂载遇到服务器迟迟不回应时，单次系统调用的等待时间由内核决定。

成功后只需抄回 `EFS-READ` 和 `EFS-OP` 两行。报错则抄 `EFS-ERROR` 和前一条进度。详细结果保存在命令给定的 JSON 文件里。

| 字段 | 现场怎么看 |
|---|---|
| `first_s`、`repeat_s` | 按 `c` 的顺序，分别为首轮和紧接着复读一轮的秒数，包含列目录、打开、读取和解析全部 200 个文件。用整轮耗时比较并发档位。 |
| `file_p95_ms` | 首轮单个文件从开始打开到解析完成的 P95 毫秒数。线程池中等待读取的时间已经体现在整轮耗时里。 |
| `mount_READ` | 各首轮期间内核记录的整挂载 NFS READ 操作增量，可能包含同机其他进程。零时仍可能有元数据 RPC，`-` 表示无此计数。详细 JSON 还含可得的 GETATTR、LOOKUP 等。 |
| `packed_ms` | 同样的 200 条记录放在一个约 800 KiB 的文件中，一次读取并解析用了多少毫秒。用来估计大量小文件的打开和往返开销。 |
| `replace_p95_ms`、`link_p95_ms`、`pub20_s` | 写临时文件、文件 fsync、同目录原子覆盖或硬链接新建、目录 fsync 和临时名清理。前两项是单次 P95，最后一项是两种发布各 20 次的累计秒数，顺序为覆盖/新建。逐次回读核验另计。 |

先看 `first_s` 的收益是否已经趋平，再看单文件 P95 有无明显升高。可以用一次新样本复测相邻档位，例如在命令中加 `--threads 4,8`。同机生成样本时，脚本在支持的平台请求丢弃文件数据缓存，内核的属性缓存、服务端缓存仍可能生效。

若首读、复读都很快且读 RPC 很少，可在另一台已经挂载同卷的机器上执行下面的命令准备新样本，更接近作业写、慢机第一次读的情形。

```bash
python3 -u bench_efs.py "$R" --prepare-only
```

在慢机把下例路径换成它所见的本次样本目录，保证能读样本、能在父目录新建临时目录。慢机只读准备好的样本，在临时目录测写。测毕由准备端删除本次打印的 `tide-efs-samples-…` 目录。

```bash
python3 -u bench_efs.py --prepared /shared/tide-r4/tide-efs-samples-实际编号 --json "$HOME/tide-efs-peer.json"
```

## 在自管挂载机安装和启动

已装 001 时只带 `site-update-002.pyz`。结束旧控制器或旧版验卷命令，保留原目录及验卷证据。在自己管理、能常驻服务的挂载机执行：

```bash
R=/共享卷上原有的tide目录
python3 site-update-002.pyz --root "$R"
python3 "$R/job.py" coordinator --install-service
python3 "$R/job.py" status --brief
```

新装才在安装命令中加 `--base site-base.zip`。保留现有镜像。首次初始化需发布 1,114 项的查阅索引，可从安装服务时打印的 `journalctl` 命令看到 `READY coordinator rev=2`。只有已安装的程序能决定派发方式，002 作业在协调器还没有初始化时会给出提示。

服务使用 systemd 用户管理器，自动重启。从首次启动到后续恢复都用同一系统用户及私有身份。可用 `loginctl show-user "$USER" -p Linger` 查看登出及重启后是否常驻；需要时在自管机执行 `loginctl enable-linger "$USER"`。若机器没有用户服务管理器，在持久终端或自己的服务管理器中运行同一个前台入口：

```bash
python3 -u "$R/job.py" coordinator
```

主机标识默认在自管机的 `~/.local/state/runq/authority`。家目录也在共享挂载上时，先把 `RUNQ_AUTHORITY_HOME` 设成这台机器**本地持久磁盘上的私有目录**。服务安装命令会记录该路径。其他挂载机能直接查看状态和导出快照。改策略、重试、再安装及最终封存请在这台自管机做。主机重启时沿用原标识。需要人工换协调主机时，先停止并禁用原服务、确认旧主机不能再启动它，才搬迁私有标识。

安装根下的 `base/inputs` 是固定数据，`programs/` 是各累计程序，`state/` 是本站账本，`state/attempts/` 保存检查点和日志。使用单独目录时在首次协调器启动时加 `--state-dir` 或 `--checkpoint-dir`；已登记的目录沿用。每台机器可从自己可见的挂载路径运行顶层 `job.py`。使用不同 UID 时预备具有相应组权限的可写目录。各模型的权重、优化器、历史代次和临时文件应计入剩余空间。

## 两个不同宿主验卷，然后开跑

给两个使用同一挂载和权限的最小规格作业填写同一条命令。文件测试只用 CPU。把例子中的路径换为作业里可见的实际目录：

```bash
exec python3 -u /shared/tide-r4/job.py check-share --round mount-002-01 --wait 600
```

两边应都显示 `PASS`、`grant=unique`、`recovered_step=1`、`stale=rejected`、`accepted_generation=2`（JSON 字段）。探针交换随机内容，第一代写一个完整点和一个残缺点后强停测试子进程，另一宿主读回完整点，迟到的第一代回执会被拒收。记录在 `state/authority/checks/轮名/result.json`。同一内核显示 `SAME_HOST`。两边排队相隔较远时预先加大 `--wait`（秒）；超时或作业被平台收回后给两个作业都换新轮名。该测试独立于正式任务账本。

单卡、2/4/8 卡作业均可填同一条训练启动命令。第一批可先开少数实例，看到 `restore` 成功和家族开工，再追加作业。入口自行发现授权设备，上报资源并执行协调器派发的任务，从完整检查点续训。002 的协调器可以让空闲实例退出。另外，实例没有获派任务、也没有待确认的释放，持续看不到协调器的状态时间更新时，也会自行退出，默认等待 300 秒。退出后可用同一命令重新申请。平台附带的 `--data_url`、`--train_url` 等常见路径参数可以随入口传入。

```bash
exec python3 -u /shared/tide-r4/job.py
```

六个有界首测覆盖三个家族中等及最大骨干，后接六个真实恢复段。某一家族的代表恢复验收后，该家族即可开始。首次用真实卡，留意 `startup` 中的镜像、设备型号、实际授权卡数，以及 `errors` 中算子和 HBM 的读数。一个家族通过不能代替所有动态形状的实测。遇到确定性错误时可直接带回故障短行，保留该代现场。

## 挂载机看进度

```bash
python3 "$R/job.py" status --brief
python3 "$R/job.py" running
python3 "$R/job.py" errors
python3 "$R/job.py" startup
python3 "$R/job.py" task 短码 --generation 2
```

短报还显示协调器最近采样、一次调度耗时和检查点写入名额占用。协调器暂时离线时，已启动的进程可以继续计算，到下一次需要写盘名额、确认整组或领取任务时等待服务恢复。全站最多同时授权 4 个 rank 写检查点。拿到名额后作业将 PyTorch 状态直接序列化到共享卷，同时计算摘要，每个 rank 的大文件只写一遍。每几小时看第一行即可。记下采样时间、清单修订、近期实例/卡、执行、可领、阻塞、待交卡。若大批任务仍可领而健康卡减少，可用同一命令补作业。若只余依赖或阻塞，先看该短码。交卡请求、整组检查点已确认、原进程已离开、下一代已在算，各有不同时间。平台硬抢占从最近完整检查点恢复。训练端最多每 256 次更新存一次，较慢的任务另有约 15–20 分钟的训练计时触发，在完整优化步落盘。最后一次完整保存后的工作可能重算。

## 带回一个结果文件

```bash
python3 "$R/job.py" snapshot --output /shared/r4-day3.json.gz
python3 "$R/job.py" snapshot --stage exploration24 --output /shared/r4-exploration.json.gz
python3 "$R/job.py" seal --output /shared/r4-final.json.gz
```

第一条随时可执行，文件是独立累计样本。第二条要求该阶段完整。最后一条会检查未决选方及全部活动成员，并关闭整批的追加入口。仍准备追加 192/384 Mi 时，先用第一条。结果文件内保留指标、阶段、成员、策略、接受代次与摘要。模型权重、训练代码和原始日志留在站内。最后完成后，先在本机导入并检查，再按需要回收本批目录，另存 `r4-final.json.gz`。

在客户机的本批安装根运行下面命令，既可按时间顺序导入，也可重放旧快照。通用汇总与项目科研报告各用自己的入口。

```bash
python3 "$R/job.py" import r4-day3.json.gz --output r4-ledger.json.gz
python3 "$R/current/app/r4_time.py" r4-day3.json.gz --cards 200 --widths 1,2,4,8
python3 "$R/current/app/r4_report.py" --research "$R/base/inputs/research.json" --input r4-ledger.json.gz --output r4-report.json
```

## 让位、撤项、更新和故障接续

本机从发行目录、已发布的上一个策略和带回的快照制作累计变更。例如，下面将某模型的任务提到 65，再撤掉整个批次的普通 128 Mi 续段。`--release` 是含 `base.json` 和 `research.json` 的发行目录。替换 `模型ID`；后续策略带 `--previous`。从 `candidates.csv` 查模型名。

```bash
python3 scripts/r4_policy.py priority --release "$REL" --model 模型ID --value 65 --output policy-01.json
python3 scripts/r4_policy.py withdraw --release "$REL" --stage continue128 --previous policy-01.json --output policy-02.json
python3 "$R/job.py" apply policy-02.json
```

前两条在客户机执行，最后一条在挂载机执行。003 等后续累计策略包含之前的操作。重点可以再次升降，按 selector 发布的规则适用于未来新增成员。`defer`/`resume` 使用 `--snapshot` 和选择条件来控制已登记的任务，`withdraw --model 模型ID` 覆盖该候选的将来工作；按 `--stage` 只撤指定阶段，必需父项撤掉后依赖它的未完成子项也会结束。`formal128` 单独控制。对原来仍须完成、只是让路的任务，用调优先级或暂缓/恢复。

显式增加训练量时，`r4_policy.py extend --release "$REL" --snapshot r4-day3.json.gz --stage continue128 --model 模型ID --to-mi 192 --previous policy-02.json --output policy-03.json`。一个父端点对应一个续段和一次独立集评估。384 Mi 从 192 Mi 接续，会跨过当前数据的首个 256 Mi 训练周期。

维护程序是独立累计包。在挂载机执行 `python3 site-update-NNN.pyz --root "$R"`；已开工的 rank 固定本次修订，支持新版挑选器的在线实例可在下一组 rank 启动时选择当前累计版。错误修复可用 `python3 "$R/job.py" retry 短码 --generation 代数`。原始代次及科研配方身份均保留。新的数学含义或不兼容的优化状态应开启新研究身份。
