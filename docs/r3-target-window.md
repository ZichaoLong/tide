# R3 v6 目标站操作

本批在新环境的同一个可写 EFS 上接续全部 466 个正式模型。正式后段配方由目标 NPU 的双开发种子、同站独占计时和冻结质量规则选出。每个模型跑一条 12 Mi 的新 B。466 条正式轨迹封存后，分别用 131,072 个保留 token 独立确认。已有的 186 个原配方 B 用于对照，其余旧 B 已退出派发。Settle 的正式 1 Mi 前缀在目标站从头开始。训练镜像为 `l00580095-torch2.10-cann9.1-r1-arm64:r1`。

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

每个目标实例用相同的前台命令。平台释放实例后，新实例按原账本认领。初始优先 D256-X_reverse、D256-K、K8 及其匹配对照。独占的筛查和条件延长需要同实例容纳候选的全部 rank，短独立项可按 HBM 与热调策略共享。新 B 的 rank 数由目标配方确定。空闲默认 300 秒后实例自然结束。

```bash
exec python3 -B -u /mnt/efs/tide-v6/releases/r3-efs-v6/job.py --run-dir /mnt/efs/tide-v6/runs/r3-ab-v6
```

## 挂卷查询、诊断和收尾

```bash
python3 -B "$rel/job.py" --run-dir "$run" --status
python3 -B "$rel/job.py" --run-dir "$run" --plan --chips 8 16 32 64 100 --tasks-csv remaining.csv
python3 -B "$rel/job.py" --run-dir "$run" --status --task "$task"
python3 -B "$rel/job.py" --run-dir "$run" --drain-session "$session"
python3 -B "$rel/results.py" --run-dir "$run" --output results.tar.gz
python3 -B "$rel/checkpoints.py" --run-dir "$run" usage
```

按需给每条命令传 `--state-dir`、`--checkpoint-dir`、`--results-dir`、`--object-dir`；查结果的 `results.py` 只使用前三项。查看项目优先级用 `--strategy`，按 `--strategy finish --prefer-model 模型 … --fillers off` 热调；导出资源策略用 `--show-policy`，发布修改用 `--set-policy 文件.json`。进程继续完成既有认领。可在两台挂卷客户机同时用 `--probe-share 探测名 --peer 1/2` 和 `--peer 2/2` 检查跨主机排他认领。各实例退出后仍可离线查看或导出。

结果包包含逐模型质量、确认、1,032 条匹配及可独立复核的小记录。接收端解包后运行 `python3 -B results.py --check-dir 解包目录 --require-final`。如需检查故障权重，按发行内 `CHECKPOINTS.md` 用 `checkpoints.py export` 选择任务、代次与 rank。

## 本机窗口与冻结

`window-handoff.json` 列出本机窗口已验收、未完成及退回项，`window-measurements.json` 给出每项峰值和纯训练速度的来源。只接纳能按冻结输入回验的两个开发种子的完整 1 Mi 前缀。本机 1.125 Mi 及工程短窗只用于资源和速度估算。目标站重新执行两个种子的独占筛查。其后若冻结规则要求延长，每个候选先核对目标自身 1.125 Mi 端点的各 rank 状态、曝光量及数据覆盖；与本机锚点的前件完全相符时，可以从 1.875 Mi 的同代完整 rank 组接续，并在目标站测量最后 131,072 个 token。缺件、状态不符或首次恢复失败时，从目标站自身的筛查点继续。目标站新产生的配对计时和验收进度以其 EFS 回执为准。

在本机准备目录运行下列命令，自动从窗口账本筛选可移交的完整项，并带齐目标端用到的数据和权重。两份输入不同的目标发布应在各自的新运行根部署。

```bash
~/r3-window-v6/window pack --output "$HOME/Downloads/tide-r3-efs-v6.tar"
```

## 任务与资源波动

初始空窗口版本有 8,886 个唯一任务 ID，含互斥配方与条件延长。951 个待跑前缀、2,796 个双种子初筛、60～2,796 个延长、466 个已选正式后段和 466 个确认合计约 4,739～7,475 项。目标站读取本机移交的合格开发前缀后，前缀待跑数随之减少。原 280 个未完成的旧 B 已从补位范围剔除。完整具名任务表可从上述 `--plan --tasks-csv` 命令导出。三条优先长链均含相应匹配对照。

按原 batch 回落、必要延长、短项最多两路共享、每实例至多八颗、参考速度持续的初始情景，8、16、32、64、100 卡到全批确认分别约 **109.0、50.5、25.3、17.6、17.6 天**。采用更快的合格配方可缩短长尾。队列在实例上按实际可见的卡数工作，二或四 rank 须由一个实例整组承接。单 rank 的正式轨迹不会随实例增多自动变成多 rank。作业遭回收时，以已发布的所有 rank 同代保存点和排他认领代次为准。全部作业都退出后，需要在平台重新提交相同命令才能增加算力。闲置实例退出可减少空占；至少保有可容纳下一道多 rank 任务的形状。

跨主机共享试验应从两个不同实例或主机同时使用同一个新名称和各自的 peer 序号。若选固定分片，部署到独立的新运行目录，用 `--init --shard 1/N` 初始化，并给各实例固定 `--shard I/N`，一片同时一个写者。不要在已开工的动态账本上切换协调方式。

在目标返回的普通小包之外，需要排查失败时可执行下面的命令。多 rank 精确复现需要同一代的全组权重。确认全部完成前，先以 `checkpoints.py usage` 和共享卷实际配额跟踪用量。`compact` 的预览、应用与滚动整理，以及单 rank 检查方法均在随包 `CHECKPOINTS.md` 中。

```bash
python3 -B "$rel/checkpoints.py" --run-dir "$run" failures
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --rank 0 --output fault.tar
```
