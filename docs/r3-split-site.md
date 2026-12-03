# c945 批次两站断联运行手册

本批使用原发布 `c9456142f2f5` 和目标站完整运行包 `06`。本机物理 Device 0–3 承担 D256-X_reverse mixed9 的两个开发种子、条件延长、选方、正式 B 和保留集确认。选中 `64/4` 时，本机用四卡跑正式后段；`16/2` 用两卡，`8/1` 用一卡。目标站承担其余 465 个模型，包括另五个有 `64/4` 候选的模型。两个站点可以同时启动，各自推进到终态，只在最后合并一次结果。

## 在目标站开始

在目标平台导入完整镜像。镜像名称填 `l00580095-torch2.10-cann9.1-910b-r2-arm64`，标签填 `r2`。使用相同账户配置的另一台客户机可以从华东二下载。在一个有足够空间的目录执行。

```bash
name=l00580095-torch2.10-cann9.1-910b-r2-arm64.tar
maflow fs cp "east:/tide-learning-lab/images/$name.sha256" "$PWD/$name.sha256" --control east
maflow fs cp "east:/tide-learning-lab/images/$name" "$PWD/$name" --control east --verify sha256 --sha256 "$(cut -d' ' -f1 "$name.sha256")"
sha256sum -c "$name.sha256"
```

目标站支持从 OBS 拉文件时，服务地址填 `https://obs.cn-east-4.myhuaweicloud.com`，桶填 `meta-intelligence`，目录填 `l00580095/tide-learning-lab/images/`，文件名填上面的 tar 名称。镜像包含通用工具链和官方 910B 算子，实验代码、数据、检查点放在 EFS。若先导入目标机的 Docker，使用 `docker load -i "$name"`。

完整 tar 的 SHA-256 为 `b2804bda8f7804db4647dc47a172c1fe49ca8bd7fcaef387bde34da07b033020`。EFS 会话记录的是这份可导入发布的镜像清单和配置摘要，并核验容器中安装的 910B 内核。目标镜像仓库重新编码清单时可用配置摘要 `sha256:354a19b4bad2f90c46c9580fd7b0145afbe7ad2f701539a7ee23d4158c0410a3` 与源发布核对。

完整运行包为 `tide-r3-efs-v6-target-06.tar`。华东二 OBS 桶为 `meta-intelligence`，目录为 `l00580095/tide-learning-lab/handoff/r3-efs-v6/`，同目录有同名 `.sha256`。包内已有控制器、冻结代码、全部 476 个输入和空白运行清单。将两个文件下载到挂卷机，在新的可写 EFS 目录解开一次。下面各处路径均可按挂载点替换。

```bash
sha256sum -c tide-r3-efs-v6-target-06.tar.sha256
mkdir -p /mnt/efs/tide-v6-06
tar --no-same-owner -xf tide-r3-efs-v6-target-06.tar -C /mnt/efs/tide-v6-06
```

每个 ModelArts 作业使用同一条前台命令，将 `/mnt/efs/tide-v6-06` 换为该容器的实际挂载路径。

```bash
exec python3 -u /mnt/efs/tide-v6-06/releases/r3-efs-v6/job.py
```

首个实例自动创建共享账本并绑定 `target-npu`，本站范围为 465 个模型。后续所有实例使用相同命令，重启也使用原目录。若平台要求单独上传启动文件，使用包内的 `r3-job-06/job.py`，填写 `--run-dir /mnt/efs/tide-v6-06/runs/r3-ab-v6`。在挂卷机可用同一入口加 `--status` 查看进度，或加 `--verify-all` 回读全部输入。

### 目标站怎样测显存

相同模型绑定、实际 batch、rank 数及训练/独立确认路径，在每种芯片、镜像、驱动和分配器环境下共用一组目标读数。第一份真实任务独占卡，使用本机预约作参考，按本站独占卡组实际容量准入。同类首测通过 EFS 协调，其他模型可以并行。四 rank 任务的四张卡须在同一个实例内。

每个 rank 记录进程的分配器峰值和 runq 观察到的进程显存。启动、恢复、训练和验证都计入，整组取最大值。已验收、各 rank 采样完整且没有同卡干扰的独占任务可用于后续共享预约。只恢复到终点、没有实际训练的代次只能抬高峰值。默认预约在实测峰值之上加 10% 或 1 GiB，取较大值。只有原策略允许共享的短任务才会共享。若只有余量装不下，实测峰值本身仍能放入时可独占运行。显式设置的本站预约为下限。

运行中发现超过预约的进程峰值时会在共享卷发布上调依据，按 256 MiB 分档限制写入次数。每次结束都记录可归属的实际峰值。一次经日志确认的共享 OOM 会让该环境和配方的后续任务改为独占。独占的开发候选仍按原容量证据规则选方。正式 B 普通失败累计两次会阻塞该任务并保留现场。查全站看 `job --status` 的 `target_hbm`，查单项用 `job --status --task "$task"` 查看模型各配方的峰值、卡型和任务的实际预约。目标站的真实显存读数从第一份作业开始积累。

若入口显示 `PermissionError`，从日志取出路径和进程的 UID、GID，在容器与挂卷机各用 `id`、`ls -ldn 路径` 核对。作业需要能遍历上级目录、读取程序与输入、共同读写同一账本及检查点。新生成的私有记录通常是 `0600`，跨作业接续时要确认容器在 EFS 上的实际文件所有者身份一致。

进入获配容器可给入口加 `--devices` 查看实际授权的芯片和每卡 HBM。控制器只在同一实例上集齐一个任务需要的 rank。持续没有可执行工作时实例按 `--idle-exit` 退出，默认 300 秒。实例退出与完成本站全部工作是两种状态，挂卷查询的 `final_published` 和终包验收给出本站是否完成。仅获配单卡实例时，已有四 rank 配方仍需等待适合的实例。

### 处理已经出现的 Embedding 失败

现场退出码 1 对应的日志若同时含 `aclnnEmbedding`、`561103` 和 910B 的 `GatherV2AiCore` 动态内核 JSON 缺失，r1 在该卡上缺少相应的 CANN 算子。作业只更换启动脚本无法补齐镜像内核。多个旧作业反复报这一错误时，可先在挂卷机执行以下命令，等待在途任务结束及旧实例退出。

```bash
root=/mnt/efs/tide-v6-06
job() { python3 -B "$root/releases/r3-efs-v6/job.py" "$@"; }
job --drain
job --status
```

解压 `06` 后在一个选择 r2 的获配容器内，可先执行 `python3 -B /mnt/efs/tide-v6-06/releases/r3-efs-v6/job.py --check-embedding`。它只选一张获配卡，将包含重复索引的前向输出及反向梯度与 CPU 期望值核对，打印卡型、物理 ID 和两项 `passed` 后退出。整站排空期间也可使用。正式实例在首次认领前会自行核验 910B 索引及其引用的内核文件。

若选择接续旧账本，可在挂卷机列出退出 rank 日志能确认为同一错误的阻塞代次。回执缺失、日志截断或其他原因可用 `rank-failures`、`failures` 以及原始 rank 日志单独定位。

```bash
python3 -B "$root/r3-job-06/checkpoints.py" --run-dir "$root/runs/r3-ab-v6" embedding-blocked
```

对输出 `matched` 中选定的任务，取其 `generation`、`task` 填入下列命令。若实际设置过整站排空，等使用 r1 的旧实例均已退出后执行 `job --refill`。先用一个 r2 实例在正常启动命令后加 `--task "$task"`，观察该任务越过原故障点。随后可恢复常规作业；执行 `job --retry-embedding-blocked`，一次为其余匹配的阻塞代次登记重试。它按当前现场重新筛选，对已授权的代次跳过，输出 `authorized` 和其他阻塞数。原代次和已有的完成记录保留。

```bash
job --retry-blocked "$generation" --task "$task"
```

## 在挂卷客户机查看或接续

```bash
job() { python3 -B /mnt/efs/tide-v6-06/releases/r3-efs-v6/job.py "$@"; }
job --status
job --ownership multiscale_timed-d256-x_reverse-mixed9-e7d7132220
job --plan --instances 4 2 1 1
```

`exchange.owned_models` 为本站范围，`onsite_endpoints`、`decisions`、`confirmations` 和 `blocked` 分别给出本站端点、配方、独立确认及阻塞。`site_capacity` 和 `sessions` 展示本站实际获配资源。查具体任务用 `job --status --task 任务ID`。`--plan` 用当前站的真实进度预演；另一站的进度在断联期间未知。查询与取回部分故障代次仍可按原 `CHECKPOINTS.md` 在 EFS 就地进行。

本机使用 `~/r3-window-v6/local-npu/job.py` 和同目录 `runs/r3-ab-v6` 查询。本机有一个持久接续服务，等待原四卡会话自然结束，随后用同一账本启用本站独立选方，按任务宽度重新申请 0–3 范围内的物理卡，完成后导出 `~/Downloads/tide-r3-local-final.tar.gz`。查服务用 `systemctl --user status tide-r3-local-offline-handoff.service`；查运行及接续日志用 `tail -n 40 ~/r3-window-v6/local-npu/{controller,handoff}.log`。

## 目标站完成后带回一次

在目标站挂卷客户机执行以下命令，带回 `target-final.tar.gz` 和旁边的 `.sha256`。终包包含逐项结果、选方、独立确认及其核验依据，检查点权重留站。本站仍有未完成的正式或确认时，导出会给出原因，半成品不会发布成终包。

```bash
job --results --require-site-final --output "$PWD/target-final.tar.gz"
```

本机终包由接续服务生成。将目标两文件放到本机当前目录。把源机留存的 `06` 包解到一个独立的工具目录，用其中的验收器回读两站的镜像回执及结果。安装工具只需解包；本机在途作业继续使用自己的运行目录。

```bash
sha256sum -c target-final.tar.gz.sha256
tools=$(mktemp -d)
tar --no-same-owner -xf "$HOME/Downloads/tide-r3-efs-v6-target-06.tar" -C "$tools" --wildcards 'r3-job-06/*'
python3 -B "$tools/r3-job-06/job.py" \
  --merge-results "$HOME/Downloads/tide-r3-local-final.tar.gz" target-final.tar.gz \
  --output merged.json
```

成功时返回 `status=final`、`new_b=466`、`confirmations=466`、`confirmed_relations=1032` 和 `cross_site_relations=3`。`merged.json` 保留每个模型的正式与确认损失、每项匹配的两种差值、两份终包及封存摘要。相同输入可重复校验。

## 科研协议

每站在本站范围内完成同站双种子的质量与速度比较、条件延长、容量裁决和选方。每站冻结自己的全部 12 Mi 正式端点及各 rank 权重摘要之后，使用原冻结评估器，每模型读取 131,072 个保留 token。目标站的 465 个正式端点全部就绪后才开放目标站确认；本机在自己的一个正式端点封存后即可确认。两站均保留封存时的配方。

D256-X_reverse mixed9 与目标站有三条匹配。`dense_total` 和 `dense_active` 指向同一个 Dense 对照，`moe_joint` 指向一个 MoE 对照。站内可观测的匹配照常参与在线排序判断。三条跨站关系在合并时才用两站实际数据重算正式与保留集差值，并按可配对的双种子比较回顾持续排序反转。合并结果中 `cross_site_development.observations` 列出有可比测量的项目；没有配对观测的阶段记为缺测。历史的全批先封存以及运行中交换回执适用于旧入口。
