# c945 批次的本机四卡与目标 EFS 操作

适用于已解包的 `c9456142f2f5`。D256-X_reverse mixed9 的两个开发种子、三个配方、正式 B 和封存后的独立确认在本机物理 Device 0–3 执行。其余 465 个模型归目标站。每个模型的比较均使用同站的独占计时。目标站负责签发配方和全批封存。两站分别保存自己的权重，交换带摘要的 JSON 回执。

## 目标站开跑

从华东二交付目录下载本次的 `tide-r3-split-*.pyz`，存为原 EFS 运行根下的 `r3-split.pyz`。将下文的 `/mnt/efs/tide-v6` 换为实际挂载路径。现有镜像、476 个输入、账本与检查点均沿用。有自定义状态、检查点或结果目录的作业，继续传原来的目录参数。

在挂卷裸金属上操作一次。若已经用旧入口启动了仍在跑的实例，先用旧入口 `--drain-session 会话ID` 让在途任务跑完，待会话退出后切换。此前在发现设备阶段已失败的作业可直接切换。固定分片布局的初始化沿用原来的 `--shard 1/N`。

```bash
root=/mnt/efs/tide-v6
run="$root/runs/r3-ab-v6"
job() { python3 -B "$root/r3-split.pyz" --run-dir "$run" "$@"; }
job --init
job --ownership multiscale_timed-d256-x_reverse-mixed9-e7d7132220
```

归属应为 `local-npu`、代次 1。重复初始化可接续。如果目标站已认领过这个特定模型，入口会报告冲突的任务 ID 并保留原件，应带回这条信息复核。其他模型已有的认领与结果继续在原账本中生效。

每个动态认领的 ModelArts 实例填写同一条前台启动命令。

```bash
exec python3 -B -u /mnt/efs/tide-v6/r3-split.pyz --run-dir /mnt/efs/tide-v6/runs/r3-ab-v6
```

获配容器内给命令加 `--devices` 可单独查看 910B1 映射与逐卡 HBM。挂卷裸金属用 `job --status` 查进度，`job --status --task "$task"` 查任务。用 `job --plan --instances 4 2 1 1` 预演实际实例组合。预演分别给出目标站和本机四卡的工作量，跨站交接发生时间取决于实际传送。实例持续无可运行任务时按 `--idle-exit` 自然退出，默认 300 秒。收到新回执后可用同一命令重新加入。

## 两站递交结果

本机运行根为 `~/r3-window-v6/local-npu`。在本机定义以下快捷命令。目标站继续使用上面的 `job`。

```bash
localroot="$HOME/r3-window-v6/local-npu"
localjob() { python3 -B "$localroot/job.pyz" --run-dir "$localroot/runs/r3-ab-v6" "$@"; }
localjob --status
```

每次在发送站用新的文件名导出，将文件复制到接收站后导入。每份默认包含发送站截至当时的全部已接受回执。重复导入同一文件会跳过已收回执。文件可经 OBS 或获准的传输通道中转。

| 时点 | 发送站命令 | 接收站命令 |
|---|---|---|
| 本机初筛完成，有条件延长时也可追加 | `localjob --exchange-export local-dev-01.json.gz` | `job --exchange-import local-dev-01.json.gz` |
| 目标站已选方，或有匹配对照的新证据 | `job --exchange-export target-recipes-01.json.gz` | `localjob --exchange-import target-recipes-01.json.gz` |
| 本机完成所选配方的 12 Mi 正式端点 | `localjob --exchange-export local-formal-01.json.gz` | `job --exchange-import local-formal-01.json.gz` |
| 466 个正式端点齐备，目标站已生成 `results/cohort.json` | `job --exchange-export target-seal-01.json.gz` | `localjob --exchange-import target-seal-01.json.gz` |
| 本机完成独立确认 | `localjob --exchange-export local-held-01.json.gz` | `job --exchange-import local-held-01.json.gz` |

如果目标端尚需延长测量，重复前两步。认领循环每轮读取已导入的证据。在本机用 `systemctl --user is-active tide-r3-local-npu-03` 查看服务。如果已空闲退出，导入后执行 `"$localroot/start"` 接续。配对开发使用 0–3，单独接续所选正式配方或确认时，启动器按所需的 1、2 或 4 颗芯片申请。目标实例已退出时，可在挂卷裸金属导入并推进封存，随后按就绪任务重新启动实例。两站准备好数据的先后顺序可以不同。

## 导出和验收

在挂卷裸金属导出当前小包，可随时导出部分结果。

```bash
job --results --output r3-results.tar.gz
```

带回 tar 和同名 `.sha256`。检查传输摘要、解包，在接收端用已核验的更新入口，或用结果包内随附的相同入口重算。

```bash
sha256sum -c r3-results.tar.gz.sha256
mkdir -p r3-return
tar -xzf r3-results.tar.gz -C r3-return
python3 -B r3-return/field.pyz --results --check-dir r3-return --require-final
```

验收中期快照时去掉 `--require-final`。最终应有 466 个正式端点、466 次独立确认和 1,032 条匹配。按需取证仍使用原发布的 `checkpoints.py`。本页可在任一客户机用 `python3 r3-split.pyz --guide` 读取。
