# c945 目标站操作卡

挂载机与各作业实例共用 `/efs-mi-east4-4/l00580095/tide`。此目录已解开原始 `tide-r3-efs-v6-c9456142f2f5.tar`，内有 `objects/`、`releases/`、`runs/`。目标作业镜像选 `l00580095-torch2.10-cann9.1-910b-r2-arm64:r2`。

**挂载机安装。** 下载当次累计更新的单个 Python 文件。在下载目录执行第一条命令，第二条可核对生效的修订。以后只换安装包文件名，可以直接跳版。

```bash
python3 tide-r3-c945-update-003.py --root /efs-mi-east4-4/l00580095/tide
python3 /efs-mi-east4-4/l00580095/tide/job.py --version
```

**每个作业启动。** 在 ModelArts 填写同一条前台命令。平台若要求上传代码文件，可从挂载机取顶层 `tide/job.py` 上传一次。它会转到同一路径的 EFS 入口。原始 `releases/r3-efs-v6/job.py` 属于冻结材料。

```bash
exec python3 -u /efs-mi-east4-4/l00580095/tide/job.py
```

**挂载机看进度。** 以下命令也可在实例退出后使用。首次开跑前 `pending_protocol.planned_models` 应为 465。首个正常启动的实例绑定 `target-npu` 后，`exchange.owned_models` 应为 465。`program.revision` 是本次查询使用的版本，`sessions` 中各实例的 `program_revision` 是该实例启动时的版本。旧记录缺少这个字段时显示 `null`。

```bash
job() { python3 -B /efs-mi-east4-4/l00580095/tide/job.py "$@"; }
job --status
job --checkpoints rank-failures
job --checkpoints usage
```

在获配 1、2、4 或 8 张卡的 r2 容器中，`job --devices` 列出本作业的卡型、板号 `board`、物理号 `physical`、运行时逻辑号 `logic` 和每卡实测 HBM。910B1 和 910B2 共用入口，单卡作业的板号也可以为 7、逻辑号为 0。新遇到一种卡型，在该实例执行下面的自检。它会先打印选中的卡型和编号，再在这张卡上核对 Embedding 前向和反向，两项都应为 `passed`。

```bash
python3 /efs-mi-east4-4/l00580095/tide/job.py --check-embedding
```

目标站若在启动时遇到 `no explicit physical ID ... (Ascend 910B2)`，挂载机安装本次累计更新，再用同一 r2 镜像重新启动该作业。已正常运行的实例可继续使用各自的程序快照。自检在任务认领前执行，错误见 ModelArts 作业日志。正式作业用上面的前台启动命令，按实际获配卡数调度。首个训练步、首个检查点及显存峰值由现场作业记录。需要核验存储时，`job --verify-all` 会回读 476 个输入。

**再次更新。** 首装返回 `installed`，重复同版返回 `already_installed`，较旧包遇到新版返回 `newer_installed`。回执里的 `revision` 始终是生效版本。已有结果与检查点在原目录接续。兼容更新时，已启动的实例继续用启动时的程序派发 rank，新实例使用新版。若未来的账本格式升级要求排空，按提示等待所列会话自然结束，再重跑原安装命令。安装中断也可重跑同一命令。

**收尾。** 在挂载机执行 `job --results --require-site-final --output target-final.tar.gz`，带回此文件及其 `.sha256`。在有两份终包的客户机用累计更新文件离线合并。

```bash
python3 tide-r3-c945-update-003.py --merge-results tide-r3-local-final.tar.gz target-final.tar.gz --output merged.json
```

途中若需排查，可用 `job --results --output target-partial.tar.gz`。在另一台机器解包后，用同一安装文件加 `--results --check-dir 解包目录` 即可核验。训练权重按需单独取回。
