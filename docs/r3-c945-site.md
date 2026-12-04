# c945 目标站操作卡

挂载机与各作业实例共用 `/efs-mi-east4-4/l00580095/tide`。此目录已解开原始 `tide-r3-efs-v6-c9456142f2f5.tar`，内有 `objects/`、`releases/`、`runs/`。目标作业镜像选 `l00580095-torch2.10-cann9.1-910b-r2-arm64:r2`。

**挂载机安装。** 下载当次累计更新的单个 Python 文件。在下载目录执行第一条命令，第二条可核对生效的修订。以后只换安装包文件名，可以直接跳版。

```bash
python3 tide-r3-c945-update-005.py --root /efs-mi-east4-4/l00580095/tide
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

**K1 分块试验。** 安装 005 的第一条命令同时完成一次登记。可由 003 直接安装，重复安装会读回相同登记。沿用原运行目录和 r2 镜像，保留所有在途作业和检查点。新启动或自然重启的作业使用 005。挂卷机随时可查看人类可读的摘要。

```bash
job --k1
```

- **保留登记前的正式配方** 表示旧 K1 当时已完成选方，直接沿已有正式链继续。
- **等待新版实例的四张可用卡** 表示 K1 首测需要同一个 005 实例的四张卡。新获配的四卡、八卡作业都可以接，八卡作业的其余卡可接正常任务。一卡、两卡作业继续领取适配的其他任务。所有旧实例都正常续填。若全部实例仍为 003，在有配额时用上方原启动命令开一个四卡或八卡作业即可。相近容量下先给有空位的 910B1 一个短暂机会，随后其他符合条件的卡型也能认领。
- **分块首测已认领** 会给出会话和各 rank 的进度。首次反向、梯度有限且完成优化器更新后，会显示首步成功。`32/4` 指全局 batch 32、四个 rank。开发种子从原始 1,048,576 token 出发，加训 32 步、131,072 token，再评估 16,384 个 selection token。冻结估算约 1 小时 20 分钟、5.3 卡时，现场用实测替换。
- **分块首测通过** 后，此次结果计入六项双种子初筛。另五项用同一分块实现完成 `4/1`、`8/2`、`32/4` 配对，随后按原准则条件延长或选方。每个硬件档保留自己的显存读数。正式训练及最后确认使用独立种子 `2026112011`。登记时若已有可核验且仍可读取的旧 `s2-prefix`，可继承该种子的完整训练状态，否则由新实现训练该前缀。
- **分块首测独占 OOM** 只在完整现场证据覆盖当时正在接单的新版四卡容量档时触发自动回退。`job --k1` 会列出已核验的卡型、出错 rank、该次申请的显存和当时的空闲显存。旧实现以两枚种子的 `4/1` 和 `8/2` 选方，旧四卡的原始记录也可追查。外部争用、打断或缺少首测采样会重试。重复的其他程序错误会显示待诊断，可用 `job --checkpoints rank-failures` 查看。按任务和代次导出现场时，若新旧账本都有记录，按提示用 `--owner 会话ID` 选定一份。已跑的 003 实例可能继续完成旧 K1，登记后的旧决定会单独列出。科学汇总始终只收一条 K1，本站 465 个模型。

首次新版四卡首测优先，其他工作沿用 `job --strategy` 展示的策略。`job --list` 列出本站候选，实际派发还取决于实例宽度、显存和认领状态。

在获配 1、2、4 或 8 张卡的 r2 容器中，`job --devices` 列出本作业的卡型、板号 `board`、物理号 `physical`、运行时逻辑号 `logic` 和每卡实测 HBM。910B1 和 910B2 共用入口，单卡作业的板号也可以为 7、逻辑号为 0。新遇到一种卡型，在该实例执行下面的自检。它会先打印选中的卡型和编号，再在这张卡上核对 Embedding 前向和反向，两项都应为 `passed`。

```bash
python3 /efs-mi-east4-4/l00580095/tide/job.py --check-embedding
```

目标站若在启动时遇到 `no explicit physical ID ... (Ascend 910B2)`，挂载机安装本次累计更新，再用同一 r2 镜像重新启动该作业。已正常运行的实例可继续使用各自的程序快照。自检在任务认领前执行，错误见 ModelArts 作业日志。正式作业用上面的前台启动命令，按实际获配卡数调度。首个训练步、首个检查点及显存峰值由现场作业记录。需要核验存储时，`job --verify-all` 会回读 476 个输入。

**再次更新。** 首装返回 `installed`，重复同版返回 `already_installed`，较旧包遇到新版返回 `newer_installed`。回执里的 `revision` 始终是生效版本。已有结果与检查点在原目录接续。兼容更新时，已启动的实例继续用启动时的程序派发 rank，新实例使用新版。若未来的账本格式升级要求排空，按提示等待所列会话自然结束，再重跑原安装命令。安装中断也可重跑同一命令。

**收尾。** 在挂载机执行 `job --results --require-site-final --output target-final.tar.gz`，带回此文件及其 `.sha256`。在有两份终包的客户机用累计更新文件离线合并。

```bash
python3 tide-r3-c945-update-005.py --merge-results tide-r3-local-final.tar.gz target-final.tar.gz --output merged.json
```

途中若需排查，可用 `job --results --output target-partial.tar.gz`。在另一台机器解包后，用同一安装文件加 `--results --check-dir 解包目录` 即可核验。训练权重按需单独取回。
