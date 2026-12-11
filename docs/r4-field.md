# R4 目标站操作卡

本卡对应独立的新一批 706 个模型。镜像沿用 `l00580095-torch2.10-cann9.1-910b-r2-arm64` 完整 910B 镜像。上传 `site-base.zip` 和 `site-update-001.pyz` 即可。找一处新建的可写共享目录，保留 R3 的终包。下例的 `/shared/tide-r4` 换成实际 EFS 目录。运行中的不同作业要指向同一棵状态和检查点目录。

## 挂载机安装一次

```bash
R=/shared/tide-r4
python3 site-update-001.pyz --base site-base.zip --root "$R"
python3 "$R/job.py" verify
```

镜像自带的 `ma-user` 可直接启动其 Python。自定义运行 UID 时先确认该 UID 能遍历镜像中的 Python 环境并写共享卷。

安装后 `base/inputs` 是固定数据，`programs/` 是各累计程序，`state/` 是本站账本，`state/attempts/` 默认保存检查点和日志。需要分盘时，在**第一次** `check` 或启动时加 `--state-dir /另一目录/state --checkpoint-dir /另一目录/attempts`，后续沿用登记。挂载机和容器使用相同相对目录结构即可。检查账户配额、实际可写的空间与共享组。仅 706 个模型各留一份 FP32 权重和两份 Adam 槽的理论总量约 71 GiB，两个端点约 142 GiB；开发种子、长程、历史代次、写盘临时文件还会增加用量。

## 作业启动命令

在新卷上，先给两个**不同宿主**的小作业填写同一轮共享卷命令。两边均报 `PASS` 后可用该卷多人争领。`SAME_HOST` 或 `WAIT` 可换新轮名重试。已验证过同一共享卷和相同权限时，可直接进入作业启动。

```bash
python3 -u /shared/tide-r4/job.py check-share --round r4-first --wait 120
```

单卡、2/4/8 卡作业均可填同一条训练启动命令。第一批可先开少数实例，看到 `restore` 成功和家族开工，再追加作业。入口自行发现授权设备、注册、认领、续训。完全空闲一段时间的实例会自行结束，以后用同一命令再开即可。平台附带的 `--data_url`、`--train_url` 等常见路径参数可以随入口传入。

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

每几小时看第一行即可。记下采样时间、清单修订、近期实例/卡、执行、可领、阻塞、待交卡。若大批任务仍可领而健康卡减少，可用同一命令补作业。若只余依赖或阻塞，先看该短码。交卡请求、整组检查点已确认、原进程已离开、下一代已在算，各有不同时间。平台硬抢占从最近完整检查点恢复。训练端最多每 256 次更新存一次，较慢的任务另有约 15–20 分钟的训练计时触发，在完整优化步落盘。最后一次完整保存后的工作可能重算。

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
