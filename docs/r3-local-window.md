# R3 本机 8 Device 校准

本机最多运行 48 小时，窗口从第一次显式开跑算起。准备目录为 `~/r3-window-v6`。开窗前可以核验对象、查看工期和逐项申请。镜像已经按本批的 Docker config 摘要绑定。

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

控制器和截止收尾由用户 systemd 管理，rank 通过账户队列运行。退出终端后仍运行。暂停、查看或在原截止前从完整同代断点恢复使用下列命令。

```bash
~/r3-window-v6/window status
~/r3-window-v6/window stop
~/r3-window-v6/window start --devices "$DEVICES"
```

`status` 可在不接触作业容器的情况下读取。第 24 小时按已收回的端点、实测速率、每 rank HBM、待补前件与剩余芯片小时判断是否扩测。默认队列有 106 项。开启 D128-X_reverse 双种子标准初筛及对应对照可用 `window optional on`，撤回后续补位用 `window optional off`。若还需要在本机推进某条延长，在 `tasks.csv` 查该臂的 `tier=anchor` 后用 `window anchor 任务ID`。一项会启用该臂所需前件。失败项可查 `run/attempts/` 的 rank 日志、队列记录与采样，再用 `window retry 任务ID`。沿用同一持久目录时暂停和重启均计入原来的 48 小时。

## 实验清单和工期

`models.csv` 按原配方新 B 后段预计耗时排列 25 个主体，并给出两枚种子的已到位置、所选种子和候选配方。`tasks.csv` 列出本机每个 ID、前件、每 rank 资源、工作量和速率出处，`window.json` 是机器读取的冻结版本。超过 120、144、168、240 小时的唯一主体分别有 25、17、11、2 个。具体安排如下。

| 默认项目 | 数量 | 训练和评估口径 |
|---|---:|---|
| 所需的 1 Mi 开发前缀 | 10 | 8 个主体缺首选种子父权重，K8 与 D256-X_reverse 还各补一个第二种子。已有暂停点续到 1 Mi。 |
| 三臂工程端点 | 78 | 24 个主体各一枚种子，两个原长尾各补第二枚。每个种子的三臂都从同一个 1 Mi 父权重出发。 |
| 标准初筛 | 18 | D256-X_reverse mixed9 及其两个去重匹配对照，各两种子 × 三臂。它的首枚标准窗直接覆盖工程测量。 |

工程窗口给最大 batch 八次优化器更新。一次更新为全局 batch × 128 token，每四次更新跨一个完整文档流边界。最大 batch 16、32、64 的 15、7、3 个主体分别测 16,384、32,768、65,536 个新增训练 token，各臂另测相同的 16,384 个 selection token。标准初筛为 131,072 个新增训练 token。第二档升级增加 18 项。另有 12 个可逐项选择的 1.875 Mi 延长起点，全部启用的估时超出本机预算。

按冻结 A3 速率、八颗持续可用、申请能装下、每项启动五分钟和任务依赖重放，默认预计约 **41.9 小时**；加入 D128 升级约 **45.6 小时**。实测速率为参考的 80% 时分别约 51.5、56.4 小时。届时只带回已经收齐的完整记录。窗口之外的开发、选方和确认由目标站继续。当地的配额、其他进程、HCCL 和高 batch 的显存都会影响完工数。

## 一次带到新环境

本机窗口收尾后执行下面一条命令。输出 JSON 给出准备好的发布根、归档路径和摘要。账本中的失败、缺 rank 等情况可从发布内 `window-handoff.json` 核对；每个采用的训练前缀和计时起点带有来源记录。已完成的工程读数用于预约和工期先验，目标站从本批两个开发种子的独占计时和匹配质量完成选方。

```bash
~/r3-window-v6/window pack --output "$HOME/Downloads/tide-r3-efs-v6.tar"
```

将 tar 及旁边的 `.sha256` 带到新环境。可省略 `--output`，让程序按发布摘要自动命名。早于 48 小时取包时选取已经完成并通过核验的部分；之后再取用新的输出文件名和目标根。镜像另行登记，文件为 `~/Downloads/l00580095-torch2.10-cann9.1-r1-arm64.tar`。已经登记同一镜像时只携带运行包。准备阶段另有 `~/Downloads/tide-r3-efs-v6-baseline.tar` 与校验文件，可直接从未做本机校准的起点开工。目标的所有作业只使用选定的一份发布。

现场启动、跨机共享卷检查、调整策略、故障取证和最终小包回传见目标包中的 `FIELD-GUIDE.md`。[目标站手册](r3-target-window.md)

原冻结 tar 和镜像留在 `~/Downloads`。准备目录的 `objects/sha256` 存输入，`run/jobs` 存本机按代次的权重，`run/attempts` 存每次派发的日志与资源读数，`exports` 存校验过的目标发布。同一文件系统内的目标输入以硬链接复用。清理本机窗口前，先在接收端对选定 tar 执行 `sha256sum -c`，并用其 `job.py --verify-all` 回读。需要本机故障排查时另留相应任务和代次。项目长期保留的文档与冻结清单可定位这些副本。
