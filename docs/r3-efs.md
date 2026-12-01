# 在共享 EFS 上接续 R3

## 取得训练镜像

镜像仓库名为 `l00580095-torch2.10-cann9.1-r1-arm64`，版本标签为 `r1`。本机文件在 `~/Downloads/l00580095-torch2.10-cann9.1-r1-arm64.tar`。华东的账户别名为 `east`（`cn-east-4`），对象前缀为 `east:/tide-learning-lab/images/`。同目录的 `.tar.sha256` 可供下载后核对。镜像包 10,173,798,400 字节，SHA-256 为 `ee8abd8f4503ce5ae8849b8539e4870f8f56fef61d610d71563c9128764f9a19`。

在可访问所配各区的 maflow 客户机执行：

```bash
name=l00580095-torch2.10-cann9.1-r1-arm64.tar
maflow fs cp "east:/tide-learning-lab/images/$name" "$PWD/$name" --control east --verify sha256 \
  --sha256 ee8abd8f4503ce5ae8849b8539e4870f8f56fef61d610d71563c9128764f9a19
docker load -i "$name"
```

当前 maflow 创建文件操作时可能遍历账户配置中的其他 OBS 账本。只有华东可达时，也可以直接从已安装的 maflow 调用其同一账户的 OBS 下载器。在准备保存镜像的目录执行下列命令，文件按远端版本分段读取，并在摘要通过后落名。目标文件已存在时，先核对现有文件。

```bash
python3 - <<'PY'
from pathlib import Path
import shutil, sys
sys.path.insert(0, str(Path(shutil.which("maflow")).resolve().parent))
from ma_obs import Store
name = "l00580095-torch2.10-cann9.1-r1-arm64.tar"
Store.named("east").download("tide-learning-lab/images/" + name, Path.cwd() / name,
    sha256="ee8abd8f4503ce5ae8849b8539e4870f8f56fef61d610d71563c9128764f9a19")
PY
```

镜像包内部 RepoTags 与 OCI 引用都采用上述仓库名和标签。模型层和配置沿用已验证的 PyTorch 2.10.0、torch-npu 2.10.0.post4、CANN 9.1 和独立的 `/opt/maflow-native` C++/LibTorch 2.12。镜像清单摘要为 `sha256:99442d9e494fd9b7c7dd0c666c2598bcd076cf3084429a5f0967d4b6b1472c7f`，配置 ID 为 `sha256:4a0866e8bc122e68c86efd2098638830fad9f056912b5a4446b3c86ea112cdfb`。

**让 ModelArts 显示这个名字。** 若控制台从文件导入并提供“镜像名称”字段，填写 `l00580095-torch2.10-cann9.1-r1-arm64`，版本填 `r1`。若从 SWR 注册，登录目标 SWR 后执行：

```bash
image=l00580095-torch2.10-cann9.1-r1-arm64
target="$SWR_HOST/$SWR_ORG/$image:r1"  # SWR_HOST、SWR_ORG 填目标区地址和组织
docker tag "$image:r1" "$target"
docker push "$target"
```

在目标工作空间的训练镜像管理页，用这个完整 SWR 地址登记私有 AARCH64/Ascend 镜像。已有 maflow 训练镜像注册实现按目标组织和仓库名查询，再校对版本、完整 `swr_path`、`PRIVATE`、`ACTIVE` 和镜像摘要。若导入工具重新编码了清单，先在 SWR 核对配置及各层摘要与发布镜像一致，再复核登记信息。用户负责在目标账户上传和登记；OBS 中的镜像 tar 只负责运输。

## 解包与启动

训练镜像独立于本批。初次准备时，把 `~/Downloads/tide-r3-efs-v1.tar`、`~/Downloads/tide-r3-efs-v2-update.tar.gz` 和各自的 `.sha256` 带到目标客户机。下面假设共享卷挂到 `/mnt/efs`。v1 提供 929 个输入对象，v2 更新包提供新的发布目录和独立运行清单。已经解开 v1 时，直接执行第二段。

```bash
sha256sum -c tide-r3-efs-v1.tar.sha256
mkdir -p /mnt/efs/tide
tar -xf tide-r3-efs-v1.tar -C /mnt/efs/tide
```

```bash
sha256sum -c tide-r3-efs-v2-update.tar.gz.sha256
tar --keep-old-files -xzf tide-r3-efs-v2-update.tar.gz -C /mnt/efs/tide
python3 -B /mnt/efs/tide/releases/r3-efs-v2/job.py --run-dir /mnt/efs/tide/runs/r3-ab-v2 --verify
```

**每份作业、每个实例均使用同一条前台启动命令。**

```bash
exec python3 -B -u /mnt/efs/tide/releases/r3-efs-v2/job.py --run-dir /mnt/efs/tide/runs/r3-ab-v2
```

容器使用镜像自带的 PyTorch Python。界面要求选择代码目录时，可以把完整的 `releases/r3-efs-v2/` 放到平台的 Use Job Dir 下，以该目录的 `job.py` 启动。若把导入对象单独放置，加 `--object-dir /挂载路径/objects/sha256`。v2 从原交接起点开始；已经投入运行的 v1 有自己的账本和检查点，应继续用 v1 领取并导出该批证据。两个版本各自的运行目录与发布摘要绑定。

| 路径 | 用途 |
|---|---|
| `releases/r3-efs-v2/` | 可执行程序、固定 runq、冻结基座与实验代码、最终名录、准入、旧端点、派发范围 `policy.json` 和校验清单 |
| `objects/sha256/` | 数据、父权重、导入检查点和较大的共享证据。929 个去重对象，共 102,986,949,895 字节 |
| `runs/r3-ab-v2/manifest.json` | 批次、截止和发布摘要 |
| `runs/r3-ab-v2/state/` | 会话心跳、任务每代认领与裁决，各模型冻结配方 |
| `runs/r3-ab-v2/checkpoints/` | 分尝试工作区、训练日志、检查点与原配方的完整结果和验收 JSON |
| `runs/r3-ab-v2/results/` | 作业身份、接受回执、全批确认名单、最终的新 B 结果 |

分盘时从第一次启动起指定 `--state-dir`、`--checkpoint-dir`、`--results-dir`，后续实例使用相同共享目录。每个目录有独立身份。runq 的 WAL、实例队列、冻结输入缓存放在实例自己的临时文件系统。

v2 必做校准、466 个模型的新 B 和逐模型独立确认。原配方 B 已有的 186 项直接计入原配方结果。余下 280 项按冻结预测划分，142 项单 NPU 且预计剩余不超过 12 小时的任务可补位，69 项较长 NPU 和 69 项 CPU 移出派发范围。12 小时只用于入选；运行时间仍受整批截止和实际资源影响。NPU 训练仍需要主机线程和 RAM。原配方覆盖范围随补位实际完成量报告。

派发按确认、已选方的正式后段、其余校准/前缀、原配方补位排序。必做工作的同级排序优先预计耗时较长的模型，正式后段有配对实测时采用该预测。2/4 rank 任务必须在同一实例有足够芯片后才认领；能容纳整组的实例可等待已有工作腾出位置，其他实例在此期间仍能先认领。较小实例继续承接适配的任务。每项的 batch 和 rank 数由冻结候选及选方决定。全体确认后即写 `final.json`，各实例停止补位，已经启动的补位任务可自然结束。期间可用 `--status` 查看每个认领的最近心跳和可见的 token 进度。

## 查看与定向接续

```bash
job=/mnt/efs/tide/releases/r3-efs-v2/job.py
run=/mnt/efs/tide/runs/r3-ab-v2
python3 -B "$job" --run-dir "$run" --status
python3 "$job" --run-dir "$run" --list
python3 "$job" --run-dir "$run" --task "$task_id" --resume-from "$checkpoint"
python3 "$job" --run-dir "$run" --drain
python3 "$job" --run-dir "$run" --refill
```

`--task` 限定本实例的工作，`--resume-from` 可省略。原生任务接受与最近授权代次 SHA-256 相同的检查点文件；分段任务接受相同绑定、曝光、覆盖和 rank 摘要的恢复清单。普通重建的作业只需原启动命令。排空让在途任务完成；恢复补位后可以重新启动实例。默认连续 300 秒没有可承接工作且本实例无在途任务会退出，可用 `--idle-exit 秒数` 调整。连续两次任务执行错误记录为阻塞，原始诊断位于相应尝试的 `rank-*.log`。其他任务继续运行。

## 从 EFS 带回结果

在能读取 EFS 的客户机执行。Python 只读运行记录，输出位置取客户机当前目录。中期和收尾均可运行，每次使用新文件名。v1 的运行目录为 `runs/r3-ab`，同一个收集器支持这两种发布。也可以单独携带 `tide-r3-results.py` 并用它替换命令中的 `results.py`。分盘部署时传入与作业相同的三个目录参数，Use Job Dir 或其他布局可传 `--release-dir`。

```bash
root=/mnt/efs/tide
name=r3-results-$(date -u +%Y%m%dT%H%M%SZ).tar.gz
python3 -B "$root/releases/r3-efs-v2/results.py" --run-dir "$root/runs/r3-ab-v2" --output "$PWD/$name"
du -h "$name"
```

把生成的 `.tar.gz` 和同名 `.tar.gz.sha256` 通过目标环境允许的渠道带回。在接收端执行下面的命令，将第一行替换为实际文件名。

```bash
name=r3-results-实际时间.tar.gz
sha256sum -c "$name.sha256"
tar -xOzf "$name" summary.json | python3 -m json.tool
mkdir -p "${name%.tar.gz}"
tar --keep-old-files -xzf "$name" -C "${name%.tar.gz}"
```

| 包内文件 | 可以回答的问题 |
|---|---|
| `summary.json`、`comparisons.json` | 导出时间区间、正式或中期状态、已确认和能配对多少项。逐模型列出原配方与新配方的选择集 NLL、两者差值及独立确认 NLL。缺失一侧时差值为 `null`。 |
| `results/accepted/`、`results/cohort.json`、`results/final.json` | 分段 NLL、训练量、覆盖、计时、HBM、rank、确认集评估与因果检查。后两份在对应门禁通过后出现。 |
| `state/tasks/`、`state/decisions/` | 哪一代被接受，哪些曾重试、失联或阻塞，每个模型为何选当前 batch 与 rank。 |
| `native/<指纹>/` | 每份已接受原配方 B 的完整 `result.json` 和 `project-verdict.json`，包括导入的 186 份。现场原配方从被接受的尝试读取，核对结果 SHA-256。 |
| `release/`、`run/manifest.json` | 发布身份、导入端点、实验与对照名录、Stage A 验收、模型规格、运行截止和 v2 派发范围。 |

包中保留检查点摘要、训练量和评估依据。继续训练、重新推理、追加新评测需要现场 EFS 的权重。日常回传只带表内证据；要追查某次故障再按任务和代次另取 `rank-*.log` 或逐步日志。中期导出覆盖本次扫描可见的裁决；要统计最后一份补位，在作业收尾后再取一次并在接收端核验。

本机从 v1 初始清单实打包约 **5.1 MiB**，含 186 份原配方结果、137 份导入端点及固定元数据。用 40 份与现行绑定一致的真实端点模拟新接受记录（含 1、2、4 rank），压缩包约增加 33 KiB。按数千个分段端点、466 次确认和实际补位数外推，整批通常可按 **10–30 MiB** 安排。现场计时记录、重试代数和原配方结果大小会影响实物，命令输出的 `bytes` 是本次回传的实际字节数。

## 并发、故障与证据

每项任务按名字和尝试代次竞争同一个 `owner.json`。提议文件先完整写入并刷新到文件系统，再通过同目录的排他硬链接发布。每代完成、释放和被接管共用一个 `decision.json` 位置。失联接管前，新作业在自己的单调时钟上观察 120 秒无心跳变化，将最新可核验的原生或全 rank 检查点固化，才竞争旧代裁决并进入下一代。网络分区期间可能产生少量重复计算，旧代迟到的结果无法覆盖新代。状态权威位于共享卷；对已完成任务无需保持客户端在线。

同机进程通常共享 NFS 客户端的目录和属性缓存。跨宿主机各自有缓存，关闭再打开的可见时机、陈旧心跳和重试更值得关注。同一导出的服务端排他创建仍有相同的仲裁语义。当前本机 NFSv3 使用 `nolock,local_lock=all`。独立作业共识依赖服务端原子链接，节点内训练模板与 runq 使用各自节点本地锁。目标存储实现的缓存延迟与故障行为尚无现场实测。

若选择固定分片，在干净的运行目录先执行一次 `--init --shard 1/8`，之后分别用 `--shard 1/8` 至 `--shard 8/8`；8 只是示例。各片的模型按固定预计工时分配，其他作业退出不会改变归属。每片只运行一个实例，确认旧实例退出后再以原分片号重启。此方式使用同目录原子重命名和单片单写者，在没有跨主机排他硬链接的共享卷上也可工作。不同片共享完整端点和整批确认门禁。

原配方保留任务原始字节、路径映射、源代码身份、种子、预算与逐代评估。原来 SIGBUS 中止的一项从已封存的失败证据重建恢复观察，终评通过前保持待办。分段校准复用已验收的前缀与暂停点；旧开发端点保留作质量与恢复证据。涉及速度的配对在同一新站点重新测量，各候选取对应里程碑前相同的 131,072 训练 token 窗口。两枚开发种子、控制关系、1 Mi 前缀、12 Mi 正式曝光和 131,072 token 的独立确认规则继续由冻结计划决定。`--site` 标识同一计时环境；应将可比芯片和软件环境加入同一批。计时包含共享负载带来的波动。[选方与封存实现](../scripts/tide_calibration_rules.py)

## 重作发布

在持有原账本的客户机，以 `python3 -B scripts/r3_efs/export.py --output 新目录 --runq 冻结runq发行目录 --plan` 预演完整清单，去掉 `--plan` 后导出并核对正文。已有 v1 时可改用 `--from-v1 已解包的releases/r3-efs-v1` 替代 `--runq`，从原版逐件校验发布文件，生成 v2 更新包所需的 `releases/r3-efs-v2/` 和 `runs/r3-ab-v2/manifest.json`。共享卷应计入训练期间产生的检查点与日志。

## 本机验收范围

镜像已在本机 `docker load`，并在断网容器回读软件版本。隔离 CPU 作业从 Exchange 的第 49,152 步完成原配方终评。NPU 恢复试验连续执行 46,380 → 46,381 → 46,382 两次更新，每代均将检查点重新读入并核对状态摘要。本机 rootless 容器的 DCMI 查询失败，NPU 测试使用宿主机实读的 `npu-smi` 采样和容器实际映射；目标作业入口默认直接探测作业获配设备。按用户要求停止本机 NPU 后，只完成了一个候选的单种子筛查，缺少同组基线终点，不能据此比较速度。跨主机 NFS 行为、目标驱动以及目标多 rank 实机训练仍无现场验收。[本机验证凭证](evidence/r3-efs-local-qualification-20261201.json)
