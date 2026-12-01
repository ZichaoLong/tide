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

本批工作目录和镜像是两个独立的文件。把 `~/Downloads/tide-r3-efs-v1.tar` 及相邻校验文件带到目标存储。以下示例把共享卷挂到 `/mnt/efs`，`/mnt/efs/tide` 作为这次交接的顶层。一次性解包到新目录。

```bash
sha256sum -c tide-r3-efs-v1.tar.sha256
mkdir -p /mnt/efs/tide
tar -xf tide-r3-efs-v1.tar -C /mnt/efs/tide
python3 /mnt/efs/tide/releases/r3-efs-v1/job.py --run-dir /mnt/efs/tide/runs/r3-ab --verify
```

**每份作业、每个实例均使用同一条前台启动命令。**

```bash
exec python3 -B -u /mnt/efs/tide/releases/r3-efs-v1/job.py --run-dir /mnt/efs/tide/runs/r3-ab
```

容器使用镜像自带的 PyTorch Python。无需拉取 Git、安装包、下载数据或提供 OBS 凭据。界面要求选择代码目录时，也可以把完整的 `releases/r3-efs-v1/` 放到平台的 Use Job Dir 下，以该目录的 `job.py` 启动；共享输入和运行清单仍按实际挂载路径传入。若把导入对象单独放置，加 `--object-dir /挂载路径/objects/sha256`。

| 路径 | 用途 |
|---|---|
| `releases/r3-efs-v1/` | 可执行程序、固定 runq、冻结基座与实验代码、最终名录、准入、旧端点、原始计量、证据引用与校验清单 |
| `objects/sha256/` | 数据、父权重、导入检查点和较大的共享证据。929 个去重对象，共 102,986,949,895 字节 |
| `runs/r3-ab/manifest.json` | 批次、截止和发布摘要。入口从既有清单识别运行目录 |
| `runs/r3-ab/state/` | 作业会话心跳、每项任务各代的归属和裁决、已冻结配方 |
| `runs/r3-ab/checkpoints/` | 按尝试隔离的工作目录、训练日志、当前及前一代存档、可跨作业取回的检查点正文 |
| `runs/r3-ab/results/` | 作业身份、接受回执、全批确认名单、最终比较 |

默认路径足以接续。分盘时第一次启动就指定 `--state-dir`、`--checkpoint-dir`、`--results-dir`；后续实例使用相同的共享存储。每个目录有独立身份，换挂载路径时按目录身份确认。runq 的 WAL、实例队列、冻结输入缓存放在每个实例自己的临时文件系统。选择不同卡数的作业时考虑最大的候选需要同一实例上的 4 颗可用芯片；CPU 配方按原后端继续。缺少大作业时可先完成小作业能承接的部分。

## 查看与定向接续

```bash
job=/mnt/efs/tide/releases/r3-efs-v1/job.py
run=/mnt/efs/tide/runs/r3-ab
python3 "$job" --run-dir "$run" --status
python3 "$job" --run-dir "$run" --list
python3 "$job" --run-dir "$run" --task "$task_id" --resume-from "$checkpoint"
python3 "$job" --run-dir "$run" --drain
python3 "$job" --run-dir "$run" --refill
```

`--task` 限定本实例的工作，`--resume-from` 可省略。原生任务接受与最近授权代次 SHA-256 相同的检查点文件；分段任务接受相同绑定、曝光、覆盖和 rank 摘要的恢复清单。普通重建的作业只需原启动命令。排空让在途任务完成；恢复补位后可以重新启动实例。默认连续 300 秒没有可承接工作且本实例无在途任务会退出，可用 `--idle-exit 秒数` 调整。连续两次任务执行错误记录为阻塞，原始诊断位于相应尝试的 `rank-*.log`。其他任务继续运行。

## 并发、故障与证据

每项任务按名字和尝试代次竞争同一个 `owner.json`。提议文件先完整写入并刷新到文件系统，再通过同目录的排他硬链接发布。每代完成、释放和被接管共用一个 `decision.json` 位置。失联接管前，新作业在自己的单调时钟上观察 120 秒无心跳变化，将最新可核验的原生或全 rank 检查点固化，才竞争旧代裁决并进入下一代。网络分区期间可能产生少量重复计算，旧代迟到的结果无法覆盖新代。状态权威位于共享卷；对已完成任务无需保持客户端在线。

同机进程通常共享 NFS 客户端的目录和属性缓存。跨宿主机各自有缓存，关闭再打开的可见时机、陈旧心跳和重试更值得关注。同一导出的服务端排他创建仍有相同的仲裁语义。当前本机 NFSv3 使用 `nolock,local_lock=all`。独立作业共识依赖服务端原子链接，节点内训练模板与 runq 使用各自节点本地锁。目标存储实现的缓存延迟与故障行为尚无现场实测。

若选择固定分片，在干净的运行目录先执行一次 `--init --shard 1/8`，之后分别用 `--shard 1/8` 至 `--shard 8/8`；8 只是示例。各片的模型按固定预计工时分配，其他作业退出不会改变归属。每片只运行一个实例，确认旧实例退出后再以原分片号重启。此方式使用同目录原子重命名和单片单写者，在没有跨主机排他硬链接的共享卷上也可工作。不同片共享完整端点和整批确认门禁。

原配方保留任务原始字节、路径映射、源代码身份、种子、预算与逐代评估。原来 SIGBUS 中止的一项从已封存的失败证据重建恢复观察，终评通过前保持待办。分段校准复用已验收的前缀与暂停点；旧开发端点保留作质量与恢复证据。涉及速度的配对在同一新站点重新测量，各候选取对应里程碑前相同的 131,072 训练 token 窗口。两枚开发种子、控制关系、1 Mi 前缀、12 Mi 正式曝光和 131,072 token 的独立确认规则继续由冻结计划决定。`--site` 标识同一计时环境；应将可比芯片和软件环境加入同一批。计时包含共享负载带来的波动。[选方与封存实现](../scripts/tide_calibration_rules.py)

## 重作发布

在持有原账本的客户机，以 `python3 -B scripts/r3_efs/export.py --output 新目录 --runq 冻结runq发行目录 --plan` 预演清单。去掉 `--plan` 后导出并核对正文。源码、数据、每项入选的输入、分段所有 rank、原正式结果和已消费预算从本机回执或华东存储逐件核对。归档时把输出树中的 `releases/`、`objects/`、`runs/` 一起打包。新位置可以单独提供同一发布的代码目录。容量预算还需加上后续检查点、结果和运行日志；这部分随实际任务增长。

## 本机验收范围

镜像已在本机 `docker load`，并在断网容器回读软件版本。隔离 CPU 作业从 Exchange 的第 49,152 步完成原配方终评。NPU 恢复试验连续执行 46,380 → 46,381 → 46,382 两次更新，每代均将检查点重新读入并核对状态摘要。本机 rootless 容器的 DCMI 查询失败，NPU 测试使用宿主机实读的 `npu-smi` 采样和容器实际映射；目标作业入口默认直接探测作业获配设备。按用户要求停止本机 NPU 后，只完成了一个候选的单种子筛查，缺少同组基线终点，不能据此比较速度。跨主机 NFS 行为、目标驱动以及目标多 rank 实机训练仍无现场验收。[本机验证凭证](evidence/r3-efs-local-qualification-20261201.json)
