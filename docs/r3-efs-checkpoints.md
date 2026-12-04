# R3 的检查点占用与故障回传

目标站累计版在挂卷机使用 `python3 /efs-mi-east4-4/l00580095/tide/job.py --checkpoints usage`。将 `usage` 换为下文的 `failures`、`rank-failures`、`export`、`compact` 等子命令可对同一运行根操作。[v6 使用手册](r3-split-site.md)

v5 随包提供 `releases/r3-efs-v5/checkpoints.py`，可读 v1 至 v5。下文使用 v5 的运行目录。排查已有故障时，选择该代对应的发布和运行目录。[开发仓库入口](../scripts/tide_efs_checkpoints.py)

## 运行时保留什么

| 阶段 | 保存点与用途 |
|---|---|
| 原配方 B | 本批的原生任务按约 180 秒、恢复后首次参数更新及正常收尾保存。工作目录 `output/checkpoint.json` 指向当前与上一份。每份含模型、优化器、私有状态、数据流、随机状态、步数、token 数及状态摘要。 |
| 分段校准与新 B | 到文档块边界，距上次保存达到 131,072 token 或到任务终点时，每个 rank 各写一份。所有 rank 到齐且 token、覆盖和参数摘要一致，才发布 `resume.json`，上一组为 `resume-previous.json`。部分跨后端多 rank 任务另有 `small-batch-boundary.pt`。 |
| 终点、重试与确认 | 已接受的原配方终点、分段端点，以及中断、重试、失联接管时可恢复的保存点，还会按 SHA-256 固定在运行目录的 `checkpoints/objects/`。一次失败可能沿用上一代恢复点。独立确认读取正式前缀及正式终点的全部 rank，产出评估记录。 |

滚动策略的单位是“一次尝试中的一个 rank”。原子写入新文件、替换索引和固定对象期间会增加瞬时占用。成功、失败、接管的各尝试都有独立目录，运行对象按摘要去重。运行端没有全批字节上限，也没有按年龄清除端点的规则。[原生保存](../pilotlab/worker3.py) · [分段保存](../scripts/tide_segmented_worker.py) · [接管和固定](../scripts/r3_efs/execution.py)

各版共享的冻结输入占 95.91 GiB，其中 915 个检查点对象合计约 95.65 GiB。137 个既有校准端点的 149 个 rank 共约 30.26 GiB，已计入冻结输入。这些校准样本中，单 rank 端点的整组为 14–401 MiB，双 rank 整组约 0.43–1.76 GiB，两个四 rank 端点各约 3.51 GiB。以 3.51 GiB 的组为例，若前后两个保存点大小接近，单次尝试的两个滚动点和一个固定终点就约占 10.5 GiB。数值为原始文件大小，现场峰值随并发和写盘重叠变化。若运输用的基础 tar 也放在 EFS 上，解包后该 tar 会额外占约 96.34 GiB。

规划整批空间时，按同模型 A3 保存点中位大小给每个 rank 计一份新端点，「原 batch 正式、只延长代表模型」估计新增 0.46 TiB，「最大 batch 正式、全部延长」估计新增 0.80 TiB。另计冻结输入、补位、滚动点、失败现场及同时写盘的占用。149 个导入校准 rank 的实际大小与同模型 A3 中位数之比，中位为 1.02，最大为 2.68。运行中用下节的 `usage` 和实际卷配额更新容量判断。

## 查看和回收成功尝试的工作副本

```bash
tool=/mnt/efs/tide/releases/r3-efs-v5/checkpoints.py
run=/mnt/efs/tide/runs/r3-ab-v5
python3 "$tool" --run-dir "$run" usage
python3 "$tool" --run-dir "$run" compact --drop-previous
python3 "$tool" --run-dir "$run" compact --drop-previous --apply
```

`usage` 读文件元数据，列出冻结输入、本批固定对象、尝试中的张量和其他工作文件。同一硬链接 inode 计一次，符号链接不跟随。`checkpoint_filesystem_available_bytes` 给出共享卷可用量，账户硬配额需从存储侧核对。分盘时在子命令前加作业使用的 `--state-dir`、`--checkpoint-dir`、`--results-dir`。导入对象单独挂载时加 `--object-dir`。

`compact` 默认预览。`duplicate_bytes` 与 `retired_bytes` 分别统计拟合并及淘汰的文件逻辑字节，卷上的实际变化可用 `usage` 复查。加 `--apply` 会先核对该次完整终点组的固定对象与拟处理工作文件的 SHA-256，再把成功尝试的重复终点文件原子替换为相对链接，原路径仍可读。`--drop-previous` 还会删除这个成功尝试已淘汰的上一滚动点和切换边界正文。需要保留这些中间状态时省略该选项。核验出错的尝试会列入 `errors`，其他任务继续整理，该轮完成后可重扫。单次执行或定期复查的末轮仍有错误时，命令以非零状态退出。

需要持续控制重复占用时，可在任意一台持续挂卷的客户机执行下列命令。每次扫描后等 1,800 秒再次整理，已合并的终点跳过大文件重读。v4 和 v5 在已有 `final.json` 且本轮扫描未见在途认领时结束。提前结束现场作业后，可用 Ctrl-C 停止周期整理。读取 v1～v3 时，周期整理仍遵从该版运行清单。关掉该命令只会停止后续整理，可随时再运行。

```bash
python3 "$tool" --run-dir "$run" compact --drop-previous --apply --every 1800
```

整理的范围限于账本已接受的那一代。正在运行、重试、阻塞、被接管和已释放的尝试，固定对象、冻结输入以及验收 JSON 都保留。工作副本整理后，各个不同端点的固定对象仍会累积。若需要进一步按阶段回收唯一正文，开发前缀、筛查点要等候选选方已冻结、相关后段和恢复尝试均已结束。正式前缀及各 rank 终点至少保留到对应独立确认通过。故障现场或后续要重新评测的模型应单独保留。这部分生命周期回收需要核对依赖，当前工具只整理成功尝试的工作目录。

## 按任务带回故障现场

在可读 EFS 的客户机中执行，输出文件放在客户机本地目录。`failures` 给出任务 ID、故障代次、原因和该代的工作目录，也包括后续已重试成功的早期错误。将输出中的任务 ID 和故障代次填入命令。

```bash
python3 "$tool" --run-dir "$run" failures
task='替换为实际任务 ID'
gen=1  # 替换为要调查的代次
python3 "$tool" --run-dir "$run" export --task "$task" --generation "$gen"
python3 "$tool" --run-dir "$run" export --task "$task" --generation "$gen" --output fault.tar
```

第一条 `export` 仅预览各 rank 和 `checkpoint_bytes`。默认优先取该代裁决记录的恢复点或接受终点，否则读取该尝试已发布的保存清单。恢复点可能来自前一代。导出指定位置可加以下选项。

| 选项 | 导出内容 |
|---|---|
| `--point none` | 只取日志和元数据。适用于启动时即报错、尚无完整保存点，或希望先看错误栈的情况。 |
| `--point current`、`--point previous` | 明确选该次工作目录的当前或上一份保存清单。 |
| `--point parent` | 分段或独立确认的父检查点。调查确认失败时，可分别取正式终点和父前缀。 |
| `--rank 0` | 只取指定 rank，可多次指定。单 rank 适合检查参数、更新后的状态或优化器。多 rank 同轨迹恢复需要同一保存点的全组。 |
| `--point none --suspect-file 文件名.pt` | 带回该尝试张量目录里的损坏或未发布文件，并记录读到的实际摘要。它在包内单列为 `suspect/`。 |

包中有运行身份、认领与裁决、保存清单、现场已有的任务配置、计划和错误记录。每份 rank、会话 runq 及原生逐步指标日志只取最后至多 256 KiB。正文按摘要去重并在导出时校验。清单仍在滚动而文件已消失时，可重取新快照或选 `previous`。若现场尚未保存，仍可带回日志。将 `fault.tar` 和 `fault.tar.sha256` 一起带回。普通 `results.py` 的全批结果包继续只携带指标、证据和摘要。

## 本机 CPU 排查

接收端先校验并解包。下面用 v5 运行包准备冻结源码，已有对应发布目录时直接使用。v3 故障包配 `releases/r3-efs-v3/`，v2 故障包对应 v2 更新包中的 `releases/r3-efs-v2/`，v1 故障包对应基础包中的 `releases/r3-efs-v1/`。此检查只需发布目录和选出的张量。

```bash
sha256sum -c fault.tar.sha256
mkdir -p fault release
tar --keep-old-files -xf fault.tar -C fault
tar --keep-old-files -xzf ~/Downloads/tide-r3-efs-v5-no-checkpoints.tar.gz -C release releases/r3-efs-v5
"$HOME/llm/tide-learning-lab/.venv-pilot-r3/bin/python" -B "$PWD/release/releases/r3-efs-v5/checkpoints.py" \
  inspect --bundle-dir "$PWD/fault" --release-dir "$PWD/release/releases/r3-efs-v5"
```

`inspect` 按运行发布及模型身份选择冻结的实验源码和基座，在 CPU 上检查文件 SHA-256、完整状态摘要、步数、token 数，以及模型、优化器和私有状态张量的非有限值。对显式带回的 `suspect/` 文件，会校验导出时读到的摘要并报告解码结果或错误。故障发生在两个保存点之间时，保存的是此前完整更新后的状态。重放后续步骤还需要匹配的数据和配方。NPU 内核、HCCL 通信、设备分配或显存竞争问题需要相应的硬件、运行栈和并发条件才能复现。

本机用模拟故障账本验证了两份真实归档。v1 原配方样本的检查点为 8,514,445 字节，CPU 读回 49,152 步、12,582,912 token。v2 双 rank 校准样本只取 rank 1，原始归档包为 218.75 MiB，CPU 读回 4,352 步、1,179,648 token。两份样本都通过状态摘要校验。
