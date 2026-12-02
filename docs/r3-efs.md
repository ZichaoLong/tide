# R3 v4 共享 EFS 现场操作手册

当前首次迁出使用 **v5**。[两站运行、调度及回传](r3-hybrid.md)

以下为已有 v4 运行目录及其归档的操作说明。Stage A 已通过。此次接续包括分段校准、新 B、独立确认及短原配方 B 补位。**整批按任务终点收尾，作业可在任意日期启动、停止或重新接入。** 训练和评测仍按各自的 token 数、种子及验收条件结束。平台给单次作业设置的时长或回收策略仍由该平台执行。

首次部署见「取得训练镜像」和「解包与启动」。可把 `tide-r3-efs-v4-guide.md` 和逐项清单 `tide-r3-efs-v4-tasks.csv` 一起带走。更新包内的 `FIELD-GUIDE.md` 与这份独立手册内容相同，末尾附完整检查点操作。[任务与调度](#具体任务与调度) · [工期](#工期与实例规格) · [现场热调](#现场热调与扩缩容) · [故障与接续](#查看与定向接续) · [结果回传](#从-efs-带回结果)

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

准备三件实物及同名的 `.sha256`。镜像在目标工作空间登记一次。基础包 `tide-r3-efs-v1.tar` 为 96.34 GiB，包含 929 个输入对象，共 95.91 GiB。小更新包 `tide-r3-efs-v4-update.tar.gz` 提供完整的新执行程序。首次部署只需基础包加 v4。已经完整解开 v1 的卷可直接加 v4，两版共用 `objects/sha256/`。本机交付目录为 `~/Downloads/`。华东 OBS 的上述下载命令用于镜像，实验包通过目标环境允许的渠道携入。

在能挂载目标 EFS 的客户机执行。下面用 `/mnt/efs/tide` 举例，各实例可用其他挂载路径。按实际账户硬配额和 `df -h` 可用量中较小者确认空间，另外查看 `df -i`。把运输包放在客户机磁盘可避免 EFS 承担第二份基础包。用目标作业和读数客户机都能访问的 POSIX 身份解包。基础对象和运行记录中有 `0600` 文件，父目录可写不能证明不同 UID 能读新文件。实际映射、卷的权限和容器 `ma-user` 身份要相符。

```bash
set -e
root=/mnt/efs/tide
# 首次解包，在运输包所在目录执行。已有完整基础包的卷从 v4 校验开始。
sha256sum -c tide-r3-efs-v1.tar.sha256
mkdir -p "$root"
tar --no-same-owner --keep-old-files -xf tide-r3-efs-v1.tar -C "$root"

sha256sum -c tide-r3-efs-v4-update.tar.gz.sha256
tar --no-same-owner --keep-old-files -xzf tide-r3-efs-v4-update.tar.gz -C "$root"
rel="$root/releases/r3-efs-v4"
run="$root/runs/r3-ab-v4"
job="$rel/job.py"
python3 -B "$job" --run-dir "$run" --verify
```

一个客户机负责首次解包。中断时保留仍在使用的旧发布和运行目录，在新的空目录重新解包、校验，再选用完整目录。已有 v4 时直接核验。一次完整 `--verify` 读取所有输入对象和发布文件。若分盘，将 `--state-dir`、`--checkpoint-dir`、`--results-dir` 传给初始化、运行、状态、结果导出和整理命令。输入对象单独挂载时，给作业及检查点工具加 `--object-dir`。所有作业接入同一组实际目录，挂载根名称可以不同。实例临时缓存、HCCL 所用节点资源与私有 runq 的 WAL 由实例自己负责，`TMPDIR` 应有足够节点本地空间。

v4 使用 `runs/r3-ab-v4`。只要卷上已完整解开 v1 基础包，就能直接加解 v4，共用 929 个输入对象。若手里只有 v3 小更新包，仍需取得并解开 v1 基础包。若旧版已经实际训练过，先用其原账本查状态、导出结果。v4 从冻结迁出点启动，旧版现场新产生的代次和选方不会自动并入。v4 的结果与检查点工具可读取 v1 至 v4 的各自账本。

### 共享挂载与启动命令

动态认领要求同一共享卷对各客户机提供一致的排他硬链接。每代 `owner.json` 和 `decision.json` 分别只有一个获胜者。每个实例先写临时文件并 fsync，再用排他硬链接争用最终文件名。心跳等可替换记录才用原子 rename。即使迟到实例完成了计算，也只有获胜裁决会进入结果。节点每 10 秒更新心跳。新实例用自己的单调时钟观察同一心跳至少 120 秒无变化，先固定可验证的恢复点，再争用旧代裁决并认领下一代。失联两端可能短时重算。

在现场有两个已可用的挂卷客户机时，可先用相同的全新探测名，分别运行下列命令。密码、云 API 和 NPU 均不需要。两条命令需在等待窗口内同时执行。核对输出的主机、boot ID 和三个根目录。不同宿主机各有 NFS 缓存，同一宿主机的两进程只覆盖本机可见性。

```bash
# 客户机一
python3 -B "$job" --run-dir "$run" --probe-share first-01 --peer 1/2 --timeout 90
# 客户机二
python3 -B "$job" --run-dir "$run" --probe-share first-01 --peer 2/2 --timeout 90
```

`dynamic_claims_supported` 表示当次所有参与者观察到各目录的同一排他赢家。`fixed_shards_only` 表示各方能读到原子发布的文件，但至少一个根缺少硬链接。超时需先查挂载、身份和连通性。两端退出后可清理输出列出的本次探测目录。动态模式可先由客户机执行一次初始化和离线查看。

```bash
python3 -B "$job" --run-dir "$run" --init
python3 -B "$job" --run-dir "$run" --status
```

在 ModelArts 选择已登记的私有 ARM64 Ascend 镜像，挂载共享 EFS 为可写。作业界面若要求 Use Job Dir，可放完整的 `releases/r3-efs-v4/`，或者直接使用挂载内的代码。容器启动命令覆盖镜像自带的默认 CMD。**每个独立作业、每个实例用同一条前台命令**，一般无需指定任务 ID、总作业数、服务端或检查点。将路径换成该实例的实际挂载。

```bash
exec python3 -B -u /mnt/efs/tide/releases/r3-efs-v4/job.py --run-dir /mnt/efs/tide/runs/r3-ab-v4
```

镜像 PATH 的首个 Python 在 `/home/ma-user/anaconda3/envs/PyTorch-2.10.0/bin/`。训练入口核对 PyTorch 2.10.0、torch-npu 2.10.0.post4、Python 3.12.3 与 NumPy 1.26.4，按容器可见范围探测 Ascend 芯片。挂卷客户机上的查看和传输工具使用 Python 3.9 或以上及标准库。EFS 运行不需要凭证、GitHub、OBS 输出回调或另装 runq。选用同一可比芯片和软件环境，定制 `--site` 时各作业用相同标识。驱动兼容性及 HCCL 以目标现场首个单 rank、多 rank 回执为准。

若改用固定分片，在尚未初始化的运行目录以 `--init --shard 1/N` 初始化，`N` 填整数。每个实例固定传 `--shard I/N`，一片同时只有一个写者。确认上个实例退出后，再以原片号重启。分片数和模式随布局冻结。某片空闲退出后，若全批确认门禁随后开放，需要让该片的实例再次接入。动态模式可以由任意合适实例接后续工作。

## 具体任务与调度

以下数量来自本次冻结交接点，实际运行用 `--status` 查询。1 Mi token 为 1,048,576 个 token。

| 工作 | 任务数与门禁 |
|---|---|
| 已验收的 Stage A | 344 个 Tide，30 个 Dense、92 个 MoE 去重对照，共 466 个模型、932 个 A3 终点、1,032 条匹配。新环境从这份名录接手。 |
| 小 batch 前缀 | 冻结规格有 964 个显式前缀，13 个已完成且绑定匹配，剩 951 个。其他已有的合格父权重直接作为输入。137 个导入校准端点还包括旧绑定和旧站点的速度证据。 |
| 双种子开发筛查 | 466 × 2 枚开发种子 × 3 套配方，共 2,796 项。各自从 1 Mi 到 1.125 Mi，配原 batch 与两种候选。起点有 1,332 项可直接认领，其余等待对应前缀。 |
| 延长校准 | 1.125 Mi 到 2 Mi，每项新增 0.875 Mi。按现行规则 10 个代表模型先计 60 项，排序争议、未选出更快且合格的配方等可触发更多，完整展开最多 2,796 项。 |
| 新 B 正式训练 | 种子 2026112011，每个模型只执行冻结选方的一条正式后段，1 Mi 到 12 Mi，共 466 项。初始表中有 1,398 个候选任务 ID。不同模型可一边校准、一边正式训练。 |
| 独立确认 | 全部 466 个新 B 终点及配方先封存，随后每模型一次 131,072 token 独立评测、因果与全部 rank 终点核验，共 466 项。 |
| 原配方 B 补位 | 原有 186/466 项完成。剩余 142 项预计不超过 12 小时的单 NPU 请求可补位，冻结预测合计约 453 芯片小时。69 项长 NPU、69 项 CPU 排除。12 小时为入选时的单项预测。补位全做完时，新旧 B 至多可配对 328 个模型。 |

默认策略以确认、已选方的正式后段、校准及前缀、原配方补位为优先顺序。同级必做优先预计较长的模型。配方比较使用同模型、同开发种子、同训练曝光和新站点相同长度的 131,072 token 计时窗，依照两种子质量、速度与对照排序规则选方。每个 rank 独占一个获配芯片，2/4 rank 必须在同一个实例凑齐。能容纳整组的实例可留空等在途结束，小实例继续取可容纳的工作。已开始的任务自然运行。添加或移除其他作业都不需要重启它们。剩余任务的 rank 数由其配方决定，最后一个单 rank 长任务只会用一个芯片。[选方与封存实现](../scripts/tide_calibration_rules.py)

初始可派发候选共 2,425 项，其中 2,283 项必做、142 项补位。预估完成本批需新执行 4,739 至 7,475 项必做工作，故障重试和原配方补位另计。完整 CSV 包含 8,886 行，连同已经完成、未选后段、条件延长和排除项，逐项给出任务 ID、依赖、资源、状态及估算。可在客户机生成或随进度更新，每次取新文件名。

```bash
python3 -B "$job" --run-dir "$run" --list
python3 -B "$job" --run-dir "$run" --plan --tasks-csv "$PWD/r3-tasks.csv" --chips 8 16 32 64 128
python3 -B "$job" --run-dir "$run" --plan --formal-choice largest --candidate-speedup 2 --follow all
```

### 工期与实例规格

从 931 份有实际更新的 A3 结果取逐模型训练速度，从 932 份 A3 终点评估取评估速度。316 个模型来自原站 NPU，150 个来自原站 CPU，这 150 项暂用原速作代理。新站有已接受的同配置筛查、已选正式速度时，规划器优先使用相应计时。下表从冻结起点折算，计入芯片×运行小时，单列可选原配方补位。天数取总芯片时除以芯片数与最长模型依赖链加全批确认门禁两者中较大值。它是给定速率下的乐观工期，排队、启动与释放、检查点写盘、重试、争用和装箱空闲会拉长日历时间。

| 未选方模型的情景 | 必做芯片时 | 最长链 | 8 芯片 | 16 芯片 | 32 芯片 | 64 芯片 | 128 芯片 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 batch 正式、只延长代表模型，大 batch 未获速度收益 | 19,417 | 17.59 天 | 101.13 天 | 50.56 天 | 25.28 天 | 17.59 天 | 17.59 天 |
| 最大 batch 正式、大 batch 墙钟速度 2 倍，只延长代表模型 | 22,211 | 9.57 天 | 115.68 天 | 57.84 天 | 28.92 天 | 14.46 天 | 9.57 天 |
| 最大 batch 正式、大 batch 墙钟速度 2 倍，所有模型都延长 | 28,563 | 9.57 天 | 148.77 天 | 74.38 天 | 37.19 天 | 18.60 天 | 9.57 天 |

多 rank 的最大候选可能用 4 个芯片将单任务墙钟减半，因此每模型更快时，全批所需芯片时仍可能更高。最长链的初始模型是 `multiscale_timed-d256-k-mixed9-fa94f99487`。如果主要耗时来自可并行的任务，可增加独立实例。若增加芯片后 `optimistic_days` 已与最长链相近，优先把相关模型的前缀、筛查和正式后段排到前面。先取同站速度再重估，各芯片数都可按现场供给使用。表中芯片数是所有实例持续可用的总量，现场一块板的芯片数以作业探测为准。

开发及正式每个 rank 申请 4 个 CPU 线程、按配方约 10～60 GiB HBM、20～64 GiB 主存。能提供 4 个有相应 HBM 余量的芯片、16 个线程和至多 256 GiB 可用主存的单实例可覆盖最大组；充分条件取自预约表。多个较小实例可并行处理小任务，多个单芯片作业无法合成一个四 rank 组。初始 1,332 个直接可派的筛查任务含 1,208 个单 rank、62 个双 rank 和 62 个四 rank。

## 现场热调与扩缩容

在能挂载本批 EFS 的客户机上设置命令简写。换客户机后只需填入该机挂载路径。若状态、检查点和结果分盘，在函数里补上首次初始化使用的三个目录参数。

```bash
root=/mnt/efs/tide
rel="$root/releases/r3-efs-v4"
run="$root/runs/r3-ab-v4"
job="$rel/job.py"
r3() { python3 -B "$job" --run-dir "$run" "$@"; }
r3 --status
r3 --strategy
```

| 现在想做什么 | 在挂卷客户机执行 |
|---|---|
| 尽早完成整批 | `r3 --strategy finish`，同级必做优先预计较长的模型，默认允许短原配方补位。 |
| 先拿到一批正式结果 | `r3 --strategy first-results --fillers off`，同级必做先选较短模型，空位留给必做任务。 |
| 先看特定模型 | `r3 --strategy first-results --prefer-model multiscale_timed-d256-k-mixed9-fa94f99487 --fillers off`。可在 `--prefer-model` 后依次放多个完整模型 ID，ID 在 CSV 的 `model` 列中。 |
| 优先整批长链，暂停新补位 | `r3 --strategy finish --fillers off`。已开始的补位可自然结束。 |
| 看当前可认领项、不同芯片总数的预计工期 | `r3 --list`、`r3 --plan --chips 8 16 32 64 128`。如需明细，给 `--plan` 加 `--tasks-csv 当次新文件名.csv`。 |
| 增加芯片 | 在平台新开一个或多个获配 NPU 的实例，每个执行本文同一条前台启动命令，自动从共享队列取适配任务。 |
| 减少芯片，先让一份实例收尾 | 用 `r3 --status` 找到 `sessions` 下的会话 ID，执行 `r3 --drain-session "$session"`。它完成已认领任务后退出。尚在运行时可用 `r3 --refill-session "$session"` 撤回排空。多实例作业在平台侧的资源释放粒度取决于该平台，以作业状态为准。 |
| 全部暂停接单、随后再继续 | `r3 --drain` 写入排空请求后即返回。用 `r3 --status` 查看在途任务逐个结束。恢复时执行 `r3 --refill`，已退出的实例在平台以相同启动命令重新拉起。 |

每次写入的是整套策略。省略 `--prefer-model` 即清空优先名单，省略 `--fillers` 即开启补位。可随时用 `r3 --strategy` 回读。多个客户机同时写入时采用最后一次原子发布的完整设置。每个实例在下次刷新就绪列表时读取它，通常约 10 秒，准备大任务和挂卷延迟会影响响应时间。已认领的任务沿原计划执行。优先模型暂时缺少前缀或合适芯片时，其他可运行项继续推进；四 rank 组在有能力容纳它的实例上可以等候凑齐。模型选方、曝光量和全批独立确认的门禁仍按实验证据执行。

调整前后看同一组模型的剩余工期、正式完成数和 `claimed` 的 token 进度。缺四 rank 当地容量时补合适的实例；卡已有空位且只剩单 rank 长链时，额外空卡可释放。希望先看某模型的结果时可先导出中期包，读 `comparisons.json` 中的 `selected_nll`。全批确认开放后再读 `confirmation_nll`。工期参数 `--chips`、`--candidate-speedup`、`--formal-choice` 和 `--follow` 只生成预测，现场改派使用上表的 `--strategy`。

## 查看与定向接续

```bash
python3 -B "$job" --run-dir "$run" --status
python3 -B "$rel/checkpoints.py" --run-dir "$run" usage
python3 -B "$rel/checkpoints.py" --run-dir "$run" compact --drop-previous
```

`--status` 给出各会话最近心跳、已采样的健康芯片数和 HBM 余量、当前认领与 token 进度、阻塞、待复核模型及正式终态。采样时间用于判断记录新鲜度，硬停作业可能只留下最后的 running 样本。启动命令或镜像初始化在登记会话前失败时看平台启动日志。默认连续 300 秒无适配任务且本实例无在途工作会退出，退出原因记录在 `results/sessions/<会话>/status.json`。按需重开一份同命令作业即可。需要保持等待时可加 `--idle-exit 0`，直至结案、排空或平台停止该作业。

平台强制回收一份作业后，再以相同启动命令接入。可恢复的训练进度取最近完整保存点，其他作业继续派发。计划内缩容可提前在挂卷客户机使用「现场热调与扩缩容」中的单会话排空命令。

单任务准备、执行或验收失败保留代次、原因及可恢复点，连续两次进入 blocked。接管或退出时若无法核对原尝试身份或读取恢复目录，则直接阻塞该项供排查。同实例其他任务继续进行。必要项阻塞会挡住对应模型乃至全批确认，原配方补位阻塞单独计数。先提取证据，纠正挂载、资源等已查明的原因，再按故障 ID 和旧代次授权重试。标记绑定原裁决摘要，重发同一命令具有幂等性，旧证据可查，下一代从可验证的保存点继续。需要改变数学实现或配方时应另行冻结，保留原比较的身份。

```bash
python3 -B "$rel/checkpoints.py" --run-dir "$run" failures
# 把输出的任务 ID 和故障代次代入
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --point none --output logs.tar
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --rank 0
python3 -B "$rel/checkpoints.py" --run-dir "$run" export --task "$task" --generation "$gen" --rank 0 --output fault.tar
python3 -B "$job" --run-dir "$run" --task "$task" --retry-blocked "$gen"
```

一般以通用命令自动接续。特定作业可用 `--task "$task"` 限定范围，原生或分段任务可用 `--resume-from "$checkpoint"` 核对与已授权前驱一致的正文或 rank 清单。在途按 rank 滚动保留当前和上一组。可在挂卷客户机运行 `compact --drop-previous --apply --every 1800`，只回收成功尝试的重复终点和已淘汰滚动点。冻结输入、唯一端点和失败现场仍需空间。独立确认要读正式前缀和正式终点的全部 rank。故障包校验后可在本机用匹配发布的 `checkpoints.py inspect` 和 PyTorch 做 CPU 状态检查。NPU 内核、HCCL、显存竞争的复现需要相应的硬件及并发条件。[保存、整理和故障回传](r3-efs-checkpoints.md)

## 从 EFS 带回结果

收集器在挂卷客户机运行，可随时导出，输出放在客户机本地。源站已有的 186 份原配方结果、现场接受裁决、配方、分段与确认指标、逐模型配对表均可脱离训练检查点复核。正常回传只带结果包和侧边校验文件。故障日志或指定 rank 另包带回。继续推理、追加新评测或精确续训需要保留对应权重。

```bash
name="r3-results-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
python3 -B "$rel/results.py" --run-dir "$run" --output "$PWD/$name"
sha256sum -c "$name.sha256"
```

`summary.json` 的 `status=final` 要求全部 466 个新 B、466 次确认和对应配方通过逐项核对。可选原配方补位仍可能收尾，最后一份完整快照宜在 `final_published=true` 且所有在途认领都结束后导出。在转场、释放算力或结案前只拿到部分结果时，同样带回 `partial` 包、阻塞清单和必要的诊断包。作业退出码或容量不足导致的空闲退出均不能代替全批验收。5.1 MiB 是以往初始快照实测量，完整包按约 10～30 MiB 安排，实际以导出的 `bytes` 为准。

在接收端用数据库之外的文件复核。将 `name` 改为带回的文件名，`rel` 指向接收机解开的对应发布目录。复核 v1、v2 或 v3 时，以 v4 的 `results.py` 运行 `--check-dir`，将 `--release-dir` 指向该包匹配的旧版发布。

```bash
set -e
name=r3-results-实际时间.tar.gz
sha256sum -c "$name.sha256"
out="${name%.tar.gz}"
mkdir "$out"
tar --no-same-owner --keep-old-files -xzf "$name" -C "$out"
python3 -B "$rel/results.py" --check-dir "$out" --release-dir "$rel" --require-final
```

中期省略 `--require-final`。检查器从原配方结果与验收 JSON、各代 owner/decision、接受回执、选方、封存和确认重算 `summary.json` 与 `comparisons.json`。检查 `new_b`、`confirmations`、`paired`、`blocked` 和 `generations.claimed`。差值只对两侧均有有效结果的模型计算。验收完成后可释放计算作业，列明要继续评测或保留的唯一权重，再回收现场存储。

## 本机验收和重作发布

此前本机曾在断网容器核验镜像，通过 CPU 终评及原生 NPU 两代检查点恢复，并获得一个单 rank 筛查端点。本轮审视使用本机 CPU、隔离测试目录、运输包和冻结证据。目标 EFS 的跨宿主机可见性、实际驱动、多 rank HCCL、队列等待、目标 NPU 的速度与峰值，都以目标现场为准。[此前实测凭证](evidence/r3-efs-local-qualification-20261201.json)

在持有 v3 发布目录的开发机，以 `python3 -B scripts/r3_efs/export.py --from-v3 已解包的releases/r3-efs-v3 --output 新目录` 可重作 v4。构建器校验上游文件，在新发布中显式解除执行日期，保留原模型规格和保存点所绑定的计划摘要。原日期仅作为 `study.json` 的 `source_deadline_unix` 和历史规格中的来源记录。认领租约、rank 会合及 HCCL 通信具有各自的故障超时。
