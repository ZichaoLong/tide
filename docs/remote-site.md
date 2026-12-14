# 远程算力站现场操作卡

## 第一次进站

带入通用镜像、固定输入包 `site-base.zip` 和一个累计程序包。镜像按站点支持的硬件选。将下面的 `/shared/project` 换成本批的可写共享目录。安装可以直接从最新修订开始。

```bash
python3 site-update-002.pyz --base site-base.zip --root /shared/project
python3 /shared/project/job.py check
```

多站分工时，在本站第一次 check 或启动时加 `--site 站名`。可同时给 `--state-dir /shared/state --checkpoint-dir /shared/attempts`。一站独有的名字会自动选取。运行实例使用同一组可写挂载路径。新版 locations.json 相对安装根登记目录，挂载机将同一棵目录挂在别处也能读取。状态或检查点单独挂载时，给挂载机命令加上对应的 --state-dir 或 --checkpoint-dir。

同一 UID 可直接开工。多个已获授权的 UID 共同写一批时，先在本批空目录配置正确的共享组和 setgid 2770，独立的状态、检查点根也按此配置。只有属主写、组员只读时可用 2750。账本、摘要、检查点的组权限从预备好的根继承。已有私有目录需由属主核对原数据与权限。

若需确认镜像中的关键算子，可用 `job.py check --probe python3 probe.py` 执行应用自带的最小探针。在新的文件系统上，可在**两个不同宿主**同时运行 `job.py check-share --round first --wait 120`。PASS 表示双方看到了同一个赢家、原子替换、跨进程锁互斥和持锁者被硬杀后的释放。SAME_HOST 表示两名参与者在同一宿主。WAIT 表示另一参与者未在时限内就绪，重测时双方改用同一个新 round。已经完成或超时的轮名不能复用。每个参数都加在 `python3 /shared/project/job.py` 之后。

## 提交作业与查进度

每个可独立增减或重启的作业都填同一条启动命令。在多实例作业中让每个实例各启动一次。入口根据获配设备加入工作集。

```bash
python3 -u /shared/project/job.py
```

平台追加的 `--data_url`、`--train_url`、`--ckpt_url` 可随命令传入。实例本地盘承载节点队列，共享卷承载跨实例账本、业务回执和检查点。新实例可接手在别处排队、自己已具备整组资源的任务。所有 rank 就绪时，开工与转交竞争同一代次。已开工任务在失联后按它自己的恢复约定接续。现场资源紧张时仍可使用工作集声明的同卡共享、宽任务保留和可恢复补位。实例无在途任务、无保留卡组，默认空等 300 秒后退出，可用 --idle-seconds 调整。正常退出时说明本站全部完成、余项全部阻塞，或本实例空退而本站仍有工作。若平台需要按退出码识别全站余项均已阻塞，可加 --fail-on-blocked，此时返回码为 3。

同时声明 CPU 与 NPU 配方时，无卡节点自动执行适合它的 CPU 工作，有卡节点可接获配设备能执行的任务。可给同一启动入口加 --cpu-only。纯 NPU 工作集无授权卡或已获配设备却无法解析时，查 startup。

| 在挂载机要看什么 | 执行 `python3 /shared/project/job.py` 后接 |
|---|---|
| 可手抄的一行，含最近作业增减、当前缺的卡组、待恢复、已交还与待确认 | `status --brief` 或 `brief` |
| 本站完成数、阻塞数、近期实例和观察到的空卡 | `status` 或 `status --json` |
| 谁在计算、谁仍排队、近期是否有步骤或 token 推进 | `running` |
| 当前阻塞的业务错误 | `errors` |
| 跨全部页面汇总本代的错误原因、数量和样例 | `errors --by-reason` |
| 最近一次启动故障，含修订、会话和原因 | `startup` |
| 待领原因、最低修订、单任务或过去一次失败 | `task 短码` 或 `task 短码 --generation 2` |
| 安装修订、实现身份和 runq 版本 | `version` |

快查可在只读挂载执行。一行中的卡组按「节点数×每节点最少卡数」统计依赖已满足、只有 NPU 配方的待领项。观察为空闲只来自近期节点样本。调度器收齐该代每个参与节点的 worker 终止回执，才计入已确认交还；失联节点标为待确认。最新作业事件记录入口正常加入或退出，平台强停可能只留下心跳过期。短报有采样时间，大批实例共用一份更新。`running --page 1`、`errors --page 1` 查看下一页，`--json` 返回结构化数据。心跳序号推进表示实例仍在报告，训练进度看步骤和 token。实例销毁后，原始设备表、路径、UID/GID 和 join 日志仍在 state/startup；业务原件在对应尝试目录。全面复核时，`rebuild` 从权威账本重建快查索引，`verify` 逐文件读取并校验固定输入与当前程序。

## 报错与更新

当前源码打包的 `job.py retry` 提供按原因重派菜单。输入屏幕上的组编号，核对清单后按一次 `y`。已知原因可用 `job.py retry --reason coordinator_start_timeout`。脚本或 agent 可用 `errors --by-reason --json` 读取分组，或用 `retry --reason 原因 --yes --json` 对此次调用观察到的匹配代次执行一次。交互选择和确认复用同一清单；每次新调用重新采样。错误原因来自同代回执，互相冲突的证据单列。执行只持有单项提交所需的写锁。单任务仍支持 `retry 短码 --generation N`。**已部署的 R4 004** 在 `job.py` 旁放一个文件即可使用同一菜单。[004 挂载机用法](r4-field.md#在-004-按原因批量重派)

手抄一行故障即可，例如 `rev=5 K1 32/4 g2 r0 backward OOM need=6.97GiB free=2.44GiB`。长任务名会显示 t- 开头的短码。本机打包时生成的 task-map.json 与目标端 base/task-map.json 相同，可据短码查回完整任务名、归属和配方。需要原始日志时再按任务、代次和 rank 定位。若共享卷连写入都失败，从平台日志读 SITE 行。

装新累计包只需下面第一行，可跳过从未安装的版本。滚动批次在一代训练的第一个 rank 开工时，把同代所有 rank 固定在兼容的不可变程序目录。安装新程序后，正在计算的代次继续使用原程序，新开工的代次立即选新版。每个实例本身的 runq 执行器版本固定到该次启动。固定批次继续按实例固定程序版本。安装时会先用新程序核验本批身份与工作集。拒绝激活时原 job.py 可继续用，从安装输出或 startup 抄回含 current / incoming 的一行即可。第二行只在决定重试一个已阻塞的任务时执行，代次取自 errors。

```bash
python3 site-update-002.pyz --root /shared/project
python3 /shared/project/job.py retry 短码 --generation 2
```

滚动批次重派到具备同代程序选择能力、科研实现身份相同的实例；固定批次按最低程序修订重派。可按需用同一作业启动命令加入新实例。诊断代次的产物和新检查点留作排查，正式重试从原可恢复点接续。普通训练利用已有标量。可在任务 metadata.diagnostic 登记专用 argv、seconds、steps。同族、同实现、同配方的 OOM 或数值异常可追加一次有墙钟上限的诊断代次。排队转交会把同一个诊断命令、预算和最低修订交给获胜代次。若诊断运行后失联，保留现场，由正式重派决定下一步。应用读取 TIDE_SITE_DIAGNOSTIC_STEPS 在安全边界执行步数限制，通用执行器兜底限制时间。

## 滚动批次的增补、排序与撤项

同一站内的实例共用一个可写 POSIX 工作集。实际占用变化时可增减作业，各实例仍执行同一条 `python3 -u /shared/project/job.py`。训练端使用该代已经完成的全 rank 检查点恢复。运行进程每轮检查已就绪的科研决策，实例空退前再查一次。当前清单收齐但仍可增补时，状态显示「当前清单已收齐，仍可增补」。以后有新工作时，可再以同一命令开作业。

在发布机写一份本次变更，例如：

```json
{
  "prioritize_where": [{"where": {"model_id": "candidate-A"}, "priority": 50}],
  "withdraw_where": [{"model_id": "candidate-B", "stage": ["continue128", "formal128"]}]
}
```

构建者提供真实候选和阶段名。`add` 接受完整的新任务列表，`priorities` 是任务名到整数的映射，数值越高越优先；`defer`、`resume`、`withdraw` 接受任务名列表。暂缓一个在运行的任务需要该任务已声明合作保存。撤项会停止在途代次，已完成的科研证据保留。任务撤项后，后续发布沿用该决定。需要重试阻塞项时用 `retry 短码 --generation N`。

上述两个 `*_where` 操作按科研元数据匹配候选、阶段、cohort 或 line。一个对象中的条件同时成立，数组中的值满足其中之一即可。撤整个候选时只写 model_id。规则作用于已登记和尚待决策的新段。调整重点可再追加一条排序规则，最后一条匹配的优先级生效。同一步中直接按任务名指定的优先级优先。每一步都给出原始任务名或明确的条件；现场短码查回完整名用 `task 短码 --json`。

```bash
python3 scripts/pack_site.py --policy change-1.json --compatible-with export/site-update-001.pyz --output policy
python3 scripts/pack_site.py --policy change-2.json --previous-policy policy/site-policy-001.json --compatible-with export/site-update-001.pyz --output policy
python3 /shared/project/job.py apply site-policy-002.json
python3 /shared/project/job.py apply site-update-003.pyz
```

多站时打策略包加 `--site 站名`。只需带最新累计策略包，它携带从第一步起的变更历史。站点校验基线、归属和摘要，逐步提交并返回策略序号、runq 修订、内容摘要。重放已有步骤会取回原回执；同号不同内容会报冲突。旧策略迟到时已发布的撤项和新排序继续有效。程序包独立累计，初次安装需要固定大输入，之后可用 `apply` 或直接运行新 pyz。旧版程序迟到时返回 `stale` 和当前修订。程序回执在安装根 `release-receipts/`，策略回执在共享状态 `site-policy/`。

## 带回与回收

滚动批次可随时导出快照，也可指定阶段或进行最终封存。两次回传可相隔数日。现场命令从装包机或挂卷机执行，输出路径自行选择。

```bash
python3 /shared/project/job.py snapshot --output /return/progress-01.json.gz
python3 /shared/project/job.py snapshot --stage exploration24 --output /return/stage-exploration.json.gz
python3 /shared/project/job.py seal --output /return/final.json.gz
```

普通快照记录当前分母，各阶段的完成、暂缓、撤项、故障等状态，接受代次的紧凑指标，已发布的科研裁决及累计策略。已完成的行会核对实际执行配方、全部 rank 回执、恢复链和冻结科研字段。阶段快照仍包含全站现状，并要求指定阶段的已登记成员全部接受或明确撤回，且该阶段未来成员的科研裁决已落实。阶段完成按该修订的分母记录。最终封存还检查全站科研裁决和所有余项，随后关闭清单。之后可重复导出最终包。`.json.gz` 自动压缩，命令输出实际字节数和语义内容摘要，可连同摘要带走。检查点、原始日志与大输入留在现场。

在本机准备一个同基线的安装根，执行离线导入。只需要随包 Python 标准库工具；可以使用从未入组、没有训练环境的本机安装副本。

```bash
python3 site-update-003.pyz --base site-base.zip --root /local/r4-site
python3 /local/r4-site/job.py import /return/progress-01.json.gz --output /local/review.json.gz
python3 /local/r4-site/job.py import /return/stage-exploration.json.gz /return/final.json.gz --output /local/review.json.gz
```

同一输出账本可接续导入，重复文件返回新增文件数和任务数均为零。晚到的旧快照保留当时各阶段的覆盖，不覆盖已接受的行。工具会拒绝身份错误、清单分叉、漏项、同一代数值冲突；整次导入成功后才原子发布新账本。校验后的 `tasks` 是可比较的科研记录，`sites` 含最新成员状态，`imports` 保留每次快照的分母。固定批次仍可用 `results --output 单站.json` 和 `merge 单站1.json 单站2.json --output merged.json`。

故障排查先带回 `errors` 或 `task 短码 --generation N` 的短报；有需要再取该代的日志和一个完整组及其回执。核对最终回传、保留所需诊断后，按 `locations.json` 回收本批状态、检查点与程序目录。通用镜像和共享输入按其所有者管理。

## 开发者准备

业务目录只放随本次修订交付的程序和配置。首次基线容纳固定的大输入。工作集遵循 runq.workload.v1，多站可提供 `--owners` JSON 将每条依赖链分给一站。本批需要后续补充任务时在 workload 根声明 `"rolling": true`，使用支持 `batch revise` 的随包 runq。单站初始任务可为空。跨站依赖按已移交的固定输入接续。

```bash
python3 scripts/pack_site.py --spec workload.json --project app --inputs data --revision 1 --output export
python3 scripts/pack_site.py --compatible-with export/site-update-001.pyz --project app --revision 2 --output export
```

生成器从已安装的 runq 导出冻结版本，也可指定 --runq-manifest。第二条适用于已核对科学含义和检查点接续的维护更新。它从旧累计包读取实现身份和基线，逐版登记实际源码摘要，可省去大输入的重新读取。大输入用流式 ZIP64。若目标、算法或检查点语义改变，换一个工作集 id，在新输出目录用第一条命令建立新基线，交付到独立安装根。

普通 Python 或原生程序都在随包应用目录执行。TIDE_SITE_INPUTS 为固定输入根，TIDE_SITE_RESULT 为该 rank 的 JSON 输出。需要科研结果的任务在 metadata.result_fields 列出非空必需字段。可用 metadata.result_equals 核对具体终点，例如 `{"tokens": 4}`，也可用 `selection.status` 这类路径。只验执行的任务声明 `metadata.result_kind = "execution"`。业务退出、现场导出和带回合并都会按冻结声明核对。应用可用 site_metrics.Training 接受已有标量，在普通训练 record，评估时 evaluated，在发布完整检查点前 save(step)，成功终点 save()。训练 NLL 以参与 token 加权，每个窗口按训练步的终点分箱。导入前缀的 token 和步数单列。本站实算的小 batch 前缀计入优化步数，多个 rank 复制同一步时只计一次。全局标量只计一次，单 rank 的尖峰保留 rank。正式结果包含实际 batch、优化步数、计时、里程碑、分段均值与少量尖峰。缺测有显式标记。

发布完整组用 `runq checkpoint FILE --step N`，恢复读取 RUNQ_RESUME_MANIFEST。站点入口默认每项每代保留最近两个完整组，可在任务中指定 checkpoint_keep。加 --pin 可固定故障或科研里程碑。半写组跳过，硬抢占从上一完整组重算。应用如需响应终止信号，应在安全边界主动保存。声明 allow_yield 的 Tide 单芯片借位任务，在完整优化步保存并收到 runq 对当代让位的确认后释放资源。终点已保存、验证或成功回执尚未发布时，恢复代复用完整评估或补评估，再发布可供下游读取的前缀。历史恢复源及中断残片在结案后随批次回收。

Tide 分段训练入口可将冻结模型目录置于 inputs 下，给 `tide_segmented_worker.py 模型相对目录 PLAN_SHA CASE`，rank 和代次由 runq 传入。程序需要冻结任务声明的基座、数据、运行时和适配模块。各 rank 保存真实步骤的指标与原生分片，整组发布。恢复时逐 rank 核对原生元数据。本次演示包用可单独验算的 CPU 小程序验证现场流程。

## 共享卷由一台挂载机统一派发

用 `--coordinated` 打包时，作业入口要求指定挂载机先运行 `job.py coordinator`。授权组的其他挂载机可以查进度、取累计快照。协调主机使用本地私有身份和本机互斥，所有正式代次、策略、检查点与科研结果仍在共享卷。首次启用时先结束旧模式的控制器。R4 的累计 003 用本地脚本直接查看用户 journal、升级和封存回收，见 [003 操作卡](r4-003-start.md)。双宿主验收和短报见 [R4 操作卡](r4-field.md)。
