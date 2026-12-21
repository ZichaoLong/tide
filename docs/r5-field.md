# R5 现场操作卡

本批标识为 `tide-r5-bef756e404d4`。首次交付是底包 `site-base.zip` 和累计安装器 `tide-r5-010.pyz`。两个文件放在慢机能读到的任意工作目录。在共享卷选一个**独立的新目录**，原有 R4 作业和服务可继续。每批只在一台自管挂载机注册自己的协调器。监控和导出可在同区挂载机执行。

## 先拿回正在运行的 R4

这一项独立，随时可做，不安装 R5。只带 `tide-return.pyz`。优先在读卷快的机器运行。R4 目录只需可读。示例用当前目录下的 tide 代表旧安装。

```bash
python3 tide-return.pyz export --root ./tide --output r4-02.json.gz
```

已有 `job.py snapshot` 或 `seal` 生成的完整原件时，直接转换，不需要访问卷。旧版 small 文件已删去的字段无法补算。

```bash
python3 tide-return.pyz export r4-01.json.gz --output r4-02.json.gz
```

这两种方式任选一种。只带回输出的小表。默认把转换用的完整快照暂存在本机临时区，结束后删除。慢机可用 `TMPDIR` 指向本地空间。原终包请保留。R4 没有记录的中途验证集曲线无法事后补出。

## 初装 R5

先确定容器也能访问同一共享目录。用平台配额页或挂载机核对账号硬配额剩余量和卷剩余量，按两者较小值判断。未设硬配额时按卷剩余。首批检查点估计约 130 GiB，含自动扩项约 257 GiB，另计临时文件、失败代、日志及旧批占用。

下面只改第一行，路径末尾保留独立的 r5 目录。认证、作业资源、容器镜像仍由平台配置。慢机用有 systemd 用户服务的同一账户，服务启用后保留本机的协调器身份文件。沿用现场允许任意容器 UID 共写的专用目录做法，其他使用者也能改写这个目录，仅用于受信任的批次卷。已有共用组且确认 UID/GID 一致时可采用该组的 setgid 目录。

```bash
R=/你的共享卷/你的目录/r5
mkdir -m 0777 "$R"
python3 tide-r5-010.pyz --base site-base.zip --root "$R"
python3 "$R/job.py" verify
python3 "$R/job.py" groups
python3 "$R/job.py" coordinator --install-service
python3 "$R/job.py" service
```

初装检查底包与程序身份，解压时逐文件验摘要。verify 会从卷完整重读，可在快机上做。groups 在协调器首次采样前显示冻结的 536 项初始定义。service 应显示 installed=10、running=10，序号持续增加。刚启动时等首个心跳再看。日志用 `python3 "$R/job.py" service logs`。已有 R4 的服务不会自动停。安装成功后工具和这张操作卡都在 job.py 旁边，外部安装包可移出现场目录。源站保留一份底包。

## 首批作业

容器使用能看到所分配芯片、匹配 CANN 和 torch_npu 的完整镜像。路径用容器内的**绝对路径**。同一个卷换挂载别名可用。平台命令里直接写实际路径，不依赖慢机 shell 的 R 变量。不要配置额外的 OBS 数据下载或代码同步。

新卷、挂载方式或容器权限变化时，可先在两台不同宿主机各跑一次下行，同一轮同名。协调器须在线。两个实例建议相隔小于等待期。失败重试换全新的轮名。通过标志包括跨主机、恢复、忽略未完成组与拒绝旧代。卷锁不承担跨主机互斥。

```bash
exec python3 -u /容器实际路径/r5/job.py check-share --round r5first --wait 1800
```

常规作业全部用同一行。优先拉起两个实例核验设备、读写和恢复，之后批量扩容。1、2、4、8 卡作业可混合。**首批探针一通过，相应组就会自动进入训练**，无需手动切换。全站初始只有 16 项探针可派，单个实例也可以启动。

```bash
exec python3 -u /容器实际路径/r5/job.py
```

训练使用完整窗口，多卡任务在同一实例内组成。作业被平台终止后，原命令重开会注册新会话。已完成的组检查点可恢复，未完成的组会跳过。暂时没有任务时按协调器的工作集和释放回执处理。已自然退出或被平台回收的资源仍要手动重新申请。更新研究计划不会替你创建平台作业。

## 每几小时看什么

小表按依赖和任务配置预先分组。先看 now，再看 groups。组内需要时再查。下列命令在挂卷机运行，重新登录后重设 R。

```bash
python3 "$R/job.py" now
python3 "$R/job.py" groups
python3 "$R/job.py" group E
python3 "$R/job.py" resources
```

- now 看协调器序号和采样新鲜度、空卡、阻塞、近期失联。连续两个读数间隔一分钟。样本超过三分钟先核对服务和时钟。短时空卡、换代或批量失联先看趋势。
- groups 的分母是已登记项，选方会增加它。右侧 Mi 只累加训练段，1 Mi 为 1,048,576 个有效预测目标。已接受量不包含在途进度。分组采样时间是上次有状态变化的时间，协调器是否活着以 now 为准。
- 依赖已满足、可派多、空卡少时，增加实例有用。可派少、等某个门槛时先看具体组。持续有可派任务且空卡超过两成，查卡组、机型、交接和进程进度。
- 日常手抄 now 的短行和目标组一行即可。若有异常，补短码、代次、原因、申请量和剩余显存。没有必要逐条抄正常任务。

```bash
python3 "$R/job.py" now --watch 60
python3 "$R/job.py" handovers --hours 1
python3 "$R/job.py" io --hours 1
python3 "$R/job.py" errors --by-reason
python3 "$R/job.py" errors
python3 "$R/job.py" running
python3 "$R/job.py" startup
```

交接若反复出现已让未接或获准后十分钟没有步号，补 `pace --hours 1`。要查具体训练目录，用 `task 短码`，可加 `--generation 代次`。平台分配失败时先看 startup。OOM、算子缺失和非有限数值须先定位原因。只重派已修复的类别，先预览 `retry --reason 原因码`，确认后同命令加 `--yes`。已离开阻塞的旧代不会再次列为当前错误。

## 每两三天带回

每次用新文件名。export 随时可做，训练继续。主表只取验收代的结果并携带本次成员、未完状态和裁决来源。运行中的 R5 验证点以当代临时读数单列，抢占后可能回退。导出时如果清单刚变更，再运行一次。完整快照的临时空间在执行命令的机器上。需要完整地拿到某个阶段时才用第二或第三行。三行任选其一。

```bash
python3 "$R/job.py" export --output r5-01.json.gz
python3 "$R/job.py" export --through exploration24 --output r5-all24.json.gz
python3 "$R/job.py" export --group E --through long96 --output r5-e96.json.gz
```

through 要求指定阶段当前未撤项的任务都已通过，且对应的自动裁决完成。组过滤限定验收范围，文件仍带回全站累计结果，便于多次导入。E/H 的正式训练和独立确认会等本组实际选中的 A 组对照。日常 groups 按模型所属组计数，共用对照仅计入 A。撤项、未匹配、空缺角色和完整性分别记录。只带回生成的 .json.gz。日常不搬检查点、源码或日志。

## 加任务、让位、更新与收尾

收到累计策略时在**自管慢机**运行。已应用的前缀会跳过，同号不同内容会拒绝。优先级是调度依据，暂缓保留进度供恢复，撤项永久移出这条任务，依赖撤项的未完成后继会被撤项。不要用撤项代替让卡。

```bash
python3 "$R/job.py" apply site-policy-001.json
```

将来的同批累计程序只运行 `python3 新安装器.pyz --root "$R"`。兼容更新可跨中间版，服务管理器负责切换，已开工的代次保留其版本。初装和更新均不得把 R5 安到 R4 目录。权限异常先核对上级目录可穿越和两端看到的路径。必要时在慢机或同区有权限的挂载机执行 `python3 "$R/tide-perms.py" --root "$R" --public --apply`，只用于指定批次，须已完成协调器登记。

确认不再追加、无待处理任务和待裁决时，才在慢机封存和卸载本批服务。封存后禁止继续扩项。保留站内的完整终包，带回小表。

```bash
python3 "$R/tide-service.py" finish --root "$R" --output r5-final-full.json.gz
python3 "$R/tide-return.pyz" export r5-final-full.json.gz --output r5-final.json.gz
```

独立确认集只用于正式比较。带回途中若发现不一致，保留完整终包、首份小表、累计程序和现场目录，等待核实。
