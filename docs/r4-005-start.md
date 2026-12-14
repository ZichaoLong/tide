# R4 005 现场操作卡

在安装本批用户服务的原慢机，以原账户从含有 `tide/job.py` 的目录执行。开工积压时先记录一次现状，然后安装累计包。

```bash
python3 tide/tide-service.py status --root ./tide
python3 tide-r4-005.pyz --root ./tide
```

出现 `READY coordinator rev=5` 和 `installed=5 running=5` 表示新协调器已接手。若安装被中断，重跑安装命令。正在训练和等待的 003、004 作业沿用原代次和完整检查点。新申请的作业沿用原来的 `exec python3 -u /容器实际路径/tide/job.py`。手工收回的作业按停止回执或失联租期处理。先观察剩余作业接单和训练，再决定是否加卡。

```bash
python3 tide/tide-service.py status --root ./tide
python3 tide/job.py status --brief
python3 tide/job.py running
```

服务重启后需要再次观察作业心跳序号推进。同一 PID 下，间隔约两分钟比较两次状态。

| 读数 | 在现场怎么用 |
|---|---|
| 本次累计开工 | 本次协调器已给多少个任务组签发开工。两次之差表示新的开工许可。已在运行的旧代继续训练，可从 `running` 的 step、tokens 或之后的检查点确认进展。 |
| 可发开工、最久 | 各 rank 就绪文件已齐且参与会话已确认的等待组，以及从协调器读齐算起的最长等待。若有积压，连续观察它和累计开工。 |
| 等会话 | rank 已齐，参与会话尚未证实仍存活。启动后的首次心跳、已停止作业留在卷上的旧文件，都可能落在这里。 |
| 退回待收尾、就绪读错 | 前者已有退回、终止或节点终态回执，正在等剩余节点退出或失联隔离。后者应结合服务日志核对具体文件和错误。 |
| 空卡、空卡待派、1×1 | 分别表示近期会上报为空闲的卡数、观察到空闲待派的会话数、依赖已满足且最小配方为单卡的任务数。逻辑认领可以早于卡上出现进程。 |

003/004 rank 写就绪后仍有原来的 180 秒窗口。005 新起的 rank 在窗口到时核对本组，整组已齐就继续等待同代裁决，缺 rank 时会退回。组内有退回的代次进入收尾。随后按节点终态或失联证据恢复；人工阻塞、真正的程序错误及已接受结果各自保留。

查看当前阻塞、按现场原因分组后重派用下面两条。只重派本次确认要处理的原因。正常失联回收和新的开工许可都无需批量 retry。

```bash
python3 tide/job.py errors --by-reason
python3 tide/job.py retry
```

若同一 PID 的两次采样仍有可发开工、最久持续上涨、累计开工维持原数，保留这两条服务输出；再查 `python3 tide/tide-service.py logs --once --root ./tide`。若累计开工在增加但应用没有 step 或 tokens，用 `python3 tide/job.py task t-实际短码` 查该代节点和应用回执。

安装器也把 `tide-perms.py` 放在 `job.py` 旁。如需跨 UID 共写，在慢机和作业进程核对共有数字 GID，然后执行下面三条。第一条显示会处理的实际目录。大目录的扫描可以放在同区挂载机，在保留调度采样后进行。

```bash
read -rp '共有的数字 GID ' G
python3 tide/tide-perms.py --root ./tide --gid "$G"
python3 -u tide/tide-perms.py --root ./tide --gid "$G" --apply
python3 tide/tide-perms.py --root ./tide --gid "$G" --check
```
