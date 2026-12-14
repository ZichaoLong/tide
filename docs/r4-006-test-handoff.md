# R4 跨 UID 与挂载机协调长测

2026-12-15 00:02（北京时间）从开发机启动。现场最后报告为 004。005 未带往现场。本轮候选 006 的发布以本机两阶段验收和回看为准。

## 本机接手

```bash
cd /mi/data2T/zlong/home/llm/tide-learning-lab
d=.local/r4-field006/series-01
cat "$d/series-state.json"
cat "$d/two-hours/observer.json"
systemctl --user status r4-006-wallclock-01 --no-pager
```

`series-state.json` 给出当前阶段、起点和已通过的阶段。每个阶段写出 `observer.json`、`timeline.jsonl`、`coordinator.log` 和最后的 `result.json`。快照含真实开工、检查点许可、资源等待、文件数、存储、RSS 和打开文件数。失败时保留同目录中的本地队列、每个分配的进程日志和尝试目录；停掉测试使用 `systemctl --user stop r4-006-wallclock-01`。现场单元独立于本机这项临时服务。

| 阶段 | 验证 |
|---|---|
| 两小时，种子 148013 | 8→32→8→32 个分配。就绪后未开工、训练中、分片半写三处杀掉整个 PID 命名空间。跟踪原任务、代次、新作业、所有 rank 的恢复步和最终字节。 |
| 追加六小时，种子 908057 | 前段完整通过才启动。32→64→32→64，后段短时增到 80 后回到 64。分别核对滚动加单、等待时间、重启恢复、单次接受和最后的释放确认。 |

每个分配使用随包 runq 的本地 SQLite、派发器和 rank 程序。驱动返回夹具生成的 1、2、4 或 8 张卡，训练进程在 CPU 计算确定性摘要。检查点走真实申请、限流、写分片、公布清单和恢复路径。慢侧对元数据读取加 35 毫秒延迟，相关慢窗为 95 毫秒，开工额外延迟 0.24 或 2.4 秒。卷是开发机本地文件系统，目标站 EFS 的设备驱动、NFS 客户端缓存及服务端故障仍需现场观察。

冻结运行输入和单元参数在 `.local/r4-field006/series-01/source.json`。科研底包和既有现场数据均在测试目录之外。本机服务在 `background.slice`，上限为 20 个 CPU 核等效配额、32 GiB 内存和 4,096 个任务。单阶段共享状态输出设有 12 GiB 检查门限。收尾和归还作业在各段规定时间后可继续。核对并保留最终报告后，整轮测试目录可统一回收。

## 02:15 接手点（北京时间）

两小时阶段已通过。[两小时验收数据](evidence/r4/soak-006-two-hours.json)。同一服务于 02:11:46 开始六小时阶段，已观察到 32 个作业和训练负载。预计 08:11 后进入最终验收，具体完成时间取决于排空及释放。现场仍可等整个阶段通过后再带累计包。

```bash
cd /mi/data2T/zlong/home/llm/tide-learning-lab
d=.local/r4-field006/series-01
cat "$d/series-state.json"
cat "$d/six-hours/observer.json"
```

终态检查 `six-hours/result.json` 和系列状态，再复核晚到回执、各代恢复、全体释放、最长等待和未完成分片的实际字节。若失败，先看该阶段的 `result.json`、`timeline.jsonl` 和相应作业日志。两阶段测试的累计程序来自 `.local/r4-field006/candidate-b`，上级下载目录内的 005 仍是旧包。
