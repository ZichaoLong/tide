# R4 003 慢机和作业操作卡

将 tide-r4-003.tar.gz 带到原慢机，执行 `tar -xzf tide-r4-003.tar.gz` 和 `cd tide-r4-003`。下面的 R 是慢机上包含本批顶层 job.py 的实际安装根。沿用原账户、完整 910B 镜像、原可写共享卷和已登记的用户服务。过去的 mount-002-01 已在两个不同宿主通过。

```bash
R='/慢机上的本批安装目录'
sha256sum -c SHA256SUMS
python3 tide-service.py upgrade --root "$R" site-update-003.pyz
python3 tide-service.py status --root "$R"
```

升级核对原 unit、主机身份和底包，显式重启已安装的服务。看到 READY coordinator rev=3，status 显示 active、installed=3、running=3 和最新 seq 后，可以一次提交 64 个作业。可用卡数不同或作业重新获配时，平台均填写以下一行，路径换成容器里的实际路径。

```bash
exec python3 -u /作业内实际挂载路径/本批目录/job.py
```

开作业前以输出卷可用容量和账户剩余硬配额中较小者核对空间，未设硬配额时采用卷可用容量。最初只有 6 个探针可做，后接 6 个真实恢复段。短报中的等门禁任务数按家族列出。等待时作业继续占用已获配资源，协调器给出明确的释放决定后退出。硬抢占的任务按代次重新派发并恢复完整点。待所有自动选方增补已发布，协调器按当前清单中余项的最大节点需要量，在每类同等能力的空闲作业中保留替补。持续多余超过本会话的空闲时长后可显式交还卡。

```bash
python3 tide-service.py
python3 tide-service.py logs --once
python3 "$R/job.py" status --brief
python3 "$R/job.py" running
python3 "$R/job.py" errors
python3 "$R/job.py" startup
```

第一条直接跟随用户 journal，Ctrl-C 结束查看。若有多个批次，用 logs --root "$R"。短报看协调器采样、未访会话、空卡待派及最长等待、派单待见和实例待退。空卡待派表示上次观察到有空卡，卡型或门禁也可能限制可接工作。status 的第二行给出协调机本地观测延迟的 P95/最大值，依次涵盖巡访、读完等待写者、观察空闲到派单、派单到读到确认、认领到读齐就绪、开工提交、开工到作业确认。进展快照用 job.py snapshot --output 文件.json.gz，可在其他挂载机导出。

确认整批结束且不再追加时，在原慢机执行：

```bash
python3 tide-service.py finish --root "$R" --output "$R/r4-final.json.gz"
```

终包经科研验收、落盘和摘要回读后，协调器发出退出决定。核对回执或失联处理完成后，本命令停用并移除本批 unit。等待中断后重跑同一命令。其他批次的服务、账户 linger 和本站结果分别管理。若封存报告未决选方或未接受任务，继续查看 status 和 errors。
