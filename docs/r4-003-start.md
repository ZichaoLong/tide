# R4 慢机安装与作业操作卡

把 `tide-r4-003.pyz` 带到原慢机，用原来登记用户服务的账号安装。把命令中的路径换成已有本批 `job.py` 的目录。

```bash
python3 tide-r4-003.pyz --root '/慢机上已有本批job.py的目录'
```

安装器校验包和批次，升级原服务，把 `tide-service.py` 和本操作卡 `开跑.md` 安装为 `job.py` 旁的普通文件。它等到服务心跳推进后打印 `READY coordinator` 和状态行。看到 `active`，并且 `installed`、`running` 均等于本次修订号，即可删除传输用的安装包。安装中断时重跑同一条命令。

此后从本批目录管理。

```bash
cd '/慢机上已有本批job.py的目录'
python3 tide-service.py status --root .
```

服务从本批的 `job.py` 启动，读取已安装的程序、数据及已配置的状态和检查点目录。systemd 用户 unit 和协调器的主机身份保存在原慢机。

003 在跨区慢机的 32 个八卡作业负载下出现巡访积压。已运行该批次时，先安装 [004 协调器修复](r4-004-start.md)，现场确认巡访与开工恢复后再扩容。作业使用原完整 910B 镜像及可写共享卷。可用卡数不同或作业重新获配时，平台均填写以下一行，路径换成容器里的实际路径。

```bash
exec python3 -u /作业内实际挂载路径/本批目录/job.py
```

开作业前以输出卷可用容量和账户剩余硬配额中较小者核对空间，未设硬配额时采用卷可用容量。最初只有 6 个探针可做，后接 6 个真实恢复段。短报中的等门禁任务数按家族列出。等待时作业继续占用已获配资源，协调器给出明确的释放决定后退出。硬抢占的任务按代次重新派发并恢复完整点。待所有自动选方增补已发布，协调器按当前清单中余项的最大节点需要量，在每类同等能力的空闲作业中保留替补。持续多余超过本会话的空闲时长后可显式交还卡。

```bash
python3 tide-service.py
python3 tide-service.py logs --once --root .
python3 job.py status --brief
python3 job.py running
python3 job.py errors
python3 job.py startup
```

第一条直接跟随用户 journal，Ctrl-C 结束查看。若有多个批次，用 `python3 tide-service.py logs --root .`。短报看协调器采样、未访会话、空卡待派及最长等待、派单待见和实例待退。空卡待派表示上次观察到有空卡，卡型或门禁也可能限制可接工作。status 的第二行给出协调机本地观测延迟的 P95/最大值，依次涵盖巡访、读完等待写者、观察空闲到派单、派单到读到确认、认领到读齐就绪、开工提交、开工到作业确认。进展快照用 job.py snapshot --output 文件.json.gz，可在其他挂载机导出。

确认整批结束且不再追加时，在原慢机执行：

```bash
python3 tide-service.py finish --root . --output ./r4-final.json.gz
```

终包经科研验收、落盘和摘要回读后，协调器发出退出决定。核对回执或失联处理完成后，本命令停用并移除本批 unit。等待中断后重跑同一命令。其他批次的服务、账户 linger 和本站结果分别管理。若封存报告未决选方或未接受任务，继续查看 status 和 errors。
