# R4 004 慢机现场操作卡

适用于本批原慢机及共享目录中已有的 R4 安装。003 的作业可以继续运行。把 `tide-r4-004.pyz` 带到原来安装用户服务的慢机，在此前执行 `python3 tide/job.py status` 的目录用原用户执行：

```bash
python3 tide-r4-004.pyz --root ./tide
python3 tide/tide-service.py status --root ./tide
python3 tide/job.py status --brief
```

安装器会重启本批协调器，替换 `tide/job.py` 旁的管理脚本和本卡。看到 `READY coordinator rev=4`、`active`、`installed=4 running=4` 后可删传输用安装包。若安装被中断，重跑第一条命令。仍在运行的 003 作业沿用原信箱、任务代次及完整检查点。新作业仍运行 `exec python3 -u /容器实际路径/tide/job.py`。

服务刚重启时要重新观察会话序号推进，延迟窗口也会重新累积。间隔一两分钟比较两次状态。服务第一行显示 PID、seq、age_s，第二行显示各阶段 P95/最大秒数，第三行显示写者处理检查点、普通回执/开工、派发及科研维护的耗时、就绪待开工数和存盘请求。优先看巡访间隔相对本批 120 秒租期、已就绪任务能否在 180 秒内获准开工，以及训练 step/tokens 是否增加。未验证这三项前先维持现有作业数。

```bash
python3 tide/job.py running
python3 tide/job.py errors
python3 tide/job.py task t-实际短码 --generation 3
```

第三条显示指定代次的错误。003 留下开工前退回标记时会显示原因；有 rank 应用日志时提取异常。缺应用日志时可查看打印的现场目录和节点队列编号。原来已阻塞的任务保留原状。确认原因属于已处理的故障后，先对一项执行 `python3 tide/job.py retry t-实际短码 --generation 3`，观察下一代开工和训练进度。训练、通信及存盘异常按实际错误单独处理。

阻塞项较多时，把 `tide-retry.py` 放在 `job.py` 旁，执行 `python3 tide/tide-retry.py`。工具自动跨页检查本代回执，选屏幕上的原因编号并按一次 `y` 即可重派这组。[按原因批量重派](r4-field.md#在-004-按原因批量重派)

从挂载机取滚动结果可用 `python3 tide/job.py snapshot --output r4-progress.json.gz`。确认全批达到科研验收、准备结束后，在原慢机用 `python3 tide/tide-service.py finish --root ./tide --output ./r4-final.json.gz` 封存并回收本批服务。查看日志使用 `python3 tide/tide-service.py logs --once --root ./tide`。
