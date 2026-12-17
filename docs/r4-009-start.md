# R4 009 现场操作卡

只带入一个文件 `tide-r4-009.pyz`。以下命令在登记服务的慢挂载机、同一用户下运行，当前目录有安装包和 `tide/job.py`。路径可换。保留底包、旧发布目录、任务账本、结果和检查点。不要删现场，也不用先停 48 个平台作业。

## 安装和核实

```bash
python3 tide-r4-009.pyz --root ./tide
python3 tide/tide-service.py status
python3 tide/job.py status --root ./tide --brief
python3 tide/job.py errors --root ./tide
```

安装器会重启慢机协调器。确认 installed=9、running=9，过一会儿再看 seq 是否增长。服务重启后要重新看到各会话的心跳序号推进。不要在另一台挂载机再启动协调器。安装中断可用原命令重试，成功后外层 pyz 可移走。

004、006、007、008 的存活实例继续使用原控制器，已开始的代次保留原程序，新代次由 rank 0 选当前版并整组固定。不要把运行中的旧版本号当成安装失败。原有自动重试、按原因重派及自主存盘不变。009 不会重派所有 blocked。已有 008 以前的明确前向显存报错可先预览 `python3 tide/job.py retry --root ./tide --reason OOM-008`。新增平台作业沿用原命令，路径换成容器实际挂载位置。

```bash
exec python3 -u /实际挂载路径/tide/job.py
```

## 怎么看

```bash
python3 tide/job.py status --root ./tide --brief
python3 tide/job.py pace --root ./tide --hours 6 --watch 60
```

高频只查第一条。第二条按需运行，在慢机并发读小文件，默认六路，可加 `--readers 2`。刚升级完的六小时窗口会混有旧版事件，可缩短到 `--hours 0.5`，或先积累新数据。窗口以调用时刻为止，--watch 再次核对本轮读到的运行代次。观察步号未动时也可能处于启动、保存、评估或单步很慢。

现场优先抄回 DISPATCH、PAIR、FLOW 和 MOVE。若出现超时补 TIMEOUT，抢占多补 LOST、YIELD、REDO。缺近期进展时加 LIVE。可将 KEY 中的短码代入 `python3 tide/job.py task 短码 --root ./tide`。等待期间不需要复制检查点。

## 交接和恢复

优先用现成空位。大批失联、许可积压或近期交接反复失败时减少主动召回，并保护刚启动、刚让过卡、即将完成或能打开后续工作的任务。仍按显式优先级安排，自动提示只影响派发。旧任务让位后携完整检查点重新排队。已具备开工条件的预约不会因协调器晚到被超时丢弃。平台硬抢占仍可能导致末段重算。收到许可、实际观察到训练步、最终结果被接受是三种不同证据。
