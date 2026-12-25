# 跨位置执行

新批次的入口是 [远程站操作卡](remote-site.md)。业务代码定义任务、归属、恢复和结果。各站运行项目提供的同一入口，runq 使用站内可写共享目录。可直连 ModelArts 时，用 modelartsctl 完成平台查询、作业提交和 OMS 接续，用 Bucketport 传输 OBS 文件。

## 贵阳 R3 正式续跑

此批次已结案。查数使用[合并报告](reports/r3-stage-b-results.md)，按原路径恢复对象使用[华东归档恢复程序](../scripts/restore_modelarts_archive.py)。原贵阳控制器、配置方式和当时的代码见[历史执行记录](../history/connected-r3/docs/portable-execution.md)。
