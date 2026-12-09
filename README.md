# TIDE Learning Lab

这是 `ZichaoLong/tide` 的独立实验分支，负责模型训练与推理研究、对照和评价。R3 已完成正式 B 和独立确认。[当前状态](docs/STATUS.md) · [v6 本机校准与目标 EFS](docs/r3-target-window.md)

**长期目标：在同一个模型上，让自然语言 next-token 质量接近合理调参的对照，同时推进数据、容量与依赖深度扩展、低活动和局部交互。**

语义和实现围绕中短期研究问题持续迭代。每批固定所用版本，无需先完成统一架构或通用基座。

R3 的本机与目标站结果已在本仓合并。新批次从本次选定的问题、来源和预算起步。远程站点使用项目自己的基线包、累计更新和共享卷入口。[R3 结案分析](docs/reports/r3-stage-b-results.md) · [远程站现场操作卡](docs/remote-site.md)

| 本次要做什么 | 入口 |
|---|---|
| 查当前阶段、作业或阻断 | [状态命令](scripts/status.py) · [当前交接](docs/STATUS.md) |
| 接续同一批 | [当前待办](docs/ROADMAP.md) · [本机与干净检出](docs/README.md#接续同一批) |
| 从本机有限校准移交到共享 EFS | [本机 8 Device 窗口](docs/r3-local-window.md) · [目标 v6 单包与同命令接续](docs/r3-target-window.md) |
| 在本机、ModelArts 或两处执行冻结任务 | [打包、启动、快查、排障与单文件结果](docs/remote-site.md) |
| 定位失败、修改并验证 | [源码与测试](docs/README.md#定位和修改) · [r24 从故障到正式采用](docs/requests/pilot-r3-r24-quad.md) |
| 开一个新周期 | [新周期工作规则](AGENTS.md#新周期工作规则) |
