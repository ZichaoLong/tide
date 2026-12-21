# TIDE Learning Lab

这是 `ZichaoLong/tide` 的独立实验分支，负责模型训练与推理研究、对照和评价。[当前状态](docs/STATUS.md) · [R5 研究设计](docs/r5-research.md) · [现场操作](docs/r5-field.md) · [发布核验](docs/r5-verification.md)

**长期目标：在同一个模型上，让自然语言 next-token 质量接近合理调参的对照，同时推进数据、容量与依赖深度扩展、低活动和局部交互。**

语义和实现围绕中短期研究问题持续迭代。每批固定所用版本，无需先完成统一架构或通用基座。

R5 比较 264 个模型，按组推进探索、长训和独立确认。共享卷允许 R4 和 R5 使用各自的目录、协调器和任务账本。每批冻结研究表，后续通过累计策略调整派发。[R5 候选表](docs/evidence/r5/candidates.csv) · [既有 R4](docs/r4-field.md) · [R3 结案分析](docs/reports/r3-stage-b-results.md)

| 本次要做什么 | 入口 |
|---|---|
| 查当前阶段、作业或阻断 | [现场简报和分组](docs/r5-field.md#每几小时看什么) · [当前交接](docs/STATUS.md) |
| 接续同一批 | [当前待办](docs/ROADMAP.md) · [累计带回和追加](docs/r5-research.md#带回追加与复现) |
| 将 R5 带到共享卷 | [安装、作业和检查](docs/r5-field.md#初装-r5) · [版本和验收范围](docs/r5-verification.md) |
| 在本机、ModelArts 或两处执行冻结任务 | [打包、启动、快查、排障与单文件结果](docs/remote-site.md) |
| 定位失败、修改并验证 | [源码与测试](docs/README.md#定位和修改) · [r24 从故障到正式采用](docs/requests/pilot-r3-r24-quad.md) |
| 开一个新周期 | [新周期工作规则](AGENTS.md#新周期工作规则) |
