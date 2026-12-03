# Working on tide-learning-lab

这是 `ZichaoLong/tide` 的独立实验分支。实验改动直接提交到 `tide-learning-lab`。基座工作树维护自己的 `graph-execution-foundation` 分支，基座改动按当次授权直接提交到该分支。保留用户修改，不得强推。

## 起点

运行 `git status --short --branch`，核对当前分支和修改，然后从本线程用户指令起步。各项目沿用自己的维护分支，不为线程、任务或子代理新建分支。清理旧任务分支前核对工作树占用，保留维护分支无法到达的提交。[两个项目的分支开发规范](../graph-execution-foundation/docs/downstream-contract.md#development-branches)
没有必须先读的其他文档、接续模板或预置研究阶段；资料只按当前任务需要读取。

| 用户任务 | 从哪里接手 |
|---|---|
| 查状态 | 本机校准用 `~/r3-window-v6/window status`，核验实测并按目标实例组合预演用 `window review --instances 4 2 1 1`。本机正式 D256-X_reverse mixed9 用 `python3 ~/r3-window-v6/local-npu/job.py --run-dir … --status`，目标站用 `python3 releases/r3-efs-v6/job.py --status`。源站既有 A/B 账本可只读运行 `python scripts/status.py --json`。[本机窗口](docs/r3-local-window.md) · [目标站](docs/r3-target-window.md) · [源站状态](docs/README.md#查状态) |
| 手动派发或调整自动并发 | 本机校准在用户指定的八颗 Device 上按所选任务收尾，硬时限由首次开跑时显式选用，使用 `window start/optional/anchor/stop`。目标作业用 `--strategy`、`--set-policy` 或 `--drain-session` 热调下一批认领。[本机派发](docs/r3-local-window.md) · [目标调度](docs/r3-target-window.md) |
| 在目标环境的共享 EFS 接续或取回 R3 结果 | 将免安装更新包 `04` 解到 `c9456142f2f5` 原包所在的 EFS 根，两者的摘要见 [STATUS](docs/STATUS.md)。各目标实例从该根直接运行 `python3 -u releases/r3-efs-v6/job.py`，首个作业自动初始化，其余作业接续同一账本。用 `--status` 查每个实例能接几张卡，`--plan --instances 4 2 1 1 --tasks-csv …` 按实有组合预测。目标 465 条，本机 0–3 承担 D256-X_reverse mixed9 的同站配对及正式链。各站独立选方、本站全部正式权重先封存再确认。权重留站，目标仅带回一次 `--require-site-final` 终包，本机用 `--merge-results` 验收两站。[本次双站操作](docs/r3-split-site.md) · [迁出、反馈与回传](docs/r3-target-window.md) · [故障取证](docs/r3-efs-checkpoints.md) |
| 接续同一批 | 对照交接和待办，核对冻结计划、数据、已消费预算、当批停止条件、检查点和阶段门禁。在新目录冻结通过验收的改动。[当前交接](docs/STATUS.md) · [当前待办](docs/ROADMAP.md) |
| 在本机与 ModelArts 之间分工或接续 | 本轮贵阳作业已结束，Stage A 已通过。本机工程窗口已收尾，两站在各自的正式账本推进分工。本机与目标计时分别登记。[本机校准](docs/r3-local-window.md) · [目标共享卷](docs/r3-target-window.md) · [其他批次跨位置执行](docs/portable-execution.md) |
| 定位和修改 | 从失败任务、原始证据和独立回归找到维护源码。实验调度、训练封装、选方与报告归本仓 `pilotlab/`。模型算子、梯度和状态修复落在用户指定的基座，数学定义对照用户指定的语义仓库。正式作业冻结验收过的基座版本。[定位入口](docs/README.md#定位和修改) |
| 开新周期 | 从本线程选定的研究问题和来源起步，按下文确定验证范围与当次授权。[新周期工作规则](#新周期工作规则) |

## 历史默认不进入上下文

用户明确要求：**旧倾向、记录隐藏，只有用户手动提醒查找历史时才读取。**
不要为了补齐上下文自动读取旧研究、结果、候选偏好、授权、依赖锁、旧实现、Git 历史或过去会话。
这些内容不构成新周期的默认选择、证据或约束。旧批次的上限、截止时间和授权均不延续。
默认检索按当前任务限定范围；`.rgignore` 排除了既有历史路径，
不要自行绕过排除或进行全库历史扫描。新文件不受这些逐文件排除影响。
历史保留位置为 `history/` 及原路径；用户要求回顾时，按指定问题和范围读取即可。

## 新周期工作规则

- 长期目标：同一模型的自然语言 next-token 质量接近合理调参对照，同时推进规模化、低活动与局部交互。语义与基座按中短期问题迭代，不预设旧架构、候选或统一基座。
- 以用户提供的新来源为准，确认所需能力、契约与缺口。批内固定语义、实现、实验源码、数据和配方；批间说明改了什么及哪些比较仍有效。
- 每批形成有限研究表，按当次授权连续推进必要实现、检查和实验；本次整理不授权启动训练。
- 数值、离散语义、执行、恢复、学习效果与性能分别报告；不能用退出码生成科学结论。
- 只运行有助于当前问题的检查，按受影响范围验证。环境、设备、持久作业、实验测量及 Lens 按任务读取本账户共享 skills；当前用户指令优先。
- 新作业前实测账号硬配额剩余量和输出文件系统可用空间。磁盘准入取两者较小值，未设硬配额时取文件系统可用空间。固定预留为零，运行中各 worker 的检查点大小估算只用于容量报告。
- 通过账户队列提交时，从 [runq 使用入口](docs/README.md#自动补位与手动派发) 和账户 `use-runq` skill 接手。准备各后端的 CPU 线程、主机 RAM 及每卡 HBM 申请。开发者可在有余量的共享卡上直接手动试跑，读数和项目元数据按需附带。
- 长作业固定输入，明确预算、完成与停止条件、日志和恢复方式。日期截止仅在当批约定时使用；不得修改活动作业读取的源码。
- 基座、其他项目、共享环境和公共资产保持只读，除非用户另行授权。缺失的外部工作树不自动重建。
- AI 可按任务需要自行决定是否委派子代理，由主代理负责协调与集成。普通提交和推送按授权执行，不发布站点，不修改服务访问策略。

## 当前文档与图

`STATUS` 只写当前交接，`ROADMAP` 只写当前待办，不追加历史流水。
项目记录为权威；查看工具与研究图分别呈现运行指标和经审阅的知识。
`research/map.json` 与 `web/index.html` 只装载当前周期，不能把旧图折叠后仍嵌入页面。
图/审阅 JSON 使用 `scripts.review_io.write_review_json`；不要向 `runs/` 或 `artifacts/jobs/` 写审阅资料。
修改图后运行 `python scripts/render_map.py`、`python scripts/render_map.py --check` 及相关检查。
