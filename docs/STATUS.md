# 项目交接

R3 正式 B 和独立确认已结案。本机 1 项、目标站 465 项全部返回，共 466 条正式轨迹、466 次确认、1,032 项匹配。工作树内的 `merged.json` 已核对冻结名单并重算了两个划分的全部配对差。344 个 Tide 中，33 个在确认集胜过全部匹配角色。186 个可比旧 B 中，新 B 有 183 个在选择集落后原配方。本批训练和确认待算数均为零。[结案分析](reports/r3-stage-b-results.md) · [逐主体明细](reports/r3-stage-b-subjects.csv) · [合并原件](../merged.json)

换机审阅可使用分支内的冻结记录和两站封存清单。运行 `python3 scripts/r3_model_recipes.py --compare` 即可按 466 个实选配方复算旧新 batch、更新次数与对照可比性。基座的 446、19、1 个模型分别按源集合核对，A3 两枚种子的端点也可连接到正式 B。[换机操作与证据来源](reports/r3-evidence-handoff.md) · [各模型的结构、配方和 33 个胜者](reports/r3-winner-models.md)

新批次若使用远程算力站，从[现场操作卡](remote-site.md)和[累计 002 的本机验收](remote-site-validation.md#cumulative-002)接手。CPU 参考包沿用原固定输入，支持直接安装或从 001 升级。排队诊断的预算随认领转交，终点抢占后可补齐科研回执并发布下游前缀。挂载机单项可查等待原因和最低修订。手工站与直连云按账户 skill `use-remote-compute-site` 交付。直连 ModelArts 的作业、传输和换机接续使用 `modelartsctl`。

R3 使用当时的冻结发布。现场观察、两站分工、OOM 修复和各次发布的交接已保留。[原交接及证据入口](../history/connected-r3/docs/status-before-remote-site.md) · [本机与目标站原操作卡](r3-c945-site.md)
