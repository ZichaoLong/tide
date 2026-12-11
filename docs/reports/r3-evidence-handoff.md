# 换机复核 R3

R3 的正式结果、A3 逐模型观测和冻结清单都可以从 Git 读取。实验与基座来自同一个 GitHub 仓库的 `tide-learning-lab` 和 `graph-execution-foundation` 分支。上游研究线在 `ZichaoLong/ObsidianVault` 的 `20-tide-decentralized-neural-network/`。下文中的历史提交可直接用 `git show` 读取。[结案报告](r3-stage-b-results.md) · [逐主体 CSV](r3-stage-b-subjects.csv) · [合并原件](../../merged.json) · [Vault 研究复核入口](https://github.com/ZichaoLong/ObsidianVault/blob/master/20-tide-decentralized-neural-network/records/reviews/2026-12-11-r3-language-model-evidence.md)

## 在新机器验证

在实验仓库根目录运行前两条命令即可分别复算质量结果和实际配方比较。有另两个仓库的 Git 历史时，最后一条还会逐文件核对基座实现和上游语义。命令使用 Python 标准库，目录参数可换为本机实际位置。

```bash
python3 scripts/verify_r3_frozen_review.py
python3 scripts/r3_model_recipes.py --compare
python3 scripts/verify_r3_frozen_review.py --experiment . --foundation ../graph-execution-foundation --vault "$HOME/ObsidianVault"
```

目标站的 465 个模型含 343 个 Tide、122 个对照，站内共有 1,029 项比较。另 1 个 Tide 在本机完成，三个对照角色均在目标站。确认集三项全胜数分别为目标站 32 个、本机 1 个。两站合计有 186 个可比的旧 B，新 B 有 183 个在选择集更差。校验程序还会将两个划分的 2,064 个配对差与逐模型分数、CSV 交叉核对。所有返回的分数只对应各自正式权重。[复核程序](../../scripts/verify_r3_frozen_review.py)

## 按问题找数据

| 问题 | 入口与连接方式 |
|---|---|
| 单个结果、对照身份、两个评估划分、新旧 B | 根目录 `merged.json` 的 `models[模型 ID]` 和 `matches`。以 `formal_site` 区分目标站与本机，以 `subject, kind, control` 定位匹配。CSV 每个 Tide 一行。 |
| 获胜的 33 个主体、28 个实际对照、精确结构、Full、参数和配方 | [模型与配方表](r3-winner-models.md)逐一连接三个匹配角色。[完整精度 CSV](r3-winner-models.csv) 可直接筛选。用 Python 3.9 或以上运行 `scripts/r3_model_recipes.py --model ID` 可查任一主体或对照。 |
| 从 A1、A2、A3 追到正式 B | [Stage A 逐主体报告](r3-stage-a-subjects.html)内嵌 `script#subject-data`，含主体和对照逐种子的 NLL、训练与评估暴露、配方、任务与结果摘要。按模型 ID 连接 B。A3 有 466 × 2 个端点。报告数据块的 `auditSHA` 对应附件内的 A 审计。 |
| 名义预算、哪些参数实际参与、两种 Dense 为何可能指向同一对照 | [A3 资源比较](r3-resource-comparison.html)内嵌 `script#budget-data`。详细匹配目标、容差和 A3 实测参数见附件内的 `control-matching.json` 和 `stage-a-report.json`。 |
| 早期设备、学习、数值或恢复现象 | [R1 结果](../pilot-round1-results.md)、[R2 审阅](../pilot-round2-assessment.md)、[R3 弱质量配对](../pilot-r3-weak-mass-comparison.md)分别给出对应的曝光、配置与验证范围。[R3 四卡接收回执](../evidence/r3-v6-reception-capacity.json)保留本机独占短窗的 rank 计时和恢复依据。 |

## 10 份冻结记录

附件只包含发布时的 10 份 JSON 原件，保留原始字节与归档内相对路径。大小为 2,663,327 字节，SHA-256 为 `7565eeb51ca458fecc7e9a3b193861881f2f305bb9309f160ea63a8d68f35063`。先以 `merged.json.release` 核对 `release.json` 的 SHA-256，再以其中的 `files` 核对其余九份文件的长度和摘要。部分字段记载采集机的绝对路径，跨机器核验使用逻辑路径、模型 ID 和内容摘要。[冻结记录附件](../evidence/r3-c945-frozen-review.tar.gz)

| 归档内路径 | 份数 | 用途 |
|---|---:|---|
| `release.json` | 1 | 原发布 `c9456142f2f5` 的文件目录与摘要 |
| `study.json`、`foundation-fork.json` | 2 | 模型的绑定和源码集合、186 项旧 B 的已审计索引、本机模型的两个算子替换 |
| `campaign/campaign/model-manifest.json`、`control-catalog.json`、`control-matching.json`、`stage-a-report.json`（均在同一目录） | 4 | 完整模型定义、三类对照、参数匹配、A 阶段门禁和证据摘要 |
| `payload/bases/<source>/base.json` | 3 | 各冻结源码集合中的路径、大小、SHA-256 |

例如，查询一个模型原发布时的源码集合，可读取 `study.json` 的对应记录。

```bash
tar -xOzf docs/evidence/r3-c945-frozen-review.tar.gz study.json |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["models"][sys.argv[1]]["source"])' \
  low-activity-multiscale_timed-mixed-n16-d128-k1-d8614748b3
```

| `study.models[id].source` 前缀 | 原发布登记数 | 基座 Python 文件的固定来源 |
|---|---:|---|
| `fb82cd0676f0` | 446 | 28 份对应文件逐字节匹配 [6e14a6cc](https://github.com/ZichaoLong/tide/tree/6e14a6cc90e3ea1972611ee98b9de9bfea3b14fe) |
| `add132a5053b` | 19 | 29 份对应文件逐字节匹配 [e9bd1483](https://github.com/ZichaoLong/tide/tree/e9bd14834df41ddf16c9e4ac30c1f03bad4db1a4) |
| `92351d795193` | 1 | 本机 D256-X_reverse mixed9 的 28 份文件中，26 份取自第一组，`scaled_arithmetic.py` 和 `weighted_mean.py` 取自 [63377f15](https://github.com/ZichaoLong/tide/tree/63377f1500759340d6e067301d543fccebdd8701) |

这三次基座提交的 `docs/upstream.json` 完全相同，固定 `tide-core-5` 和 Vault 的 `4f5b9f20`。已将清单中的 108 份文件分别与各提交的 `math/` 快照和 Vault 原提交的文件核对。K1 的目标站清单记录原 c945 绑定和正式配方 8/2。005 的 32/4 开发首测有独立的绑定和记录。[上游语义记录](https://github.com/ZichaoLong/tide/blob/6e14a6cc90e3ea1972611ee98b9de9bfea3b14fe/docs/upstream.json) · [K1 正式配方与现场摘录](r3-winner-models.md#能查到哪一部分正式配方)

实验仓库本身的语言模型封装、对照和训练器也可精确回溯。三个源码集中各有 55 份 `source/pilotlab/*.py`。第一组和本机组的全部 55 份逐字节匹配 [37970fcc](https://github.com/ZichaoLong/tide/tree/37970fccb34605049a8d28a3e98c25213a4732f6/pilotlab)。19 个模型所在的第二组有 51 份匹配同一提交，另外四份 `models3.py`、`worker3.py`、`resume_adapter3.py`、`source_migration3.py` 匹配 [ef414630](https://github.com/ZichaoLong/tide/tree/ef414630fa4a8980478f01edbd6f75390731e40c/pilotlab)。复核命令的 `--experiment .` 会逐一比对。

补充的训练附件保留了 466 份正式分段规格，并按原始 SHA-256 保存 932 个 A3 端点和 186 个旧 B 端点各自的任务与结果。总计 2,702 份 JSON，9,156,350 字节，归档 SHA-256 为 `b67da5224057f38bc2bf8561ebfa68b57a3942890f56ca30e349ea51480c3d21`。查询程序按 `release.json` 校验每一份记录，默认再读取两站原始封存名单，按 `merged.json` 校验摘要和模型归属。由入选的 `case` 与训练规格可以确定全部 466 个模型的实际 batch、rank 数及对应步数。[训练原件](../evidence/r3-c945-training-records.tar.gz) · [目标站清单](../../site-cohort.json) · [本机清单](../evidence/r3-c945-local-cohort.json)

## 需要进一步解释配方退化时

仓内已经可以逐模型关联长程质量、实际配方与按配方计算的步数。若要再关联设备耗时、显存或逐一复核 worker 实录步数，可从现场保管的 `target-final.tar.gz` 导出逐模型小表。

1. 在终包中按文件名查找 `site-cohort.json`，核对目标站清单的 SHA-256。从其 `models[id]` 取 `binding`、`case`、`plan`、`decision_sha256`、种子、训练 token 与各 rank 的检查点摘要。用 `state/` 下内容摘要等于 `decision_sha256` 的选方记录取全局 batch、ranks、选方依据和开发端点。双种子短窗读数保留原来的测量窗口。[提取命令与预期摘要](r3-winner-models.md#从目标站取回全部实际选方)
2. 在 `state/tasks/*/*/decision.json` 中查已完成的正式 `product.endpoint`。用模型、计划、case、种子、token 和**有序的各 rank 检查点摘要**与封存条目核对，再取 `steps`、`loop_seconds`、`world`、`peak_mib`。选方预测字段 `projected_suffix_hours` 单列。缺测字段留空。
3. `steps` 是正式轨迹的累计优化步数。`loop_seconds` 取该执行段各 rank 的最大累计经过时间，`chip_hours` 对 NPU 取该时间乘 rank 数再换算小时。`peak_mib` 取端点回执中各 rank 的 PyTorch reserved 峰值最大值。纯训练秒数、驱动采样峰值及全实例计费时长需要各自的测量来源。[端点字段定义](../../scripts/tide_calibration_node.py)

已用本机已封存终包验证这条查询路径。本机模型的正式 case 为 `s2-g16r2`，全局 batch 16、两个 rank、累计 6,656 个优化步和 12,582,912 个 token。该端点记录 `loop_seconds=133277.85`、`peak_mib=30438`。目标站的逐模型成本仍需相应的训练端点回执。[本机终包摘要](../evidence/r3-c945-update-006.json)
