# R4 出站验收

| 本机检验 | 能复核的事实 |
|---|---|
| 结构与输入 | 706 个可执行模型逐个在 PyTorch meta 设备构造；472 Tide、78 Dense、156 MoE 的去重骨干与全模型参数均与冻结表一致。两语料各 10 个固定文件重新读取、核对字节数和 SHA-256。 |
| 数学与训练 | 基座 73 项拓扑测试通过；等度重连保持每节点、各端口、层及延迟的出入度。新 top-1 主损失路由梯度与有限差分一致。真实小模型执行 forward、backward、AdamW、held-out 评估与工作量采样。Tide、MoE 均有强杀后新进程恢复的测试。 |
| 跨 rank | 本机两个 Gloo rank 到同一优化步整组让位，下一代的模型及 Adam 槽与同宽连续运行逐位一致；接受的双 rank 端点还用于单 rank 独立评估与接续。在不同宽度下保持冻结语料、有效批量及全局优化步，浮点规约顺序会变化。 |
| 通用调度 | 锁定 runq `99bed784`，130 项通过。含双实例整组交卡、主进程先退出但子进程仍存活的撤项、修订竞争与重放、抢占恢复、模拟缺卡/争用。一个独立回放在 16/384 卡用 280/80 模拟秒完成；这组数属于回放输入。 |
| 项目现场接口 | 最终 runq 的 15 项打包/安装/修订/现场回执回归通过，包括旧任务继续、新 rank 用新程序、非借位工作暂缓恢复、撤项、跨安装路径、gzip 输出和重复/冲突导入。 |
| 实际程序端到端 | 本机 ARM64 环境及完整 `l00580095-torch2.10-cann9.1-910b-r2-arm64:r2` 镜像中的 CPU 验证批，3 项探索真训练自动发布 2 段接续及 2 项独立评估。7 个接受结果跨路径导入并生成报告；故意缺少的匹配对照在报告中显示缺项。镜像 CPU 实验使用内置 ma-user、Python 3.12.3 和 PyTorch 2.10.0。 |

正式发行底包为 515,952,921 字节、累计程序为 357,740 字节。在本机另一路径安装后复读 1,142 个固定文件和 94 个程序文件，均通过校验。在原目标镜像中用冻结的发行程序完成 7 个 CPU 端点，压缩终包为 12,846 字节，挂载路径改变后可以导入、生成报告。用开发机独立生成的测试 003 也从 001 直接升级成功。初始发行只有 001。[发行摘要与源码提交](evidence/r4/release.json)

另抽取本批全部 12 个探针/恢复任务与 48 个探索任务，用冻结声明回放从 8 卡失联、暂至 1 卡、随后补到 201 卡，并在中途更改优先结果的同一条轨迹。默认策略和关闭借位的策略都用 66 次尝试完成 60 项，模拟完工时间相同。这组回放验证容量变化下的接续，不能推算真实站点工期。

下列命令在本仓库复核冻结表与交付程序。真实 CPU 验证另建新的空输出目录。研究数据准备脚本 `scripts/prepare_r4_data.py --help` 接受 FineWeb 分片目录、原 WikiText 及 R3 文章划分目录，固定 tokenizer 的摘要保存在两个语料清单中。重建应用包时从选定 Git 提交提取源码，校验大输入与仓库冻结表；兼容更新可直接指定旧的累计程序包。

```bash
python3 scripts/build_r4_site.py --help
python3 scripts/prepare_r4.py --help
python3 scripts/check_r4_release.py --help
python3 -m pytest -q tests/test_r4_campaign.py tests/test_r4_report.py
```

已有本批安装目录时，固定工作集位于 `$R/base/workload.json`，输入位于 `$R/base/inputs`。按发行 `release.json` 选择实验仓、基座和 runq 的提交，完整重建可用下面的入口。后续只改程序时，去掉 `--spec` 与 `--inputs`，改传 `--revision 2 --compatible-with /旧发行/site-update-001.pyz`，使用新的输出目录。

```bash
python3 scripts/build_r4_site.py --foundation ../graph-execution-foundation \
  --runq "$RUNQ_REPO" --foundation-commit "$FOUNDATION_SHA" --runq-commit "$RUNQ_SHA" \
  --project-commit "$LAB_SHA" --inputs "$R/base/inputs" --spec "$R/base/workload.json" --output "$OUT"
```

真实现场待验包括跨物理机挂载语义与权限，NPU 驱动/CANN 算子、HCCL、多种实际卡型和宽度、动态形状的 HBM、200 卡以上的 EFS 吞吐与真实工期。令各家族的有界探针和恢复段先运行，后续使用现场证据调整。目标站正式训练从零开始。
