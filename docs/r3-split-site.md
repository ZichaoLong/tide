# c945 批次两站断联运行手册

本批使用原发布 `c9456142f2f5` 和 `job.py` 更新包 `03`。本机物理 Device 0–3 承担 D256-X_reverse mixed9 的两个开发种子、条件延长、选方、正式 B 和保留集确认。选中 `64/4` 时，本机用四卡跑正式后段；`16/2` 用两卡，`8/1` 用一卡。目标站承担其余 465 个模型，包括另五个有 `64/4` 候选的模型。两个站点可以同时启动，各自推进到终态，只在最后合并一次结果。

## 在目标站开始

将 `tide-r3-v6-target-update-03.tar.gz` 及同名 `.sha256` 从源机 `~/Downloads/` 直接取到挂载 EFS 的客户机。解包会新增 `r3-job-03/`，其中 `install.py` 初始化本站并原子安装可阅读的 Python 入口，`README.md` 是本手册。继续使用原路径 `releases/r3-efs-v6/job.py`，基础发布的原始入口字节也随包保存并参与 `--verify-all` 校验。沿用已解包的 476 个输入、训练镜像、账本、检查点与结果目录。`01` 的早期回执可以留在原处；已用断联版 `02` 启动的会话可继续运行，新作业使用原路径 `job.py`。

若原始单站入口或 `01` 还有活动实例，在该版本执行 `--drain-session 会话ID`，等该实例在途任务结束后启用新入口。首次设备发现已经失败且作业已退出的情况可直接执行以下命令。将 `/mnt/efs/tide-v6` 换为原发布的解包根目录，里面应能看到 `releases`、`objects` 和 `runs`。

```bash
root=/mnt/efs/tide-v6
sha256sum -c tide-r3-v6-target-update-03.tar.gz.sha256
tar -xzf tide-r3-v6-target-update-03.tar.gz -C "$root"
run="$root/runs/r3-ab-v6"
python3 -B "$root/r3-job-03/install.py"
job() { python3 -B "$root/releases/r3-efs-v6/job.py" --run-dir "$run" "$@"; }
```

安装应输出 `site=target-npu`、`site_models=465`。重复执行可接续。如果之前自定义了 `--state-dir`、`--checkpoint-dir`、`--results-dir` 或 `--object-dir`，给 `install.py`、启动和查询命令都传原参数；导出时传原状态、检查点和结果目录。固定分片布局安装时给 `install.py` 传 `--shard 1/N`，每个运行实例指定其原有的 `--shard i/N`，每片一个写者。动态共享布局的每个作业使用如下同一条前台启动命令，可随时增加实例或在中断后重提。

```bash
exec python3 -B -u /mnt/efs/tide-v6/releases/r3-efs-v6/job.py --run-dir /mnt/efs/tide-v6/runs/r3-ab-v6
```

平台若要求在单独的作业代码目录选择 Python 启动文件，可直接选择或复制包内的 `r3-job-03/job.py` 到该目录。给它相同的 EFS 绝对路径 `--run-dir`，它会找到该批运行程序。

进入获配容器可给入口加 `--devices` 查看实际授权的芯片和每卡 HBM。控制器只在同一实例上集齐一个任务需要的 rank。持续没有可执行工作时实例按 `--idle-exit` 退出，默认 300 秒。实例退出与完成本站全部工作是两种状态，挂卷查询的 `final_published` 和终包验收给出本站是否完成。仅获配单卡实例时，已有四 rank 配方仍需等待适合的实例。

## 在挂卷客户机查看或接续

```bash
job --status
job --ownership multiscale_timed-d256-x_reverse-mixed9-e7d7132220
job --plan --instances 4 2 1 1
```

`exchange.owned_models` 为本站范围，`onsite_endpoints`、`decisions`、`confirmations` 和 `blocked` 分别给出本站端点、配方、独立确认及阻塞。`site_capacity` 和 `sessions` 展示本站实际获配资源。查具体任务用 `job --status --task 任务ID`。`--plan` 用当前站的真实进度预演；另一站的进度在断联期间未知。查询与取回部分故障代次仍可按原 `CHECKPOINTS.md` 在 EFS 就地进行。

本机使用 `~/r3-window-v6/local-npu/job.py` 和同目录 `runs/r3-ab-v6` 查询。本机有一个持久接续服务，等待原四卡会话自然结束，随后用同一账本启用本站独立选方，按任务宽度重新申请 0–3 范围内的物理卡，完成后导出 `~/Downloads/tide-r3-local-final.tar.gz`。查服务用 `systemctl --user status tide-r3-local-offline-handoff.service`；查运行及接续日志用 `tail -n 40 ~/r3-window-v6/local-npu/{controller,handoff}.log`。

## 目标站完成后带回一次

在目标站挂卷客户机执行以下命令，带回 `target-final.tar.gz` 和旁边的 `.sha256`。终包包含逐项结果、选方、独立确认及其核验依据，检查点权重留站。本站仍有未完成的正式或确认时，导出会给出原因，半成品不会发布成终包。

```bash
job --results --require-site-final --output "$PWD/target-final.tar.gz"
```

本机终包由接续服务生成。将目标两文件放到本机当前目录后，运行以下两条命令。合并器使用本机已验证的更新入口，逐项重算两站的证据；只需 Python 3 和两份小结果包。

```bash
sha256sum -c target-final.tar.gz.sha256
python3 -B "$HOME/r3-window-v6/local-npu/job.py" \
  --merge-results "$HOME/Downloads/tide-r3-local-final.tar.gz" target-final.tar.gz \
  --output merged.json
```

成功时返回 `status=final`、`new_b=466`、`confirmations=466`、`confirmed_relations=1032` 和 `cross_site_relations=3`。`merged.json` 保留每个模型的正式与确认损失、每项匹配的两种差值、两份终包及封存摘要。相同输入可重复校验。

## 科研协议

每站在本站范围内完成同站双种子的质量与速度比较、条件延长、容量裁决和选方。每站冻结自己的全部 12 Mi 正式端点及各 rank 权重摘要之后，使用原冻结评估器，每模型读取 131,072 个保留 token。目标站的 465 个正式端点全部就绪后才开放目标站确认；本机在自己的一个正式端点封存后即可确认。两站均保留封存时的配方。

D256-X_reverse mixed9 与目标站有三条匹配。`dense_total` 和 `dense_active` 指向同一个 Dense 对照，`moe_joint` 指向一个 MoE 对照。站内可观测的匹配照常参与在线排序判断。三条跨站关系在合并时才用两站实际数据重算正式与保留集差值，并按可配对的双种子比较回顾持续排序反转。合并结果中 `cross_site_development.observations` 列出有可比测量的项目；没有配对观测的阶段记为缺测。历史的全批先封存以及运行中交换回执适用于旧入口。
