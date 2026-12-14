# R4 006 现场操作卡

从 002、003、004 或 005 直接安装同一个累计包。卷上已有的工作集、结果和接受过的检查点继续使用。以下命令假设批目录是 `./tide`，可换成实际挂载路径。

## 在原慢机安装

```bash
python3 tide-r4-006.pyz --root ./tide
python3 tide/tide-service.py status --root ./tide
python3 tide/job.py status --root ./tide --brief
```

## 任意 UID 共写

本批卷允许任意容器身份读写时，安装后在能修改本批文件权限的同区挂载机执行一次。如果安装本身遇到权限错误，可先修一次，再回慢机安装。旧协调器在切换前仍可能原子替换文件，因此最后一次修复放在 006 接手后。

```bash
python3 -u tide-r4-006.pyz --root ./tide --repair-permissions
```

它会显示并处理登记的状态、检查点及程序路径。看到“本次合计 … 错误=0”即可。若有“操作不被允许”，用所列文件的属主或有 chmod 权限的账号在同区重跑。若旧作业继续写入私有文件，可在同区重复上面的命令。006 作业与慢机协调器每次写入时按实际父目录权限发布，新建共享目录为 0777，共享分片与回执为 0666。安装后也可从批目录的上级运行 `python3 tide/tide-perms.py --root ./tide --public --check` 检查。原本按共享组运行的站点可继续使用原权限。

看到 `installed=6 running=6` 后隔约两分钟再看一次。服务刚接手或观察间隔超过租期时，须再读到同一会话序号推进，才给它派发或开工。比较同一协调器 PID 下的“本次累计开工”“可发开工”“节点回执读错”和 `running` 的步数。出现节点回执读错时，日志列出具体文件，权限修好后协调器会重试。查阻塞与日志使用以下命令。

```bash
python3 tide/tide-service.py logs --once --root ./tide
python3 tide/job.py errors --root ./tide --by-reason
```

健康的旧作业可继续。旧实例中的执行器及已启动的进程使用其原版本。下一次拉起作业仍用 `exec python3 -u /实际挂载路径/tide/job.py`。首次恢复时先观察现有或少量新作业能开工、有应用进度，再按可用资源补作业。
