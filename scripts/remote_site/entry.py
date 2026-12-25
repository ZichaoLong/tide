"""Project-owned site controller, including mount-only queries."""

import argparse
import json
import math
import os
import re
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "runq"))
from rank import classify, key, read
from install import location, startup_failure
from site_metrics import write
from task_codes import short_code
from site_workload import diagnostic_settings, project


def paths(a, root, *, initialize=False):
    from runqlib.shared_io import ensure_directory, locked

    existing = read(root / "locations.json", {})
    stored_state = location(root, existing, "state", "state")
    state = a.state_dir.resolve() if a.state_dir else stored_state
    stored_attempts = location(root, existing, "attempts", state / "attempts")
    checkpoints = a.checkpoint_dir.resolve() if a.checkpoint_dir else stored_attempts
    site = a.site or existing.get("site")
    if initialize and not existing:
        owners = set(read(root / "base/owners.json").values()) or {"site"}
        if not site and len(owners) == 1:
            site = next(iter(owners))
        if site not in owners:
            raise ValueError(
                "请用 --site 指定本站归属，可选 " + ", ".join(sorted(owners))
            )
    site = site or "site"
    locations = dict(state=os.path.relpath(state, root), attempts=os.path.relpath(checkpoints, root), site=site)
    if existing and (site != existing["site"] or
                     initialize and (state != stored_state or checkpoints != stored_attempts)):
        raise ValueError("当前批次已有不同的状态、检查点目录或站点归属")
    if not initialize and a.state_dir and existing and state != stored_state:
        info = read(state / "site.json", {})
        if (info.get("site"), info.get("base")) != (site, read(HERE / "identity.json")["base"]):
            raise ValueError("给定的挂载机状态目录不属于本批本站")
    if initialize:
        with locked(root / ".site-run.lock"):
            active = read(root / "locations.json")
            if active and active != (existing or locations):
                raise ValueError("另一个实例选用了不同目录")
            ensure_directory(state)
            ensure_directory(checkpoints)
            link = state / "attempts"
            if link.resolve() != checkpoints:
                if link.exists() or link.is_symlink():
                    raise ValueError("attempts belongs to another location")
                try:
                    link.symlink_to(os.path.relpath(checkpoints, state))
                except FileExistsError:
                    if link.resolve() != checkpoints:
                        raise
            if not active:
                write(root / "locations.json", locations)
    return state, site, checkpoints


def register(root, state, site, program):
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal

    base = root / "base"
    owners = read(base / "owners.json")
    raw = project(read(base / "workload.json"), owners, site, program["implementation"])
    frozen = dict(site=site, batch=raw["id"], base=program["base"],
                  implementation=program["implementation"], owners=owners)
    record = state / "site.json"
    # Keep the first absolute path as a hint for 001 readers. A mount alias is
    # independent of the task ownership, scientific implementation and baseline.
    if not atomic_json(record, dict(frozen, root=str(root)), replace=False):
        stored = read(record)
        if any(stored.get(k) != v for k, v in frozen.items()):
            raise ValueError(f"immutable record differs: {record}")
    return Journal(state, raw)


def boot(root, state, site, program, session, backends, probe, cpu_only=False):
    record = dict(
        revision=program["revision"],
        implementation=program["implementation"],
        runq=program["runq"],
        site=site,
        batch=read(root / "base/identity.json")["batch"],
        platform_job=os.environ.get("MA_JOB_ID") or os.environ.get("JOB_ID"),
        session=session,
        host=socket.gethostname(),
        uid=os.getuid(),
        gid=os.getgid(),
        python=sys.version.split()[0],
        arch=platform.machine(),
        image=os.environ.get("TIDE_IMAGE_ID"),
        runtime={
            k: os.environ[k]
            for k in (
                "ASCEND_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES",
                "ASCEND_HOME_PATH",
                "VC_TASK_INDEX",
            )
            if k in os.environ
        },
        paths=[str(root), str(state), str((state / "attempts").resolve())],
        at=time.time(),
    )

    def save():
        write(state / "startup" / (session + ".json"), record)

    save()
    if "npu" in backends:
        from runqlib.cloud_devices import mapping, mask

        has_grant = False
        if not cpu_only:
            masks = [mask(name) for name in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")]
            if set() not in masks:
                record["device_nodes"] = sorted(
                    p.name for p in Path("/dev").glob("davinci[0-9]*") if p.name[7:].isdigit()
                )
                has_grant = any(masks) or bool(record["device_nodes"])
        if not has_grant:
            record["device_status"] = "cpu_only" if cpu_only else "no_grant"
            save()
            if "cpu" not in backends:
                raise ValueError("DEVICE 本站只有 NPU 配方，本实例未获配可见卡")
        else:
            try:
                proc = subprocess.run(
                    ["npu-smi", "info", "-m"], capture_output=True, text=True, errors="replace", timeout=10
                )
            except (OSError, subprocess.SubprocessError) as error:
                raise ValueError(f"DEVICE npu-smi info -m {error}") from error
            record.update(
                device_table=(proc.stdout + proc.stderr)[:24000],
                device_rc=proc.returncode,
            )
            save()
            if proc.returncode:
                raise ValueError("DEVICE npu-smi info -m rc=" + str(proc.returncode))
            try:
                rows = mapping(proc.stdout)
            except ValueError as error:
                raise ValueError("DEVICE " + str(error)) from error
            if not rows:
                raise ValueError("DEVICE no granted accelerator chips")
            record["devices"] = rows
            save()
    if probe:
        try:
            p = subprocess.run(
                probe,
                cwd=HERE / "app",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
            )
            if p.returncode:
                cat, phase, fact = classify(p.stdout)
                record.update(
                    probe_log=p.stdout[-24000:], error=f"{cat} {phase} {fact}"
                )
                raise ValueError(record["error"])
        finally:
            save()
    save()
    print(
        f"START rev={program['revision']} site={site} session={session[:12]} npu={len(record.get('devices', []))} root={root}",
        file=sys.stderr, flush=True,
    )
    return record


def diagnostic_queue(j, revision=None):
    from runqlib.shared_io import atomic_json, locked

    changed = False
    for p in (j.path / "debug/pending").glob("*.json"):
        candidate = read(p)
        if not candidate:
            continue
        task = candidate["task"]
        state = j.get(task)
        if (
            state["generation"] != candidate["generation"]
            or state["state"] == "accepted"
        ):
            p.unlink(missing_ok=True)
            continue
        if state["state"] != "blocked":
            continue
        signature = candidate["signature"]
        owner = j.path / "debug/signatures" / (signature + ".json")
        # A family may span several tasks. Serialize the one diagnostic allowance,
        # then let the task CAS arbitrate with manual retry. A crashed selector
        # leaves enough information to read or complete that exact CAS.
        with locked(owner.with_suffix(".lock")):
            intent = read(owner)
            if intent and "revision" in intent:
                original = j.get(intent["task"])
                if original["revision"] == intent["revision"]:
                    changed = bool(j.inspect(original, intent["spec"], labels=intent["labels"])) or changed
                winner = read(j.file(intent["task"], intent["revision"] + 1), {})
                if winner.get("inspection_spec") != intent["spec"]:
                    owner.unlink()
                    intent = None
            if not intent and j.get(task) == state:
                if revision is None:
                    revision = read(HERE / "identity.json")["revision"]
                cfg = j.config["tasks"][task]["metadata"]["diagnostic"]
                spec = dict(diagnostic_settings(cfg), signature=signature)
                labels = ({"release_picker": "1"} if j.raw.get("rolling") else dict(program={"min": revision}))
                atomic_json(owner, dict(candidate, revision=state["revision"], spec=spec, labels=labels))
                changed = bool(j.inspect(state, spec, labels=labels)) or changed
        p.unlink(missing_ok=True)
    return changed


def join_diagnosis(state, failure):
    """Read only the end of the failed session's log. Never scan the startup tree."""
    sid = failure.get("session")
    if (not str(failure.get("reason", "")).startswith("JOIN rc=")
            or not isinstance(sid, str) or not re.fullmatch("[0-9a-f]{32}", sid)):
        return failure
    try:
        with (state / "startup" / (sid + ".join.log")).open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 8192))
            lines = stream.read(8192).splitlines()
    except OSError:
        return failure
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict) and event.get("schema") == "runq.v1" and event.get("error"):
            if str(event["error"]).startswith("unknown logical task: runq-restore-check-v1-"):
                return dict(failure, join_failure="auxiliary_task_mismatch")
            break
    return failure


def run(a, root):
    from field_status import event, maintain

    program = read(HERE / "identity.json")
    session = uuid.uuid4().hex
    state, site = None, a.site

    def fault(error):
        summary = dict(
            revision=program["revision"],
            session=session,
            site=site,
            at=time.time(),
            reason=" ".join(str(error).split())[:350],
        )
        if state is not None:
            path = state / "startup" / (session + ".json")
            try:
                write(path, dict(read(path, {}) or summary, error=str(error)[:350]))
            except OSError:
                pass
        startup_failure(root, summary, state)

    try:
        coordinated = program.get("coordination") == "mount"
        state, site, _ = paths(a, root, initialize=not coordinated)
        if coordinated:
            from runqlib.work_ledger import Journal
            if not read(state / "authority/host.json") or not (state / "view/batch.json").is_file():
                raise ValueError("COORDINATOR 请先在指定挂载机启动 job.py coordinator，待出现 READY")
            j = Journal(state)
            closed = read(state / "authority/closing.json", {})
            if a.action == "run" and closed.get("batch_id") == j.identity:
                return dict(outcome="complete", counts={"accepted": closed["accepted"]})
        else:
            j = register(root, state, site, program)
        rolling = bool(j.raw.get("rolling"))
        backends = {v["backend"] for t in j.config["tasks"].values() for v in t["variants"]}
        if rolling and (not backends or backends == {"cpu"}):
            backends = {"cpu", "npu"}
        cpu_only = a.cpu_only or os.environ.get("RUNQ_DISABLE_NPU") == "1"
        start = boot(root, state, site, program, session, backends, a.probe, cpu_only)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        fault(error)
        raise
    if a.action == "check":
        return dict(status="ready", session=session, devices=start.get("devices", []))
    from runqlib import container
    from runqlib.shared_io import set_file_mode

    env = dict(os.environ, RUNQ_EXECUTOR="container")
    if coordinated:
        env["RUNQ_COORDINATED"] = "1"
    if not start.get("devices"):
        env.update(ASCEND_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="-1", RUNQ_DISABLE_NPU="1")
    labels = dict(
        program=str(program["revision"]), implementation=program["implementation"], executor=program["runq"]
    )
    if rolling:
        labels["release_picker"] = "1"
    local_limit = env.get("TIDE_R4_LOCAL_IO_SLOTS")
    if local_limit and coordinated and (HERE / "app/r4_decisions.py").is_file():
        if not local_limit.isascii() or not local_limit.isdigit() or int(local_limit) < 1:
            raise ValueError("TIDE_R4_LOCAL_IO_SLOTS 需要正整数")
        labels["checkpoint_local_slots"] = local_limit
    event(state, action="join", session=session, program=program["revision"],
          job=start.get("platform_job"), chips=len(start.get("devices", [])))
    with tempfile.TemporaryDirectory(prefix="tide-node-") as tmp:
        queue = Path(tmp) / "queue"
        env["RUNQ_HOME"] = str(queue)
        args = [
            str(HERE / "runq/runq"),
            "--json",
            "--root",
            str(queue),
            "batch",
            "join",
            str(state),
            "--labels",
            json.dumps(labels),
        ]
        if coordinated and rolling and program["batch"].startswith("tide-r5-"):
            args += ["--trial-entry", str(HERE / "trial_rank.py")]
        if a.idle_seconds is not None:
            args += ["--idle-seconds", str(a.idle_seconds)]
        if a.domain:
            args += ["--domain", a.domain]
        try:
            next_maintenance = 0
            last_error = None
            while True:
                added = False
                initial_revision = j.plan()["revision"] if rolling else None
                with (state / "startup" / (session + ".join.log")).open("ab") as log:
                    set_file_mode(log.fileno(), state / "startup")
                    p = subprocess.Popen(
                        args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                    try:
                        while p.poll() is None:
                            if not coordinated and not rolling:
                                added = diagnostic_queue(j, program["revision"]) or added
                            if not coordinated and rolling and time.monotonic() >= next_maintenance:
                                try:
                                    maintain(root, state, j, diagnostic_queue)
                                    last_error = None
                                except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
                                    if last_error != str(error):
                                        fault(error)
                                        print(f"SITE decision session={session[:12]} {error}", file=sys.stderr, flush=True)
                                    last_error = str(error)
                                next_maintenance = time.monotonic() + 5
                            try:
                                p.wait(timeout=1)
                            except subprocess.TimeoutExpired:
                                pass
                    finally:
                        if p.poll() is None:
                            p.terminate()
                            p.wait()
                if p.returncode:
                    raise RuntimeError(
                        f"JOIN rc={p.returncode} session={session} 查看 startup/{session}.join.log"
                    )
                if coordinated:
                    break
                # A final diagnostic may have become eligible after join's last tick.
                if rolling:
                    if maintain(root, state, j, diagnostic_queue, final=True):
                        continue
                    if j.plan()["revision"] != initial_revision:
                        from runqlib.work_view import overview
                        if overview(state)["counts"].get("pending"):
                            continue
                else:
                    added = diagnostic_queue(j, program["revision"]) or added
                if added and any(
                    s["state"] == "pending" and s.get("reason") == "bounded_diagnostic"
                    for s in j.refresh().values()
                ):
                    continue
                break
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            fault(error)
            raise
        finally:
            for path in (queue / "services").glob("*.service.json"):
                container.stop_service(queue, path.name[:-5])
    from runqlib.work_view import overview

    counts = overview(state)["counts"]
    total = len(j.config["tasks"])
    result = outcome(counts, total, "instance_idle")
    if rolling and result == "complete" and not j.plan()["sealed"]:
        result = "open_idle"
    event(state, action="exit", session=session, outcome=result, job=start.get("platform_job"),
          chips=len(start.get("devices", [])), program=program["revision"])
    return dict(
        session=session,
        counts=counts,
        finished=result == "complete",
        outcome=result,
    )


def outcome(counts, total, unfinished):
    terminal = counts.get("accepted", 0) + counts.get("withdrawn", 0)
    if terminal == total:
        return "complete"
    if terminal + counts.get("blocked", 0) == total:
        return "blocked"
    return unfinished


def describe(state, attempts, row, nodes, *, detail=False):
    from runqlib.work_members import node_report

    row = dict(row)
    owner = row.get("owner")
    mode = row["state"]
    area = attempts / key(row["task"]) / str(row["generation"])
    if detail and row["generation"] > 0:
        row["attempt_dir"] = str(area)
    if detail and row.get("revision") is not None:
        # A single immutable revision is sufficient, even on a slow remote mount.
        head = read(state / "transitions" / f"{key(row['task'])}.{row['revision']}", {})
        if head.get("capacity_floor"):
            row["capacity_floor"] = head["capacity_floor"]
        if head.get("capacity_failures"):
            row["capacity_history"] = [
                f"g{v['generation']} {v['variant']} {v['kind']}" for v in head["capacity_failures"]
            ]
        if mode == "accepted":
            usage = read(area / "result-r0.json", {}).get("resources", {})
            profile = usage.get("execution_profile")
            if profile:
                row["execution"] = dict(micro=usage["microbatch_rows_per_rank"], mode=profile["mode"],
                    tile=profile["tile"], tier=profile["tier"], evaluation_rows=usage["evaluation_rows"],
                    scaled_steps=sum(v["scaled_steps"] for v in usage["execution_segments"]
                                     if v["key"][0] == row["task"]))
    if mode == "pending" or mode == "accepted":
        if detail and row.get("attempt_dir") and (area / "rank-0.log").is_file():
            row["rank_log"] = str(area / "rank-0.log")
        return row
    if mode == "opening" and not owner:
        return row
    if mode in ("blocked", "historical"):
        failed = read(state / "errors" / key(row["task"]) / f"{row['generation']}.json", {})
        row.update(label="阻塞" if mode == "blocked" else "历史尝试", short=failed.get("short"))
        if detail and type(failed.get("rank")) is int:
            row["rank_log"] = str(area / f"rank-{failed['rank']}.log")
        if detail and not row.get("short"):
            gate = read(area / "prelaunch-return.json", {})
            receipt = read(area / "node-0.json", {})
            if gate:
                row["short"] = "开工前退回 " + str(gate.get("reason", "?"))
            else:
                match = re.search(r"rank (\d+) exited", str(receipt.get("reason", "")))
                rank_id = int(match[1]) if match else 0
                trace = area / f"rank-{rank_id}.log"
                row["rank_log"] = str(trace)
                try:
                    with trace.open("rb") as f:
                        f.seek(max(0, trace.stat().st_size - 65536))
                        category, phase, fact = classify(f.read().decode(errors="replace"))
                    row["short"] = f"r{rank_id} {phase} {category} {fact}"
                except FileNotFoundError:
                    row["short"] = (f"{receipt.get('reason') or row.get('reason') or '待回执'}，"
                                    f"未见 rank-{rank_id}.log，节点队列编号 {receipt.get('id', '?')}")
        if not detail:
            return row
        if row.get("rank_log") and "OOM" in str(row.get("short")):
            try:
                with Path(row["rank_log"]).open("rb") as f:
                    f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                    frames = re.findall(r'File ".*?/(weighted_mean|scaled_arithmetic|parameters|reception)\.py", line (\d+), in (\w+)',
                                        f.read().decode(errors="replace"))
                if frames:
                    row["operator_trace"] = " → ".join(f"{n}.py:{line} {fn}" for n, line, fn in frames[-5:])
            except OSError:
                pass  # The archived rank summary still identifies the failure.
    if owner and owner not in nodes:
        nodes[owner] = node_report(state, owner) or {}
    heartbeat = nodes.get(owner, {})
    sampled = heartbeat.get("at")
    age = round(time.time() - sampled) if sampled else None
    status, reason = None, row.get("reason")
    progress = read(area / "progress-r0.json") if detail or mode == "running" else None
    rank = {}
    if detail or mode == "running" and not progress:
        rank = read(area / "application-r0.json", {})
    if detail or mode in ("claimed", "handover", "opening"):
        receipt = read(area / "node-0.json", {})
        status = receipt.get("state")
        reason = receipt.get("reason") or reason
    if mode in ("blocked", "historical"):
        label = row["label"]
    elif heartbeat.get("stopped"):
        label = "原实例已退出"
    elif age is None:
        label = "缺实例心跳"
    elif age < 0 or age >= heartbeat.get("lease_seconds", 90):
        label = "心跳待核对"
    elif status == "queued" or mode == "opening":
        label = "等整组资源"
    elif rank.get("phase") == "started" or progress:
        label = "业务已开工"
    elif mode == "claimed":
        label = "已认领，等待开工回执"
    else:
        label = mode
    if detail and not row.get("rank_log") and rank:
        row["rank_log"] = str(area / "rank-0.log")
    return dict(
        row, heartbeat_seq=heartbeat.get("seq"), heartbeat_at=sampled,
        heartbeat_age=age, label=label, session_ended=heartbeat.get("stopped", False),
        queue_state=status, wait=reason, phase=rank.get("phase"),
        program_revision=rank.get("revision") or heartbeat.get("labels", {}).get("program"),
        training_revision=rank.get("revision"),
        progress=progress,
    )


def task_line(row):
    fields = [short_code(row["task"]), f"g{row['generation']}", row["state"]]
    if row.get("short"):
        fields.append(row["short"])
    else:
        for name in ("label", "wait", "reason"):
            if row.get(name) and row[name] not in fields:
                fields.append(row[name])
        for variant, reason in (row.get("wait_reasons") or {}).items():
            from runqlib.work_cli import REASONS

            explanation = REASONS.get(reason)
            fields.append(f"{variant}={explanation} ({reason})" if explanation else f"{variant}={reason}")
        if row["state"] == "pending" and not row.get("wait_reasons"):
            fields.append("尚无本次调度读数")
    required = row.get("required_labels", {}).get("program")
    if required:
        fields.append(f"最低程序版={required['min']}" if isinstance(required, dict) else f"程序版={required}")
    for source, label in (("program_revision", "训练程序版" if row.get("training_revision") else "实例程序版"),
                          ("heartbeat_seq", "心跳序号"),
                          ("heartbeat_age", "距采样秒")):
        if row.get(source) is not None:
            fields.append(f"{label}={row[source]}")
    if row.get("decision_at") is not None:
        fields.append("调度采样=" + time.strftime("%F %T", time.localtime(row["decision_at"])))
    if row.get("progress"):
        progress = row["progress"]
        fields += [f"{k}={progress[k]}" for k in ("step", "tokens") if k in progress]
        if row.get("attempt_dir") and progress.get("saved_tokens") is not None:
            fields.append(f"已保存目标数={progress['saved_tokens']}")
    profile = row.get("execution") or row.get("progress") or {}
    if "tier" in profile:
        mode = {"none": "无", "reception": "接收", "regions": "区域"}.get(profile["mode"], "?")
        fields.append(f"档{profile['tier']} 微批上限{profile['micro']} 重算={mode} 块={profile['tile']}Mi")
        for field, title in (("retries", "数值重试"), ("evaluation_rows", "评估微批上限"),
                             ("scaled_steps", "本段缩放步")):
            if field in profile:
                fields.append(f"{title}={profile[field]}")
    if row.get("capacity_floor"):
        fields.append(f"最低回退档=t{row['capacity_floor']}")
    if row.get("capacity_history"):
        fields.append("显存回退=" + " → ".join(row["capacity_history"]))
    if row.get("attempt_dir"):
        fields.append("现场目录=" + row["attempt_dir"])
    if row.get("rank_log"):
        fields.append("日志=" + row["rank_log"])
    if row.get("operator_trace"):
        fields.append("调用=" + row["operator_trace"])
    return "  ".join(fields)


def rolling_authority(authority):
    """Old worker sessions pick current at launch. Separate their new memory observations."""
    class RollingAuthority(authority):
        def inventory(self, key, placements):
            local = super().inventory(key, placements)
            labels = local.get("labels", {})
            if labels.get("release_picker") == "1":
                # The worker's program number identifies its controller. Keep it
                # intact. runq compares the complete label set on placement.
                local["labels"] = dict(labels, reception_tiles="1")
            return local

    return RollingAuthority


QUICK_HELP = """R5 常用命令    python3 job.py 命令 [参数]
  now                       查看心跳、空卡、进度、阻塞和磁盘估算
  probes                    首批探针与恢复，查看能否扩容
  groups                    各组用途、进度、可带回的里程碑
  group J                   展开 J 组，group mix 查看采样对照
  storage                   项目估算，--detail 看分组，慢机 pause/resume 控制跨代回收
  long --all                全部长任务。long --eight --running 查建议 8 卡的未满运行项
  pilots [短码 ...]         看同档首测名额和证据。慢机 pilots add 待领短码 申请增额
  resize                    看扩卡设置和请求。慢机 resize 8 短码 [短码 ...] 指定扩卡
  resources                 分卡型空位和调度策略。waiting --group J 看待派，deps 4910 查前置
  running                   查看运行中和已认领的任务
  errors --by-reason        阻塞原因，errors 查短码，oom 查显存失败与恢复
  task 短码                 查看现场和日志，追加 --detail 看历代方案、卡型和恢复步
  service                   协调器状态，service logs 跟踪日志，startup 查启动错误
排查进度    now --watch 60 查步号，handovers --hours 1 查让卡，io --hours 1 查保存
带回结果    export --output r5-01.json.gz
只带一组    export --group E --only --output r5-e.json.gz
查看细节    long、resize、pilots、export 后加 --help 查看示例
平台作业用 python3 -u /挂载路径/tide/job.py，不带命令会启动实例。
完整参数用 python3 job.py --help-all，部署和更新见同目录的开跑.md。"""


SCHEDULING_HELP = """R5 长任务与首测    python3 job.py 命令 [参数]
  long [短码 ...]           默认前 20 项，指定短码时列全部匹配项
  long --all                全部，也可 --limit 50 或 --start 21 --limit 20
  long --eight --running    建议 8 卡且还未用足的运行项，--detail 看候选拒绝原因
  pilots [短码 ...]         首测名额、在用方案、运行时间、峰值、缺失证据和待领项
  resize                    查看三项设置和协调器最近采样的请求
写操作限原自管慢机，使用全站唯一的 4 至 12 位短码。批量登记有一项不合格就整批不写。
  resize 8 短码 [短码 ...]  不等稳定期和成功冷却。先独立试跑指定宽度，可用 2/4
  resize 8 短码 --force     跳过测速收益和成功窗口，仍检查显存、恢复、安全与失败退避
  resources                 空位、可派、依赖、首测和试跑。resources auto 恢复自动
  resources abundant        暂用充裕策略 180 分钟，可加 --minutes 60。紧张用 scarce
  waiting --group J         分开列待派与等依赖。默认前20，--all 看全部，可用 --start 和 --limit
  deps 4910                 查看直接前置、未满足链和直接后继
  pilots add 短码           仅为待领任务申请有证据的临时首测名额
  resize cancel 短码        撤销扩卡请求。撤销首测请求用 pilots cancel 短码
请求默认 120 分钟，可加 --minutes 60。重放不续期，撤销不回滚已发交还。
  resize prepare-off        只关预留整组和试跑前整理，恢复用 resize prepare-on
  resize baseline/advanced  基础或增强策略，新增扩卡任务的试跑接收端须为 030 及以上
  resize off/on             暂停或重开主动扩卡、试跑与整理"""


EXPORT_HELP = """R5 结果    python3 job.py 命令 [参数]
带回结果    export --output r5-01.json.gz
只带差异    export --previous r5-01.json.gz --output r5-02.json.gz --delta diff.json.gz
只带一组    export --group E --only --output r5-e.json.gz
里程碑齐备  export --group mix-first --only --at-mi 12 --output mix12.json.gz
J 组用 group J 查看。recipe 配方，receive 接收，route 路由，follow 指定长训。"""


RESIZE_FLAGS = {
    "enabled": ("pause-resize", "on", "off"),
    "advanced": ("baseline-resize", "advanced", "baseline"),
    "prepare": ("pause-prepare", "prepare-on", "prepare-off"),
}


def resize_settings(state):
    return {name: not (state/"authority"/flag).exists() for name,(flag,_,_) in RESIZE_FLAGS.items()}


def resize_status(state, as_json):
    saved = resize_settings(state)
    pulse = read(state/"authority/status.json", {})
    sampled = pulse.get("resize") or {}
    seen = {key:sampled.get(key) for key in saved}
    age = round(time.time()-pulse["at"]) if "at" in pulse else None
    if as_json:
        print(json.dumps(dict(settings=saved, sampled=seen, at=pulse.get("at"),
                              revision=pulse.get("revision"), age_s=age, requests=sampled.get("requests", {}))))
        return

    def labels(data):
        return "  ".join("?" if data[k] is None else on if data[k] else off
                         for k,(_,on,off) in RESIZE_FLAGS.items())
    print("已登记", labels(saved))
    if age is not None:
        print(f"协调器 {pulse.get('revision','?')}  {age} 秒前", labels(seen))
    else:
        print("尚无协调器采样")
    print("预留整组和试跑前整理需 on、advanced、prepare-on 同时启用。普通派单和抢占恢复始终保留。")
    if sampled.get("requests"):
        from r5_controls import display_requests
        display_requests(sampled["requests"], sampled.get("active", {}))
    else:
        print("最近采样未见待处理人工请求。")


def main():
    p = argparse.ArgumentParser(
        prog="job.py", usage="%(prog)s [命令] [参数]", add_help=False, allow_abbrev=False,
        description="挂载机查看与作业执行。不带命令会启动实例。默认使用 job.py 所在的安装目录。",
    )
    p.add_argument("-h", "--help", action="store_true", help="查看常用命令，也可用 job.py help")
    p.add_argument("--help-all", action="help", help="列出全部命令与参数")
    p.add_argument("--root", type=Path, required=True, help="指定其他安装目录，job.py 默认自动定位")
    p.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=(
            "now",
            "storage",
            "long",
            "pilots",
            "resize",
            "waiting",
            "deps",
            "probes",
            "groups",
            "group",
            "running",
            "oom",
            "errors",
            "task",
            "startup",
            "service",
            "resources",
            "handovers",
            "io",
            "export",
            "run",
            "check",
            "check-share",
            "coordinator",
            "status",
            "brief",
            "pace",
            "apply",
            "snapshot",
            "seal",
            "import",
            "retry",
            "rebuild",
            "results",
            "merge",
            "version",
            "verify",
            "help",
        ),
    )
    p.add_argument("args", nargs="*")
    p.add_argument("--state-dir", type=Path)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--site")
    p.add_argument("--domain")
    p.add_argument("--idle-seconds", type=float, default=300)
    p.add_argument("--cpu-only", action="store_true", help="本实例只接 CPU 配方，跳过设备探测")
    p.add_argument("--fail-on-blocked", action="store_true", help="运行结束时若全站只剩阻塞项，以 3 退出")
    p.add_argument("--install-service", action="store_true", help="将协调器登记为本机 systemd 用户服务")
    p.add_argument("--round", help="两个实例共用的一次卷测试名")
    p.add_argument("--wait", type=int, default=60)
    p.add_argument("--probe", nargs=argparse.REMAINDER)
    p.add_argument("--generation", type=int, help="查阅或重派指定的任务代次")
    p.add_argument("--repair", action="store_true", help="retry 单项按 021 接收修复重派，可用 --generation 限定代次")
    p.add_argument("--by-reason", action="store_true", help="errors 汇总全部当前阻塞代次的原因")
    p.add_argument("--reason", help="retry 只重派选定原因。OOM-008 只选本次修复覆盖的旧前向显存错误")
    p.add_argument("--yes", action="store_true", help="retry --reason 执行本次匹配的清单")
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--all", action="store_true", help="long 或 waiting 列出全部")
    p.add_argument("--start", type=int, help="long 或 waiting 从筛选后的第几项开始，默认 1")
    p.add_argument("--limit", type=int, help="long 或 waiting 最多显示的任务数")
    p.add_argument("--eight", action="store_true", help="long 只列建议 8 卡且当前不足 8 卡的任务")
    p.add_argument("--running", action="store_true", help="long 只列运行项")
    p.add_argument("--force", action="store_true", help="指定扩卡跳过收益门槛，保留安全核验")
    p.add_argument("--minutes", type=int, help="指定扩卡、首测或资源策略有效分钟，1 至 1440")
    p.add_argument("--output", type=Path)
    p.add_argument("--previous", type=Path, help="上次保留的全站小表")
    p.add_argument("--delta", type=Path, help="相对上次全站小表的差异文件")
    p.add_argument("--at-mi", type=int, help="指定工作组已确认的同一里程碑")
    p.add_argument("--through", help="导出前要求此阶段定员并完成，可配合 --group")
    p.add_argument("--group", help="研究组或工作组，例如 E")
    p.add_argument("--only",action="store_true",help="仅导出指定组成员与本组结果")
    p.add_argument("--stage", help="快照要求此阶段的全部成员和科研裁决均已完成")
    p.add_argument("--brief", action="store_true", help="显示作业变化、所需卡组、待恢复及交卡回执")
    p.add_argument("--hours", type=float, default=6, help="pace、handovers 或 io 回看小时数，默认 6")
    p.add_argument("--watch", type=int, default=0, help="now 或 pace 间隔指定秒数再看同代步号")
    p.add_argument("--readers", type=int, choices=range(1, 17), default=6, help="pace 小文件读取并发")
    p.add_argument("--json", action="store_true")
    p.add_argument("--detail", action="store_true", help="long 展开拒绝原因，task 展开代次，storage 展开分组、较早保存和大项")
    p.add_argument("--quota-gib", type=float, help="storage 设置项目参考配额，单位 GiB，默认按十进制 2 TB")
    for flag in ("--data_url", "--train_url", "--ckpt_url"):
        p.add_argument(flag, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.help or a.action == "help":
        if read(HERE / "identity.json", {}).get("batch", "").startswith("tide-r5-"):
            if a.action in ("long", "pilots", "resize", "resources", "waiting", "deps"):
                print(SCHEDULING_HELP)
            elif a.action == "export":
                print(EXPORT_HELP)
            else:
                print(QUICK_HELP)
        else:
            p.print_help()
        return
    if a.action != "long" and (a.eight or a.running):
        p.error("--eight、--running 仅用于 long")
    if a.action not in ("long", "waiting") and (a.all or a.start is not None or a.limit is not None):
        p.error("--all、--start、--limit 仅用于 long 或 waiting")
    if a.action=="waiting" and (a.all and a.limit is not None or
            any(x is not None and x<1 for x in (a.start,a.limit))):
        p.error("waiting 使用 --all 或 --limit 正整数，--start 从 1 开始")
    directed = a.action == "resize" and a.args and a.args[0] in ("2","4","8")
    if a.force and not directed:
        p.error("--force 仅用于 resize 2/4/8 短码")
    if a.minutes is not None and (not 1 <= a.minutes <= 1440 or not (
            directed or a.action == "pilots" and a.args[:1] == ["add"]
            or a.action == "resources" and a.args in (["abundant"], ["scarce"]))):
        p.error("--minutes 仅用于指定扩卡、首测增额或临时资源策略，范围 1 至 1440")
    if not math.isfinite(a.idle_seconds) or a.idle_seconds <= 0:
        p.error("--idle-seconds 必须是有限正数")
    root = a.root.resolve()
    # Check each actual parent at publication, including directories repaired after startup.
    os.environ["RUNQ_SHARED_PUBLIC"] = "1"
    program = read(HERE / "identity.json")
    if a.action == "storage":
        if a.args and a.args not in (["pause"], ["resume"]):
            p.error("使用 storage [--detail] [--quota-gib 数字]，自管慢机可用 storage pause 或 storage resume")
        from r5_storage import display
        state, _, _ = paths(a, root)
        if a.args:
            if a.json or a.detail or a.quota_gib is not None or not program["batch"].startswith("tide-r5-"):
                p.error("只用 storage pause 或 storage resume")
            from runqlib.work_authority import operator_turn
            with operator_turn(state):
                flag = state / "authority/pause-history"
                if a.args == ["pause"]:
                    write(flag, dict(at=time.time()))
                else:
                    flag.unlink(missing_ok=True)
            print("已登记跨代回收设置，下次采样生效，在途回收仍会完成。训练与同代保留策略不变。")
            return
        return display(root, state, detail=a.detail, quota=a.quota_gib, as_json=a.json)
    if a.quota_gib is not None:
        p.error("--quota-gib 只适用于 storage")
    if a.detail and a.action not in ("task", "long"):
        p.error("--detail 只适用于 task、long 或 storage")
    if a.action in ("snapshot", "seal", "import", "export") and not a.output:
        p.error(a.action + " 需要 --output 文件")
    if a.stage is not None and a.action != "snapshot":
        p.error("--stage 仅用于 snapshot")
    if a.output is None:
        a.output = Path("result.json")
    if a.install_service and a.action != "coordinator":
        p.error("--install-service 只适用于 coordinator")
    if a.repair and (a.action != "retry" or len(a.args) != 1 or a.reason is not None or a.yes):
        p.error("--repair 仅用于 retry 单个任务，不能和 --reason、--yes 合用")
    if a.by_reason and a.action != "errors":
        p.error("--by-reason 用于 errors")
    if (a.reason is not None or a.yes) and (a.action != "retry" or a.args):
        p.error("--reason 和 --yes 用于按原因批量 retry")
    if (a.previous or a.delta) and (a.action != "export" or not a.previous or not a.delta or a.only):
        p.error("全站增量用 export --previous 旧全表 --output 新全表 --delta 差异")
    if a.only and (a.action != "export" or not a.group):
        p.error("--only 需要 export --group 组名")
    if a.action != "export" and (a.through or a.group and a.action != "waiting"):
        p.error("--through 和 --group 用于 export，查看分组请用 group E")
    if a.at_mi is not None and (a.action != "export" or not a.group or a.through):
        p.error("--at-mi 需要 export --group，不能与 --through 混用")
    if a.action in ("resize", "pilots") and a.args and a.args[0] in (
            ("2", "4", "8", "cancel") if a.action == "resize" else ("add", "cancel")):
        if len(a.args) < 2 or a.json or not program["batch"].startswith("tide-r5-"):
            p.error("使用 resize 8 短码、pilots add 短码或对应的 cancel 短码")
        from r5_controls import adjust
        state, _, _ = paths(a, root)
        return adjust(state, a.action, a.args[0], a.args[1:], a.minutes or 120, a.force)
    if a.action == "pilots":
        from r5_controls import display_pilots
        state, _, _ = paths(a, root)
        return display_pilots(state, a.args, a.json)
    if a.action == "resize":
        state, _, _ = paths(a,root)
        if not a.args:
            return resize_status(state, a.json)
        selection = next(((f,a.args==[off]) for f,on,off in RESIZE_FLAGS.values()
                          if a.args in ([on],[off])), None)
        if not selection or a.json:
            p.error("使用 resize [--json] 或 resize on/off/advanced/baseline/prepare-on/prepare-off")
        from runqlib.work_authority import operator_turn
        with operator_turn(state):
            flag = state / "authority" / selection[0]
            if selection[1]:
                write(flag, dict(at=time.time()))
            else:
                flag.unlink(missing_ok=True)
        print("已登记主动扩卡、试跑与整理设置", a.args[0], "下一次维护生效，已交还的任务仍可恢复")
        return
    if a.action == "long":
        from research_groups import show_long
        state, _, _ = paths(a,root)
        if a.page < 0 or a.page and (a.all or a.start is not None):
            p.error("long --page 从 0 开始，不能与 --all 或 --start 合用")
        first = a.start if a.start is not None else 1 + a.page * (a.limit or 20)
        return show_long(state, a.json, a.args, show_all=a.all, limit=20 if a.page and a.limit is None else a.limit,
                         start=first, eight=a.eight, running=a.running, detail=a.detail)
    if a.action == "oom":
        from research_groups import display_oom
        state, _, _ = paths(a, root)
        return display_oom(state, a.json)
    if a.action == "probes":
        from research_groups import display_probes
        state, _, _ = paths(a,root,initialize=False)
        return display_probes(state,a.json)
    if a.action in ("now","io","handovers","service","export"):
        name,options = {
            "now":("tide-now.py",["--watch",str(a.watch)]),
            "io":("tide-io.py",["--minutes",str(max(1,round(a.hours*60)))]),
            "handovers":("tide-now.py",["--audit",str(max(1,round(a.hours*60)))]),
            "service":("tide-service.py",a.args or ["status"]),
            "export":("tide-return.pyz",["export","--output",str(a.output)]),
        }[a.action]
        if a.at_mi is not None:
            options.extend(["--at-mi",str(a.at_mi)])
        if a.only:
            options.append("--only")
        if a.previous:
            options.extend(["--previous", str(a.previous), "--delta", str(a.delta)])
        if a.group:
            options.extend(["--group",a.group])
        if a.through:
            options.extend(["--through",a.through])
        if a.action=="service" and options not in (["status"],["logs"]):
            p.error("service 允许 status 或 logs")
        result = subprocess.run([sys.executable, str(root / name), *options, "--root", str(root)])
        raise SystemExit(result.returncode)
    if a.action in ("group","groups"):
        if len(a.args) != int(a.action=="group"):
            p.error("使用 groups 或 group E")
        from research_groups import display
        state, _, _ = paths(a,root)
        return display(root,state,a.args[0] if a.args else None,a.json)
    if a.action in ("waiting", "deps", "resources") and program["batch"].startswith("tide-r5-"):
        from r5_controls import dispatch_view
        state, _, _ = paths(a, root)
        return dispatch_view(state, a)
    if a.action=="resources":
        a.action="status"
    if a.action == "pace":
        if a.args or a.watch < 0 or not math.isfinite(a.hours) or a.hours <= 0 or a.json:
            p.error("pace 使用 --hours 正数 [--watch 非负秒数] [--brief]，输出为文本")
        from pace import report
        state, _, attempts = paths(a, root)
        return report(a, state, attempts)
    if a.action == "coordinator":
        from runqlib.work_authority import Authority, singleton, operator_turn
        from field_status import collect_events, collect_failures, maintain
        from mount_check import service
        if program.get("coordination") != "mount":
            p.error("此累计版未选择挂载机协调")
        state, _, _ = paths(a, root)
        if a.install_service:
            from coordinator_service import install
            return install(root, state, a)
        with singleton(state):
            hints = None
            with operator_turn(state):
                state, site, _ = paths(a, root, initialize=True)
                j = register(root, state, site, program)
                if getattr(Authority, "protocol", 1) >= 2:
                    if (HERE / "app/r4_decisions.py").is_file():
                        from runqlib.shared_io import atomic_json
                        atomic_json(state / "authority/horizon.json", dict(batch_id=j.identity,
                                    revision=j.revision, bounded=False), replace=False)
                    # Locked R4 base files still say four slots. New single-instance
                    # attempts publish locally. Give the older ranks a wider bridge.
                    options = {}
                    if (HERE / "app/r4_decisions.py").is_file() and program["revision"] >= 7:
                        options = dict(checkpoint_slots=32, checkpoint_workers=16)
                        if program["revision"] >= 8 and j.control.rolling:
                            Authority = rolling_authority(Authority)
                            if program["revision"] >= 9 and (root / "base/inputs/research.json").is_file():
                                from r4_dispatch import Hints
                                options["hints"] = hints = Hints(j, root)
                    manager = Authority(j, revision=program["revision"], **options)
                    manager.resize_enabled = not (state / "authority/pause-resize").exists()
                    if hints and program["batch"].startswith("tide-r5-"):
                        from trial_bridge import attach
                        from r4_dispatch import Pilots
                        hints.pilots = Pilots(j,program["application_sha256"])
                        attach(manager, program)
                        manager.surplus_enabled = True
                        manager.adaptive_enabled = True
                        manager.advanced = not (state / "authority/baseline-resize").exists()
                        manager.prepare_enabled = not (state / "authority/pause-prepare").exists()
                    manager.tick(startup=True)
                else:
                    manager = Authority(j)
                    manager.tick()
                print(f"READY coordinator rev={program['revision']} site={site} tasks={len(j.config['tasks'])}", flush=True)
            from decisions import ScientificReader
            science_reader = ScientificReader()
            monitor = storage = None
            if hints and program["batch"].startswith("tide-r5-"):
                from r5_telemetry import Monitor
                from r5_storage import Storage
                from runqlib.work_history import HistoryCollector
                monitor = Monitor(j)
                storage = Storage(root, j, collector=HistoryCollector(j))
            last_error = None
            def maintenance():
                nonlocal last_error
                if monitor:
                    try:
                        storage.sample(hints)
                    except (KeyError, OSError, TypeError, IndexError, ValueError) as error:
                        print(f"SITE coordinator 容量采样缺失 {error}", file=sys.stderr, flush=True)
                    try:
                        manager.resize_enabled = not (state / "authority/pause-resize").exists()
                        manager.advanced = not (state / "authority/baseline-resize").exists()
                        manager.prepare_enabled = not (state / "authority/pause-prepare").exists()
                        monitor.sample(manager)
                    except (KeyError, OSError, TypeError, IndexError, ValueError) as error:
                        print(f"SITE coordinator 调度采样缺失 {error}", file=sys.stderr, flush=True)
                try:
                    collect_events(state)
                    collect_failures(state)
                    if j.control.rolling:
                        changed = maintain(root, state, j, diagnostic_queue, science_reader=science_reader)
                    else:
                        changed = diagnostic_queue(j, program["revision"])
                    last_error = None
                    return changed
                except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
                    if last_error != str(error):
                        last_error = str(error)
                        startup_failure(root, dict(revision=program["revision"], session="coordinator",
                                        at=time.time(), reason=f"科研维护 {error}"), state)
                        print(f"SITE coordinator 科研维护 {error}", file=sys.stderr, flush=True)
                    return True  # Reconcile a helper interrupted after a durable write.
            checks = {}
            try:
                manager.serve(maintenance, lambda: service(state, checks))
            finally:
                science_reader.close()
                if storage:
                    storage.close()
                if hints:
                    hints.close()
        return
    if a.by_reason or (a.action == "retry" and not a.args):
        from retry_reasons import run as retry_by_reason
        if a.args or a.generation is not None or a.page:
            p.error("按原因操作读取整批当前阻塞代次，无需任务名、代次或页码")
        state, _, attempts = paths(a, root)
        # Snapshot and human input happen before taking individual writer turns.
        sys.exit(retry_by_reason(state, attempts, program, list_only=a.by_reason, reason=a.reason,
                                 yes=a.yes, as_json=a.json))
    if program.get("coordination") == "mount" and a.action in {"apply", "retry", "rebuild", "seal"}:
        from runqlib.work_authority import operator_turn
        state, _, _ = paths(a, root)
        with operator_turn(state):
            return action(a, p, root, program)
    return action(a, p, root, program)


def action(a, p, root, program):
    if a.action == "import":
        from snapshots import ingest
        if not a.args:
            p.error("import 需要一个或多个回传文件")
        return printed(a, ingest(root, program, a.args, a.output))
    if a.action == "apply":
        import zipfile
        from install import install
        from policy import apply

        if len(a.args) != 1:
            p.error("apply 需要累计策略 JSON 或累计程序 pyz")
        source = Path(a.args[0])
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as package:
                if json.loads(package.read("site-release.json")).get("kind") != "program":
                    raise ValueError("apply 需要累计程序包")
            return printed(a, install(source, root))
        state, site, _ = paths(a, root, initialize=True)
        register(root, state, site, program)
        return printed(a, apply(root, state, source, program))
    if a.action == "verify":
        from verify_release import verify_tree

        base = verify_tree(root / "base", program["base"])
        runtime = verify_tree(HERE, HERE.name)
        return printed(a, dict(status="PASS", base_files=base, program_files=runtime))
    if a.action == "version":
        from site_versions import versions, summary
        state, _, _ = paths(a, root)
        result = versions(program, state)
        return printed(a, result) if a.json else summary(result)
    if a.action == "check-share":
        from types import SimpleNamespace
        from runqlib.work_cli import fs_check

        maximum = 86400 if program.get("coordination") == "mount" else 600
        if not a.round or not 1 <= a.wait <= maximum:
            p.error(f"check-share 需要 --round 测试名，可选 --wait 1 至 {maximum} 秒")
        if program.get("coordination") == "mount":
            from mount_check import participate
            state, _, _ = paths(a, root)
            return printed(a, participate(state, a.round, a.wait))
        state, _, _ = paths(a, root, initialize=True)
        args = SimpleNamespace(
            directory=state,
            round=a.round,
            wait=a.wait,
            peers=2,
            participant=uuid.uuid4().hex,
        )
        try:
            record = fs_check(args)
        except ValueError as error:
            if "timed out waiting" in str(error):
                raise ValueError(
                    "WAIT 另一参与者未在时限内就绪，请用新的 round 重试"
                ) from error
            raise
        return printed(
            a, dict(status="PASS" if record["cross_host"] else "SAME_HOST", **record)
        )
    if a.action == "merge":
        from results import merge

        spec = read(root / "base/workload.json")
        expected = dict(batch=read(root / "base/identity.json")["batch"],
                        baseline=program["base"], owners=read(root / "base/owners.json"))
        contracts = {t["id"]: t.get("metadata", {}) for t in spec["tasks"]}
        return printed(a, merge(a.args, a.output, expected=expected, contracts=contracts))
    if a.action in ("run", "check"):
        result = run(a, root)
        printed(a, result)
        if a.fail_on_blocked and result.get("outcome") == "blocked":
            raise SystemExit(3)
        return
    if a.action == "startup":
        errors = [read(root / "startup-error.json", {})]
        try:
            state, _, _ = paths(a, root)
            errors.append(read(state / "startup/latest-error.json", {}))
        except (ValueError, OSError):
            if not any(errors):
                raise
        failure = max(errors, key=lambda e: e.get("at", 0))
        if len(errors) == 2 and failure:
            failure = join_diagnosis(state, failure)
        return printed(a, failure)
    state, _, attempts = paths(a, root)
    from runqlib import work_view

    if a.action in ("task", "retry") and len(a.args) == 1:
        name = a.args[0]
        if (
            len(name) == 14
            and name.startswith("t-")
            and all(c in "0123456789abcdef" for c in name[2:])
        ):
            alias = read(root / "base/aliases" / (name + ".json"))
            if alias is None:
                from runqlib.work_ledger import Journal
                matches = [k for k in Journal(state).config["tasks"] if short_code(k) == name]
                if len(matches) > 1:
                    raise ValueError("短码对应多项，请给完整任务名")
                alias = next(iter(matches), name)
            a.args[0] = alias
    if a.action in ("status", "brief"):
        from field_status import brief

        if program.get("coordination") == "mount" and not (state / "view/batch.json").exists():
            raise ValueError("COORDINATOR 请在自管挂载机启动 job.py coordinator，待出现 READY 后查看进度")
        cached = read(state / "coordinator-brief.json") if a.brief or a.action == "brief" else None
        value = cached or work_view.overview(state)
        value["field"] = brief(state, value)
        value["outcome"] = outcome(value["counts"], value["total"], "unfinished")
        if value["outcome"] == "complete" and value["field"].get("sealed") is False:
            value["outcome"] = "open_idle"
    elif a.action in ("running", "errors"):
        rows = work_view.filtered(
            state, "active" if a.action == "running" else "blocked", a.page
        )
        nodes = {}
        value = [describe(state, attempts, r, nodes) for r in rows]
    elif a.action == "retry":
        from runqlib.work_ledger import Journal
        from retry_reasons import retry_one, repair_reception

        if len(a.args) != 1 or (a.generation is None and not a.repair):
            p.error("retry TASK --generation N 或 retry TASK --repair")
        operation = repair_reception if a.repair else retry_one
        row = operation(Journal(state), a.args[0], a.generation, program)
        value = dict(
            task=row["task"],
            generation=row["generation"],
            state=row["state"],
            required_labels=row["required_labels"],
        )
        if a.repair:
            value.update(capacity_floor=row["capacity_floor"], history=len(row["capacity_failures"]),
                         resume_step=(row.get("checkpoint") or {}).get("step"))
            if not a.json:
                print(f"{short_code(row['task'])} g{row['generation']} 已重派，等待 r{row['required_labels']['program']['min']} "
                      f"及以上实例，最低 t{row['capacity_floor']}，保留 {value['history']} 次显存失败记录，"
                      f"恢复步 {value['resume_step'] if value['resume_step'] is not None else '暂无'}")
                return
    elif a.action == "task":
        if len(a.args) != 1:
            p.error("task 需要一个任务名")
        row = work_view.task(state, a.args[0])
        revision = row.get("revision")
        if a.generation is not None and a.generation != row["generation"]:
            if not 1 <= a.generation <= row["generation"]:
                p.error("此任务没有这个代次")
            row = dict(
                task=row["task"],
                generation=a.generation,
                state="historical",
            )
        value = describe(state, attempts, row, {}, detail=True)
        if a.detail and revision:
            from r5_telemetry import attempt_history
            if program["batch"].startswith("tide-r5-"):
                ledger = read(state/"authority/resizes.json", {})
                value["trials"] = sorted((t for t in ledger.get("trials", {}).values()
                                        if t["task"] == row["task"] and
                                        (a.generation is None or t["generation"]==a.generation)),
                                        key=lambda t:t["at"])[-8:]
                sample = read(state/"authority/research-progress.json", {})
                current = sample.get("long", {}).get(row["task"], {})
                if current and current.get("generation") == row.get("generation"):
                    value["evaluation"] = current.get("widths", [])
                    value["evaluation_at"] = current.get("reviewed_at")
                recent = ledger.get("outcomes",{}).get(row["task"])
                if recent and (a.generation is None or recent["generation"]==a.generation):
                    value["last_resize"] = recent
            try:
                value["history"] = attempt_history(state, attempts, row["task"], revision, a.generation)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as err:
                value["history_error"] = str(err)
    elif a.action == "results":
        from results import export

        value = export(state, a.output, attempts=attempts)
    elif a.action in ("snapshot", "seal"):
        from snapshots import export

        value = export(root, state, attempts, a.output, stage=a.stage, final=a.action == "seal")
        if a.action == "seal" and program.get("coordination") == "mount":
            from snapshots import checked, load_return, SCHEMA
            from runqlib.shared_io import atomic_json
            result = checked(load_return(a.output), SCHEMA)
            if not result["final"] or result["sha256"] != value["sha256"]:
                raise ValueError("final snapshot readback differs")
            # A quiescent final frontier can be sealed between two maintenance passes.
            # Publish the terminal view while the command still owns the writer.
            from runqlib.work_ledger import Journal
            from field_status import publish
            journal = Journal(state)
            publish(state,journal,journal.plan(),root)
            write(state / "coordinator-brief.json", work_view.overview(state))
            batch_id = result["plan"]["batch_id"]
            atomic_json(state / "authority/closing.json", dict(batch_id=batch_id, token=batch_id,
                        snapshot=result["sha256"], accepted=value["tasks"]))
    else:
        from runqlib.work_ledger import Journal

        value = work_view.rebuild(Journal(state))
    return printed(a, value)


def printed(a, value):
    states = {"complete": "本站全部完成", "blocked": "本站余项均已阻塞", "instance_idle": "本实例空退，本站仍有工作",
              "open_idle": "当前清单已收齐，仍可增补", "unfinished": "本站未完"}
    if a.json:
        print(json.dumps(value, ensure_ascii=False))
    elif a.action == "run":
        print(states[value["outcome"]] + "  " + json.dumps(value["counts"], ensure_ascii=False))
    elif a.action in ("status", "brief"):
        if a.brief or a.action == "brief":
            from field_status import brief_line

            print(brief_line(value))
            return
        names = {
            "pending": "待领",
            "opening": "等卡组",
            "claimed": "已领",
            "running": "已开工",
            "handover": "转交中",
            "blocked": "阻塞",
            "accepted": "已完成",
            "deferred": "已暂缓",
            "withdrawn": "已撤项",
        }
        print(
            f"{value['id']}  {states[value['outcome']]}  共 {value['total']} 项  "
            + "  ".join(f"{names.get(k, k)} {v}" for k, v in value["counts"].items())
        )
        field = value["field"]
        if field.get("at") or a.brief or a.action == "brief":
            print(f"清单修订 {field.get('revision', '?')}  采样 "
                  + (time.strftime("%F %T", time.localtime(field["at"])) if field.get("at") else "待首条现场回执"))
            print("待领 NPU 卡组(节点×卡数) " + json.dumps(field.get("ready_npu_shapes", {}), ensure_ascii=False)
                  + "  待恢复 " + ", ".join(r["task"] for r in field.get("recover", [])))
            print(f"等待交还确认 {field.get('awaiting_release', 0)}  全组已确认交还 {field.get('confirmed_release', 0)}")
            for e in field.get("events", [])[:3]:
                print(f"{time.strftime('%m-%d %H:%M', time.localtime(e['at']))} {e['action']} "
                      f"{e.get('job') or e['session'][:12]}  {e.get('chips', '?')}卡 {e.get('outcome', '')}")
        print(
            f"近期实例 {value['recent_nodes']}  可见卡 {value['visible_chips']}  观察为空闲 {value['idle_chips']}  过期实例样本 {value['stale_nodes']}  任务更新 {time.strftime('%F %T', time.localtime(value['updated']))}"
        )
    elif a.action == "startup":
        if not value:
            print("无启动失败回执")
            return
        stamp = time.strftime("%F %T", time.localtime(value["at"])) if value.get("at") else "时间未知"
        print(f"最近失败 {stamp} rev={value['revision']} session={value['session'][:12]} {value['reason']}")
        if value.get("join_failure") == "auxiliary_task_mismatch":
            print("扩卡试跑派单与实例不兼容。核对故障时间和 service，使用 031 或更新协调器。无需重派辅助编号。")
    elif a.action in ("task", "running", "errors"):
        for r in value if isinstance(value, list) else [value]:
            print(task_line(r))
            if r.get("history"):
                from r5_telemetry import display_history
                display_history(r["history"])
            if r.get("trials") or r.get("last_resize") or r.get("evaluation"):
                from r5_telemetry import display_trials
                display_trials(r)
            if "history_error" in r:
                print("历代明细未能核对", r["history_error"])
        if value == []:
            print("本页 0 项")
    else:
        print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as e:
        program = read(HERE / "identity.json", {})
        category, phase, fact = classify(str(e))
        print(
            f"SITE rev={program.get('revision', '?')} uid={os.getuid()} {category} {e}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
