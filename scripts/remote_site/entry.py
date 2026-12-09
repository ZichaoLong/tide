"""Project-owned site controller, including mount-only queries."""

import argparse
import json
import math
import os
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
        owners = set(read(root / "base/owners.json").values())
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
                labels = dict(program={"min": revision})
                atomic_json(owner, dict(candidate, revision=state["revision"], spec=spec, labels=labels))
                changed = bool(j.inspect(state, spec, labels=labels)) or changed
        p.unlink(missing_ok=True)
    return changed


def run(a, root):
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
        state, site, _ = paths(a, root, initialize=True)
        j = register(root, state, site, program)
        backends = {v["backend"] for t in j.config["tasks"].values() for v in t["variants"]}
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
    if not start.get("devices"):
        env.update(ASCEND_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="-1", RUNQ_DISABLE_NPU="1")
    labels = dict(
        program=str(program["revision"]), implementation=program["implementation"]
    )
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
        if a.idle_seconds is not None:
            args += ["--idle-seconds", str(a.idle_seconds)]
        if a.domain:
            args += ["--domain", a.domain]
        try:
            while True:
                added = False
                with (state / "startup" / (session + ".join.log")).open("ab") as log:
                    set_file_mode(log.fileno(), state / "startup")
                    p = subprocess.Popen(
                        args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                    try:
                        while p.poll() is None:
                            added = diagnostic_queue(j, program["revision"]) or added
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
                # A final diagnostic may have become eligible after join's last tick.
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
    return dict(
        session=session,
        counts=counts,
        finished=counts.get("accepted", 0) == total,
        outcome=outcome(counts, total, "instance_idle"),
    )


def outcome(counts, total, unfinished):
    if counts.get("accepted", 0) == total:
        return "complete"
    if counts.get("accepted", 0) + counts.get("blocked", 0) == total:
        return "blocked"
    return unfinished


def describe(state, attempts, row, nodes, *, detail=False):
    from runqlib.work_members import node_report

    row = dict(row)
    owner = row.get("owner")
    mode = row["state"]
    if mode == "pending" or mode == "accepted":
        return row
    if mode == "opening" and not owner:
        return row
    area = attempts / key(row["task"]) / str(row["generation"])
    if mode in ("blocked", "historical"):
        failed = read(state / "errors" / key(row["task"]) / f"{row['generation']}.json", {})
        row.update(label="阻塞" if mode == "blocked" else "历史尝试", short=failed.get("short"))
        if not detail:
            return row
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
    return dict(
        row, heartbeat_seq=heartbeat.get("seq"), heartbeat_at=sampled,
        heartbeat_age=age, label=label, session_ended=heartbeat.get("stopped", False),
        queue_state=status, wait=reason, phase=rank.get("phase"),
        program_revision=rank.get("revision") or heartbeat.get("labels", {}).get("program"),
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
    for source, label in (("program_revision", "实例程序版"), ("heartbeat_seq", "心跳序号"),
                          ("heartbeat_age", "距采样秒")):
        if row.get(source) is not None:
            fields.append(f"{label}={row[source]}")
    if row.get("decision_at") is not None:
        fields.append("调度采样=" + time.strftime("%F %T", time.localtime(row["decision_at"])))
    if row.get("progress"):
        progress = row["progress"]
        fields += [f"{k}={progress[k]}" for k in ("step", "tokens") if k in progress]
    return "  ".join(fields)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=(
            "run",
            "check",
            "check-share",
            "status",
            "running",
            "errors",
            "startup",
            "task",
            "retry",
            "rebuild",
            "results",
            "merge",
            "version",
            "verify",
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
    p.add_argument("--round", help="两个实例共用的一次卷测试名")
    p.add_argument("--wait", type=int, default=60)
    p.add_argument("--probe", nargs=argparse.REMAINDER)
    p.add_argument("--generation", type=int, help="读取指定任务的历史尝试")
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("result.json"))
    p.add_argument("--json", action="store_true")
    for flag in ("--data_url", "--train_url", "--ckpt_url"):
        p.add_argument(flag, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not math.isfinite(a.idle_seconds) or a.idle_seconds <= 0:
        p.error("--idle-seconds 必须是有限正数")
    root = a.root.resolve()
    program = read(HERE / "identity.json")
    if a.action == "verify":
        from verify_release import verify_tree

        base = verify_tree(root / "base", program["base"])
        runtime = verify_tree(HERE, HERE.name)
        return printed(a, dict(status="PASS", base_files=base, program_files=runtime))
    if a.action == "version":
        return printed(
            a,
            {
                k: program[k]
                for k in ("kind", "revision", "base", "runq", "implementation")
            },
        )
    if a.action == "check-share":
        from types import SimpleNamespace
        from runqlib.work_cli import fs_check

        if not a.round or not 1 <= a.wait <= 600:
            p.error("check-share 需要 --round 测试名，可选 --wait 1 至 600 秒")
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
        return printed(a, max(errors, key=lambda e: e.get("at", 0)))
    state, _, attempts = paths(a, root)
    from runqlib import work_view

    if a.action in ("task", "retry") and len(a.args) == 1:
        name = a.args[0]
        if (
            len(name) == 14
            and name.startswith("t-")
            and all(c in "0123456789abcdef" for c in name[2:])
        ):
            a.args[0] = read(root / "base/aliases" / (name + ".json"), name)
    if a.action == "status":
        value = work_view.overview(state)
        value["outcome"] = outcome(value["counts"], value["total"], "unfinished")
    elif a.action in ("running", "errors"):
        rows = work_view.filtered(
            state, "active" if a.action == "running" else "blocked", a.page
        )
        nodes = {}
        value = [describe(state, attempts, r, nodes) for r in rows]
    elif a.action == "retry":
        from runqlib.work_ledger import Journal

        if len(a.args) != 1 or a.generation is None:
            p.error("retry TASK --generation N")
        row = Journal(state).retry(
            a.args[0], a.generation, dict(program={"min": program["revision"]})
        )
        value = dict(
            task=row["task"],
            generation=row["generation"],
            state=row["state"],
            required_labels=row["required_labels"],
        )
    elif a.action == "task":
        if len(a.args) != 1:
            p.error("task 需要一个任务名")
        row = work_view.task(state, a.args[0])
        if a.generation is not None and a.generation != row["generation"]:
            if not 1 <= a.generation <= row["generation"]:
                p.error("此任务没有这个代次")
            row = dict(
                task=row["task"],
                generation=a.generation,
                state="historical",
            )
        value = describe(state, attempts, row, {}, detail=True)
    elif a.action == "results":
        from results import export

        value = export(state, a.output, attempts=attempts)
    else:
        from runqlib.work_ledger import Journal

        value = work_view.rebuild(Journal(state))
    return printed(a, value)


def printed(a, value):
    states = {"complete": "本站全部完成", "blocked": "本站余项均已阻塞", "instance_idle": "本实例空退，本站仍有工作", "unfinished": "本站未完"}
    if a.json:
        print(json.dumps(value, ensure_ascii=False))
    elif a.action == "run":
        print(states[value["outcome"]] + "  " + json.dumps(value["counts"], ensure_ascii=False))
    elif a.action == "status":
        names = {
            "pending": "待领",
            "opening": "等卡组",
            "claimed": "已领",
            "running": "已开工",
            "handover": "转交中",
            "blocked": "阻塞",
            "accepted": "已完成",
        }
        print(
            f"{value['id']}  {states[value['outcome']]}  共 {value['total']} 项  "
            + "  ".join(f"{names.get(k, k)} {v}" for k, v in value["counts"].items())
        )
        print(
            f"近期实例 {value['recent_nodes']}  可见卡 {value['visible_chips']}  观察为空闲 {value['idle_chips']}  过期实例样本 {value['stale_nodes']}  任务更新 {time.strftime('%F %T', time.localtime(value['updated']))}"
        )
    elif a.action == "startup":
        print(
            f"rev={value['revision']} session={value['session'][:12]} {value['reason']}"
            if value
            else "无启动失败回执"
        )
    elif a.action in ("task", "running", "errors"):
        for r in value if isinstance(value, list) else [value]:
            print(task_line(r))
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
