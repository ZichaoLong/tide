"""Project-owned site controller, including mount-only queries."""

import argparse
import json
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
from site_metrics import write
from task_codes import short_code


def paths(a, root, *, initialize=False):
    from runqlib.container import locked

    existing = read(root / "locations.json", {})
    state = (a.state_dir or Path(existing.get("state", root / "state"))).resolve()
    checkpoints = (
        a.checkpoint_dir or Path(existing.get("attempts", state / "attempts"))
    ).resolve()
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
    locations = dict(state=str(state), attempts=str(checkpoints), site=site)
    if existing and existing != locations:
        raise ValueError("当前批次已有不同的状态、检查点目录或站点归属")
    if initialize:
        with locked(root / ".site-run.lock"):
            active = read(root / "locations.json")
            if active and active != locations:
                raise ValueError("另一个实例选用了不同目录")
            state.mkdir(parents=True, exist_ok=True)
            checkpoints.mkdir(parents=True, exist_ok=True)
            link = state / "attempts"
            if link.resolve() != checkpoints:
                if link.exists() or link.is_symlink():
                    raise ValueError("attempts belongs to another location")
                link.symlink_to(checkpoints)
            if not active:
                write(root / "locations.json", locations)
    return state, site


def register(root, state, site, program):
    from runqlib.work_ledger import Journal, bind

    base = root / "base"
    raw = read(base / "workload.json")
    owners = read(base / "owners.json")
    if site not in owners.values():
        raise ValueError("该基线无本站任务 " + site)
    raw["tasks"] = [t for t in raw["tasks"] if owners[t["id"]] == site]
    for task in raw["tasks"]:
        task.setdefault("metadata", {})
        task.setdefault("checkpoint_keep", 2)
        if task.get("items"):
            raise ValueError("站点训练入口支持普通命令，JSONL 工作集可直接使用 runq")
        task.setdefault("scope", {}).update(implementation=program["implementation"])
        for v in task["variants"]:
            v["argv"] = ["python3", "rank.py", *v["argv"]]
    bind(
        state / "site.json",
        dict(
            root=str(root),
            site=site,
            batch=raw["id"],
            base=program["base"],
            implementation=program["implementation"],
            owners=owners,
        ),
    )
    return Journal(state, raw)


def boot(root, state, site, program, session, npu, probe):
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
    if npu:
        record["device_nodes"] = sorted(
            p.name for p in Path("/dev").glob("davinci[0-9]*")
        )
        from runqlib.cloud_devices import mapping

        try:
            proc = subprocess.run(
                ["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=10
            )
            record.update(
                device_table=(proc.stdout + proc.stderr)[:24000],
                device_rc=proc.returncode,
            )
            save()
            if proc.returncode:
                raise ValueError("npu-smi info -m rc=" + str(proc.returncode))
            rows = mapping(proc.stdout)
            record["devices"] = rows
            if not rows:
                raise ValueError("no granted accelerator chips")
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            record["error"] = "DEVICE " + str(exc)
            save()
            raise ValueError(record["error"]) from exc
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
        flush=True,
    )
    return record


def diagnostic_queue(j):
    from runqlib.container import atomic_json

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
        cfg = j.config["tasks"][task]["metadata"]["diagnostic"]
        seconds = int(cfg.get("seconds", 120))
        steps = int(cfg.get("steps", 2))
        if not 1 <= seconds <= 3600 or not 1 <= steps <= 10000:
            raise ValueError("invalid diagnostic budget")
        owner = j.path / "debug/signatures" / (candidate["signature"] + ".json")
        atomic_json(owner, candidate, replace=False)
        if read(owner) == candidate:
            spec = dict(seconds=seconds, steps=steps, argv=cfg.get("argv"))
            atomic_json(
                j.path
                / "debug/generations"
                / key(task)
                / f"{state['generation'] + 1}.json",
                spec,
                replace=False,
            )
            changed = (
                bool(
                    j.transition(
                        state, "pending", reason="bounded_diagnostic", inspection=True
                    )
                )
                or changed
            )
        p.unlink(missing_ok=True)
    return changed


def run(a, root):
    state, site = paths(a, root, initialize=True)
    program = read(HERE / "identity.json")
    j = register(root, state, site, program)
    npu = any(
        v["backend"] == "npu" for t in j.config["tasks"].values() for v in t["variants"]
    )
    session = uuid.uuid4().hex

    def fault(error):
        summary = dict(
            revision=program["revision"],
            session=session,
            site=site,
            at=time.time(),
            reason=str(error)[:350],
        )
        write(state / "startup" / "latest-error.json", summary)

    try:
        start = boot(root, state, site, program, session, npu, a.probe)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        fault(error)
        raise
    if a.action == "check":
        return dict(status="ready", session=session, devices=start.get("devices", []))
    from runqlib import container

    env = dict(os.environ, RUNQ_EXECUTOR="container")
    if not npu:
        env.update(ASCEND_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="-1")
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
                    p = subprocess.Popen(
                        args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                    try:
                        while p.poll() is None:
                            added = diagnostic_queue(j) or added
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
                added = diagnostic_queue(j) or added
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
    return dict(
        session=session,
        counts=counts,
        finished=counts == {"accepted": len(j.config["tasks"])},
    )


def describe(state, row):
    if not row.get("owner") or row["state"] not in (
        "running",
        "claimed",
        "handover",
        "blocked",
        "opening",
        "historical",
    ):
        return row
    area = state / "attempts" / key(row["task"]) / str(row["generation"])
    heartbeat = read(state / "nodes" / (row["owner"] + ".json"), {})
    receipt = read(area / "node-0.json") or {}
    rank = read(area / "application-r0.json") or {}
    failed = read(state / "errors" / key(row["task"]) / f"{row['generation']}.json")
    sampled = heartbeat.get("at")
    age = round(time.time() - sampled) if sampled else None
    status = receipt.get("state")
    reason = receipt.get("reason") or row.get("reason")
    if row["state"] == "blocked":
        label = "阻塞"
    elif row["state"] == "historical":
        label = "历史尝试"
    elif heartbeat.get("stopped"):
        label = "原实例已退出"
    elif age is None:
        label = "缺实例心跳"
    elif age < 0 or age >= heartbeat.get("lease_seconds", 90):
        label = "心跳待核对"
    elif status == "queued" or row["state"] == "opening":
        label = "等整组资源"
    elif rank.get("phase") == "started":
        label = "业务已开工"
    elif row["state"] == "claimed":
        label = "已认领，等待开工回执"
    else:
        label = row["state"]
    return dict(
        row,
        heartbeat_seq=heartbeat.get("seq"),
        heartbeat_at=sampled,
        heartbeat_age=age,
        label=label,
        session_ended=heartbeat.get("stopped", False),
        queue_state=status,
        wait=reason,
        phase=rank.get("phase"),
        revision=rank.get("revision"),
        progress=read(area / "progress-r0.json"),
        short=failed["short"] if failed else None,
    )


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
    if a.idle_seconds < 0:
        p.error("--idle-seconds 必须大于等于零")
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
        state, _ = paths(a, root, initialize=True)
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

        return printed(a, merge(a.args, a.output))
    if a.action in ("run", "check"):
        return printed(a, run(a, root))
    state, _ = paths(a, root)
    from runqlib import work_view

    if a.action in ("task", "retry") and len(a.args) == 1:
        name = a.args[0]
        if (
            len(name) == 14
            and name.startswith("t-")
            and all(c in "0123456789abcdef" for c in name[2:])
        ):
            a.args[0] = read(root / "base/aliases" / (name + ".json"), name)
    if a.action == "startup":
        value = read(state / "startup/latest-error.json", {})
    elif a.action == "status":
        value = work_view.overview(state)
    elif a.action in ("running", "errors"):
        rows = work_view.filtered(
            state, "active" if a.action == "running" else "blocked", a.page
        )
        value = [describe(state, r) for r in rows]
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
            area = state / "attempts" / key(row["task"]) / str(a.generation)
            rank = read(area / "application-r0.json", {})
            row = dict(
                task=row["task"],
                generation=a.generation,
                state="historical",
                owner="historical",
                revision=rank.get("revision"),
            )
        value = describe(state, row)
    elif a.action == "results":
        from results import export

        value = export(state, a.output)
    else:
        from runqlib.work_ledger import Journal

        value = work_view.rebuild(Journal(state))
    return printed(a, value)


def printed(a, value):
    if a.json:
        print(json.dumps(value, ensure_ascii=False))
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
            f"{value['id']}  共 {value['total']} 项  "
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
            print(
                r.get("short")
                or f"{short_code(r['task'])}  g{r['generation']}  {r['state']}  {r.get('label', '')}  {r.get('wait') or r.get('reason') or ''}  心跳序号={r.get('heartbeat_seq')} 距采样秒={r.get('heartbeat_age')} 进展={r.get('progress')}"
            )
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
