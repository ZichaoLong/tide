"""Read the current experimental launch, its scheduler and its host observations."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import time

from pilotlab.audit3 import cgroup_observation, json_observation, systemd_observation
from pilotlab.report3 import build_report

REPOSITORY = "tide-learning-lab"
LAUNCH = Path(".local/pilot-r3/launch.json")
CLOUD = Path(".local/modelarts-r3/control")


def observe_cloud(root):
    directory = root / CLOUD
    marker = directory / "payload/production.json"
    if not marker.is_file():
        return None
    spec, pointer = json_observation(marker)
    snapshot, sample = json_observation(directory / "status.json")
    unit = "tide-r3-guiyang-controller-20261128.service"
    controller = systemd_observation(unit)
    result = {"kind":"modelarts_snapshot", "sources":[str(marker), str(directory / "status.json")],
              "next_check":"modelartsctl --region cn-southwest-2 --json job list", "controller":controller,
              "pointer":pointer, "observation":sample, "records":[],
              "summary":"贵阳作业已登记，等待控制器状态快照"}
    if not spec:
        result["summary"] = "贵阳冻结清单无法校验"
        return result
    for name in dict.fromkeys([*spec["jobs"], *(snapshot or {}).get("nodes", {})]):
        admission, _ = json_observation(directory / "allocations" / name / "submitted.json")
        n = (snapshot or {}).get("nodes", {}).get(name, {})
        platform, q = n.get("platform", {}), n.get("queue") or {}
        active = Counter(t.get("backend") for t in q.get("tasks", []) if t.get("state") == "running")
        workers = [w for w in q.get("workers", []) if w.get("state") == "serving"]
        cards = [card for w in workers for card in w.get("cards", {}).values()]
        result["records"].append({"job":name, "id":(admission or {}).get("id"), "phase":platform.get("phase"),
                                  "secondary_phase":platform.get("secondary_phase"), "runq_counts":q.get("counts", {}),
                                  "running_by_backend":dict(active), "queue_observed_unix":q.get("at"),
                                  "observed_boards":len(cards) if cards else None,
                                  "observed_chips":sum(len(c.get("chips",{})) for c in cards) if cards else None,
                                  "observed_threads":sum(w["capacity"]["threads"] for w in workers) if workers else None,
                                  "queue_source":n.get("queue_source"), "platform_observed_unix":n.get("platform_observed_unix"),
                                  "observation_error":n.get("observation_error")})
    if snapshot:
        ts = snapshot["observed_unix"]
        result.update(snapshot_observed_at=datetime.fromtimestamp(ts, timezone.utc).isoformat(),
                      snapshot_age_seconds=round(time.time()-ts), selected_subjects=snapshot.get("selected_subjects"),
                      phase=snapshot["phase"], counts=snapshot["counts"], canaries=snapshot["canaries"],
                      physical_budget=snapshot["physical_budget"], gate_blockers=snapshot["gate_blockers"],
                      budget_blockers=snapshot["budget_blockers"], errors=snapshot["errors"])
        for field in ("selected_controls", "initial_known_tasks", "original_signals", "native_ready_tasks", "pending_candidates",
                      "preparation_budget", "allocation_handoffs", "allocation_retention", "drained", "finished", "local_cpu", "local_first_updates",
                      "b_formal", "evaluation_budget", "local_dependency_pins", "cpu_performance_handoffs", "local_stage_a_npu",
                      "cloud_cpu_thread_policy", "cloud_cpu_thread_restarts", "local_npu", "execution_site",
                      "execution_scope", "stage_a_accepted", "held_candidates"):
            if field in snapshot:
                result[field] = snapshot[field]
        phases = "、".join(n["secondary_phase"] or n["phase"] or "未知" for n in result["records"])
        controls = f' · 已选对照 {snapshot["selected_controls"]}' if snapshot.get("selected_controls") is not None else ""
        local_execution = snapshot.get("execution_site") == "local"
        site = "本机" if local_execution else "贵阳"
        if local_execution:
            result["next_check"] = "runq --json status"
            result["platform_observed_unix"] = snapshot.get("platform_observed_unix")
        result["summary"] = (f'{site} {snapshot["phase"]} · 已选主体 {snapshot.get("selected_subjects")}/344{controls}'
                             f' · 作业 {phases} · 首步恢复 {len(snapshot["canaries"])}/2'
                             f' · {"本机队列" if local_execution else "平台"}采样于 {result["snapshot_observed_at"]}')
        if snapshot.get("execution_scope") == "stage-a-only":
            result["summary"] += " · 仅派发 Stage A，校准和 B 暂停"
        if snapshot.get("allocation_retention"):
            retention = snapshot["allocation_retention"]
            if not retention["verified"]:
                result["summary"] += " · 保留配置待核实，暂缓主动释放"
            elif retention["held"]:
                result["summary"] += f' · 按用户指定保留 {len(retention["held"])} 份作业'
        if snapshot.get("local_cpu"):
            local = snapshot["local_cpu"]
            result["summary"] += f' · 本机 CPU {local["counts"]} · 本机首步 {snapshot.get("local_first_updates",0)}'
        if local_execution and snapshot.get("local_npu"):
            npu = snapshot["local_npu"]
            result["summary"] += f' · 本机原生 NPU {npu["counts"].get("running", 0)} 个在跑'
            if "calibration_running" in npu:
                result["summary"] += f'，分段 NPU {npu["calibration_running"]} 个在跑'
        elif "local_stage_a_npu" in snapshot:
            result["summary"] += f' · 本机 Stage A NPU {snapshot["local_stage_a_npu"].get("counts", {})}'
        if snapshot.get("b_formal"):
            b = snapshot["b_formal"]
            title="旧 B 基线" if (root/".local/r3-calibration-20261130/status.json").is_file() else "B-formal"
            result["summary"] += (f' · {title} 已准入 {b["granted"]}，已完成 {b["completed"]}，'
                                  f'待测显存 {len(b.get("waiting_hbm", []))}，待对齐 {len(b["review"])}')
            if b.get("queues"):
                q = b["queues"]
                result["summary"] += f'，运行中 CPU {q["cpu"].get("running", 0)} / NPU {q["npu"].get("running", 0)}'
    trial_path = root / ".local/r3-fragment-20261129/status.json"
    if trial_path.is_file():
        trials, _ = json_observation(trial_path)
        if trials and trials.get("study") and trials.get("sampled"):
            result["sources"].append(str(trial_path))
            result["batch_trials"] = trials
            phases = Counter(n["phase"] for k,n in trials["nodes"].items()
                             if not trials.get('jobs',{}).get(k,{}).get('project'))
            result["summary"] += f' · 大 batch 实验 {dict(phases)}，已测单芯片形状 {len(trials["native_screens"])}'
    timing = root/".local/r3-72h-20261129"
    if (timing/"quality-v1/plan.json").is_file():
        from tide_72h_pilots import observe as local_pilots
        result["sources"].append(str(timing))
        try:
            result["time_to_completion_trials"] = local_pilots(timing)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            result["time_to_completion_trials"] = {"error":str(exc)}
    schedule=directory/"completion-plan.json"
    thread_trial=directory/"cpu-thread-quality-result.json"
    if thread_trial.is_file():
        trial,_=json_observation(thread_trial)
        if trial:
            result["cloud_cpu_thread_trial"]={"path":str(thread_trial),"at":trial["at"],
                                            "comparison":trial["comparison"],"probe_sha256":trial["probe_sha256"]}
    if schedule.is_file():
        report,_=json_observation(schedule)
        if report and report.get("schema")=="tide-r3-completion-plan/v1":
            result["completion_plan"]={"path":str(schedule),"at":report["at"],"observed_unix":report["queue_observed"],
                "summary":report["summary"],"sample_errors":report["site_sample_errors"],
                "local_next_uncommitted_slot_hours":report.get("local_next_uncommitted_slot_hours"),
                "cpu_checkpoint_candidates":len(report.get("cpu_checkpoint_candidates",[])),
                "subject_formal_cpu_move_scenario":{k:v for k,v in report.get("subject_formal_cpu_move_scenario",{}).items()
                    if k!="transfers"}}
            result["sources"].append(str(schedule))
            report_html = directory.parent / "stage-ab.html"
            if report_html.is_file():
                result["completion_plan"]["html"] = str(report_html)
    segment=root/".local/r3-segmented-20261129"
    handoff=root/".local/r3-k8-handoff-20261130/status.json"
    if handoff.is_file():
        fork,_=json_observation(handoff)
        if fork:
            result["stage_a_k8_handoff"]=fork
            result["sources"].append(str(handoff))
            short=sum(p.get("stage")=="short" for p in fork.get("pairs",[]))
            arms=[rows for seed in fork.get("seeds",{}).values() for arm,rows in seed.items() if arm.startswith("npu-")]
            advanced=sum((rows.get("progress") or {}).get("target")==2**21 for rows in arms)
            finished=sum("full" in rows for rows in arms)
            result["summary"]+=(f' · k8 A3 短程配对 {short}/4，独立 2 Mi 分支已推进 {advanced}、'
                                f'已完成评估 {finished}，原生 CPU 端点 {len(fork.get("native_final",{}))}/2')
            match=fork.get("control_projection",{})
            if match.get("state")=="waiting_for_batch4":
                result["summary"]+=f' · k8 暂定匹配等待双种子 2 Mi，已核验 {len(match["verified_seeds"])}/2'
            elif match.get("relationships"):
                result["summary"]+=f' · 暂定匹配 {match["relationships"]} 项，提前准入 {len(match["released_early"])} 个新对照'
                if match["state"]=="reconciled":
                    result["summary"]+=f'，原生复核调整 {match["changed"]} 项关系'
            local_file=handoff.parent/"local-full/status.json"
            if local_file.is_file():
                local,_=json_observation(local_file)
                if local:
                    fork["local_full"]=local
                    result["sources"].append(str(local_file))
                    seeds=local.get("seeds",{}).values()
                    if local.get("site_policy") == "local_cpu_only" and "local_stage_a_npu" in result:
                        result["summary"] += ' · k8 原生双种子继续使用本机 CPU'
                    elif local.get("site_policy") == "local_cpu_only":
                        result["summary"]+=' · 本机计算使用 CPU，NPU 接续在贵阳'
                    else:
                        result["summary"]+=f' · 本机 NPU 双种子已开训 {sum(bool(s.get("tokens")) for s in seeds)}/2，完整验收 {sum(bool(s.get("finished")) for s in seeds)}/2'
    calibration=root/".local/r3-calibration-20261130/status.json"
    if calibration.is_file():
        value,_=json_observation(calibration)
        if value:
            ledger,_=json_observation(calibration.parent/"dispatch.json")
            if ledger:
                ends=ledger["endpoints"]
                models,_=json_observation(calibration.parent/"models.json")
                current={m["binding"] for m in (models or {}).values() if m["formal"]}
                reused=0
                for model in (models or {}).values():
                    if model["formal"] and model["parents"].get("2026112011"):
                        spec,_=json_observation(calibration.parent/"specs"/(model["binding"]+".json"))
                        reused+=bool(spec and spec["parents"]["2026112011"]["tokens"]==1048576)
                attempts=[v for v in ledger["claims"].values() if v["binding"] in current and not v.get("terminal") and v["case"].startswith("s2-")]
                value["new_b_formal"]={
                    "admitted_models":len(current),"reused_prefixes":reused,
                    "trained_prefixes":sum("s2-prefix@1048576" in ends.get(h,{}) for h in current),
                    "active_prefix_attempts":sum(x["case"]=="s2-prefix" for x in attempts),
                    "active_suffix_attempts":sum(x["case"]!="s2-prefix" for x in attempts),
                    "completed":sum(any(name.startswith("s2-g") and name.endswith("@12582912") for name in ends.get(h,{})) for h in current),
                    "confirmed":len(ledger.get("confirmation_results",{}))}
            result["calibration"]=value
            result["sources"].append(str(calibration))
            site="本机" if value.get("execution_site")=="local" else "贵阳"
            result["summary"]+=f' · {site}分段校准 {value["counts"]}，已冻结后段 {value["decisions"]}'
            if "new_b_formal" in value:
                b=value["new_b_formal"]
                result["summary"]+=f' · 新 B 前缀完成 {b["trained_prefixes"]+b["reused_prefixes"]}，12 Mi 完成 {b["completed"]}，留出完成 {b["confirmed"]}'
    if (segment/"status.json").is_file():
        study,_=json_observation(segment/"status.json")
        if study:
            result["sources"].append(str(segment/"status.json"))
            summary=dict(study)
            for field,name in (("recovery_archive","recovery-archive"),("formal_endpoint","formal-comparison"),
                               ("closed","closed")):
                if (segment/(name+".json")).is_file():
                    summary[field],_=json_observation(segment/(name+".json"))
            result["segmented_batch"]=summary
            pairs=sum(len(v["pairs"]) for v in study["comparisons"].values())
            result["summary"]+=f' · 分段 batch 已配对 {pairs} 个端点'
    return result


def observe_queue_additions(launch, result):
    from pilotlab.source_migration3 import read_bound

    manifest = launch.get("deferred_source_review")
    if not manifest:
        return
    try:
        path = Path(launch["runq_root"]) / "queue.sqlite3"
        result["sources"].extend([str(path), manifest["submissions"]["path"]])
        groups = {"signal_resumes": read_bound(launch["last_signal_admission"])["new_jobs"],
                  "deferred_source_reviews": {key: item["job"] for key, item in
                       read_bound(manifest["submissions"])["jobs"].items()}}
        stats = {}
        review_workers = Counter()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            for group, jobs in groups.items():
                counts = Counter()
                for key, ident in jobs.items():
                    row = db.execute("""SELECT state, json_extract(spec,'$.owner'), json_extract(spec,'$.task_id'),
                        json_extract(spec,'$.purpose'), backend FROM jobs WHERE id=?""", (ident,)).fetchone()
                    review = group == "deferred_source_reviews"
                    tid = "early-review-" + key.replace("/", "-") if review else key
                    if (not row or row[1:3] != (launch["output"], tid)
                            or review != (row[3] == "deferred_source_review")):
                        raise ValueError(f"入队凭据与作业 {ident} 不一致")
                    counts[row[0]] += 1
                    if review and row[0] == "running":
                        review_workers[row[4]] += 1
                stats[group] = dict(counts)
        result["queue_additions"] = stats
        result["review_workers_by_backend"] = dict(review_workers)
        result["summary"] += (f" · 暂停接续={stats['signal_resumes']}"
                              f" · 早期主体复核作业={stats['deferred_source_reviews']}"
                              f" (CPU {review_workers['cpu']}, NPU {review_workers['npu']})")
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
        result["summary"] += f" · 接续与复核队列不可核验 ({error})"


def driver_processes():
    """Return driver PIDs keyed by physical device, using the site's read-only parser."""
    from pilotlab.shared_npu3 import load_queue_helper

    helper = load_queue_helper()
    mapping = helper.parse_mapping(helper.run_npu_smi("info", "-m"))
    raw = helper.run_npu_smi("info")
    if "Process id" not in raw:
        raise ValueError("npu-smi process table unavailable")
    return {card: entry.process_ids for card, entry in helper.parse_status(raw, mapping).items()}


def observe_deferred_followup(root, launch, result):
    link = launch.get("deferred_followup")
    if not link:
        return
    from pilotlab.runq_devices import process_unit
    from pilotlab.runq_store import unit
    from pilotlab.scheduler3 import live
    from pilotlab.source_migration3 import read_bound

    try:
        local = (root / ".local").resolve()
        if any(not Path(link[k]["path"]).resolve().is_relative_to(local) for k in ("plan", "review")):
            raise ValueError("补跑指针位于另一工作树")
        plan = read_bound(link["plan"])
        review = read_bound(link["review"])
        directory = Path(link["output"])
        queue = Path(launch["runq_root"])
        if (not directory.resolve().is_relative_to(local)
                or plan["output"] != str(directory) or plan["review"] != link["review"] or plan["unit"] != link["unit"]
                or plan["config"]["runq_root"] != str(queue) or plan["config"]["predecessor"] != link["predecessor"]
                or link["predecessor"]["owner"] != launch["output"]):
            raise ValueError("补跑计划与启动指针不符")
        state, _ = json_observation(directory / "scheduler.json")
        if not state or state["config"] != plan["config"]:
            raise ValueError("补跑调度记录与冻结配置不符")
        gate = link["predecessor"]
        receipt = read_bound(state["npu_release"]) if state.get("npu_release") else None
        if receipt and receipt["predecessor"] != gate:
            raise ValueError("补跑放行凭据与前置作业不符")
        counts, running, cards = Counter(), Counter(), Counter()
        by_backend = {"cpu": Counter(), "npu": Counter()}
        with closing(sqlite3.connect((queue / "queue.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            pred = db.execute("""SELECT job_key,state,started,json_extract(spec,'$.owner'),json_extract(spec,'$.task_id')
                                 FROM jobs WHERE id=?""", (gate["job"],)).fetchone()
            if not pred or (pred[0], pred[3], pred[4]) != (gate["job_key"], gate["owner"], gate["task_id"]):
                raise ValueError("前置作业的队列身份不符")
            rows = db.execute("""SELECT j.id,j.generation,j.state,COALESCE(j.backend,json_extract(j.spec,'$.allowed[0]')),
                             j.pid,j.ticks,l.card FROM jobs j LEFT JOIN leases l ON j.lease=l.id
                             WHERE json_extract(j.spec,'$.owner')=?""", (str(directory),))
            for ident, generation, status, backend, pid, ticks, card in rows:
                counts[status] += 1
                by_backend[backend][status] += 1
                if (status == "running" and live({"pid": pid, "start_ticks": ticks})
                        and process_unit(pid) == unit(queue, "job", ident, generation)):
                    running[backend] += 1
                    if card is not None:
                        cards[card] += 1
        service = systemd_observation(link["unit"])
        props = service["properties"]
        identity = state["controller_identity"]
        controller_live = (props.get("ActiveState") == "active" and props.get("InvocationID") == link["invocation"]
                           and str(identity["pid"]) == props.get("MainPID") and live(identity)
                           and identity["pid"] in cgroup_observation(service)["members"])
        choices, detail = json_observation(directory / "selected.json")
        if choices is None and detail.get("status") != "missing":
            raise ValueError("无法读取补跑选方")
        waiting = sum(r["status"] == "pending" and r["device"] == "npu:0" and not r.get("runq_id")
                      for r in state["tasks"].values())
        result["deferred_followup"] = dict(output=str(directory), unit=link["unit"], controller_live=controller_live,
            status=state["status"], blocking_reason=state.get("blocking_reason"), stage_b_gate=state["stage_b_gate"],
            plan=link["plan"], review=link["review"], dispositions=review["modes"], planned_tasks=review["phase_counts"],
            selected_on_target=len(choices or {}), queue_counts=dict(counts), by_backend=by_backend,
            live_workers=dict(running), npu_workers_by_card=dict(cards), planned_ready_npu_without_queue_job=waiting,
            predecessor=dict(id=gate["job"], state=pred[1], started=pred[2]), npu_release=receipt)
        result["sources"].extend([link["plan"]["path"], link["review"]["path"], str(directory / "scheduler.json"),
                                  "systemctl --user show " + link["unit"]])
        gate_text = "已放行" if receipt else "等待启动"
        result["summary"] += (f" · 早期补跑选方={len(choices or {})}，队列={dict(counts)}"
                              f" (CPU {running['cpu']}，NPU {running['npu']}) · {gate['job']}={pred[1]}，补跑 NPU {gate_text}"
                              f" · 补跑控制器={props.get('ActiveState')}，B={state['stage_b_gate']}")
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
        result["summary"] += f" · 早期补跑不可核验 ({error})"


def observe(root):
    cloud = observe_cloud(root)
    if cloud is not None:
        return cloud
    path = root / LAUNCH
    launch, pointer = json_observation(path)
    result = {
        "kind": "unavailable", "summary": "本机启动指针不可核验",
        "sources": [str(LAUNCH)], "next_check": "cat docs/STATUS.md", "pointer": pointer,
    }
    if launch is None:
        return result
    try:
        json.dumps(launch, allow_nan=False)
    except ValueError as error:
        result["summary"] = f"启动指针含无效数值 ({error})"
        return result
    observe_round(root, launch, result)
    observe_deferred_followup(root, launch, result)
    _, after = json_observation(path)
    if after.get("sha256") != pointer["sha256"]:
        if result["kind"] == "live":
            result["kind"] = "snapshot_only"
        result["summary"] += " · 采样期间启动指针已更换，请重新查询"
        result["next_check"] = "python scripts/status.py"
    return result


def observe_round(root, launch, result):
    unit, output = launch.get("unit"), launch.get("output")
    if not isinstance(unit, str) or not unit or not isinstance(output, str) or not output:
        result["summary"] = "启动指针缺少有效的 unit 或 output"
        return
    try:
        local = (root / ".local").resolve()
        directory = (root / output).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        result["summary"] = f"轮次路径不可读 ({error})"
        return
    if not directory.is_relative_to(local):
        result["summary"] = "轮次输出位于另一工作树，无法在此检出核验"
        return
    relative = Path(".local") / directory.relative_to(local)
    result["sources"].append(str(relative / "scheduler.json"))
    result["binding"] = {key: launch.get(key) for key in (
        "unit", "foundation_commit", "plan_path", "plan_sha256", "prepared_path", "current_review",
        "output", "log", "budget_ledger", "deadline_unix",
    )}
    for key in ("fresh_shannon", "temporary_card_window", "last_signal_admission", "deferred_source_review"):
        if key in launch:
            result["binding"][key] = launch[key]
    try:
        report = build_report(directory)
        controller = report["lifecycle"]["controller"]
        ledger = report["resources"]["budget_ledger"] or {}
        result["scheduler"] = {
            "status": report["status"], "stage": report["stage"], "updated_unix": report["updated_unix"],
            "blocking_reason": report["blocking_reason"], "task_counts": report["execution"]["task_counts"],
            "verified_completed_tasks": report["execution"]["verified_completed_tasks"],
            "selected_models": report["execution"]["selected_models"],
            "stage_b_gate": report["gates"]["stage_b_recorded"], "controller": controller,
            "budget": {k: ledger.get(k) for k in ("device_seconds", "max_device_seconds", "deadline_unix")},
            "observation_errors": report["observation_errors"],
        }
    except (OSError, IndexError, KeyError, ValueError, TypeError, AttributeError) as error:
        result["summary"] = f"调度记录不可核验 ({error})"
        return
    scheduler_paths = {"scheduler.json", str(directory / "scheduler.json")}
    if report["status"] == "unavailable" or any(e["path"] in scheduler_paths for e in report["observation_errors"]):
        result["summary"] = "本机调度记录缺失或不可读"
        return
    result["kind"] = "snapshot_only"
    result["next_check"] = shlex.join(["python", "-m", "pilotlab.inspect3", "--round", str(relative)])
    service = systemd_observation(unit)
    group = cgroup_observation(service)
    props = service.get("properties", {})
    recorded_service = launch.get("systemd", {})
    result.update(systemd=service, cgroup=group)
    result["sources"].extend([f"systemctl --user show {unit}", "/sys/fs/cgroup", "/proc"])
    result["summary"] = (f"{unit} · scheduler={report['status']} stage={report['stage']} "
                         f"tasks={report['execution']['task_counts']} B={report['gates']['stage_b_recorded']} "
                         f"blocker={report['blocking_reason']} "
                         f"· systemd={props.get('ActiveState', 'unknown')} cgroup={group['status']}")
    observe_queue_additions(launch, result)
    if not isinstance(recorded_service, dict):
        result["summary"] += " · 启动指针中的服务身份无效"
        return
    expected = recorded_service.get("InvocationID")
    live = (service["status"] == "observed" and props.get("LoadState") == "loaded"
            and props.get("ActiveState") == "active" and props.get("ControlGroup")
            and group["status"] == "populated" and controller.get("alive") is True
            and controller.get("same_start_ticks") is True and controller["pid"] in group["members"]
            and str(controller["pid"]) == props.get("MainPID")
            and (not expected or props.get("InvocationID") == expected))
    if not live:
        result["summary"] += " · 未绑定到本次运行的活控制器"
        return
    result["kind"] = "live"
    result["summary"] += f" · MainPID={controller['pid']} cgroup_pids={len(group['members'])}"
    result["sources"].append("npu-smi info -m / npu-smi info")
    try:
        devices = driver_processes()
        members = set(group["members"])
        if launch.get("runq_root"):
            from pilotlab.runq_devices import process_unit
            from pilotlab.runq_store import unit as worker_unit
            from pilotlab.scheduler3 import live
            state, _ = json_observation(directory / "scheduler.json")
            workers = {"cpu": [], "npu": []}
            for row in (state or {}).get("tasks", {}).values():
                if row.get("status") != "running" or not row.get("attempts"):
                    continue
                attempt = row["attempts"][-1]
                identity = attempt.get("process")
                if not live(identity):
                    continue
                name = process_unit(identity["pid"])
                q = row.get("queue") or {}
                if (q.get("job_id") != attempt.get("runq_id") or not isinstance(q.get("generation"), int)
                        or name != worker_unit(launch["runq_root"],"job",attempt["runq_id"],q["generation"])
                        or name != attempt.get("unit")):
                    continue
                workers["cpu" if row["device"] == "cpu" else "npu"].append(identity["pid"])
                members.add(identity["pid"])
            result["worker_units"] = workers
            result["summary"] += f" · Stage A CPU workers={len(workers['cpu'])} NPU workers={len(workers['npu'])}"
        by_card = {}
        for card, pids in devices.items():
            owned = members.intersection(pids)
            if owned:
                by_card[card] = sorted(owned)
        result["driver"] = {"status": "observed", "service_pids_by_physical_card": by_card}
        result["summary"] += f" · driver_cards={len(by_card)} driver_pids={len(set().union(*by_card.values()))}"
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, ImportError) as error:
        result["driver"] = {"status": "unavailable", "reason": str(error)}
        result["summary"] += " · NPU 驱动不可核验"
