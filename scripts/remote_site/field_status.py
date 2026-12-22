"""Small observations on the shared mount for the field operator."""

from collections import Counter
import socket
import time

from rank import read
from site_metrics import write
from task_codes import short_code


def event(state, **fields):
    from runqlib.shared_io import locked

    if (state / "authority/host.json").exists():
        import uuid
        name = uuid.uuid4().hex
        write(state / "authority/events" / (name + ".json"),
              dict(id=name, at=time.time(), host=socket.gethostname(), **fields))
        return
    with locked(state / "site-events.lock"):
        path = state / "site-events.json"
        previous = read(path, [])
        write(path, [dict(at=time.time(), host=socket.gethostname(), **fields), *previous[:15]])


def collect_failures(state):
    from rank import key
    from runqlib.shared_io import atomic_json

    deadline = time.monotonic() + 1
    for path in (state / "authority/failures").glob("*.json"):
        report = read(path)
        if report:
            event = report["event"]
            task, generation = key(event["task"]), int(event["generation"])
            atomic_json(state / "errors" / task / f"{generation}.json", event, replace=False)
            if report["candidate"]:
                atomic_json(state / "debug/pending" / f"{task}-{generation}.json", report["candidate"], replace=False)
            path.unlink(missing_ok=True)
        if time.monotonic() >= deadline:
            break


def collect_events(state):
    pending = list((state / "authority/events").glob("*.json"))
    if pending:
        path = state / "site-events.json"
        previous = read(path, [])
        rows = {r.get("id", str(r)): r for r in previous}
        processed = []
        deadline = time.monotonic() + 1
        for item in pending:
            record = read(item)
            if record:
                rows[record["id"]] = record
            processed.append(item)
            if time.monotonic() >= deadline:
                break
        write(path, sorted(rows.values(), key=lambda r: r["at"], reverse=True)[:16])
        for item in processed:
            item.unlink(missing_ok=True)


def publish(state, journal, plan, root=None):
    from runqlib import work_view
    from runqlib.work_ledger import live_yield

    journal.refresh()
    cards, recover, control = Counter(), [], Counter()
    gates = Counter()
    recover_count = 0
    requested, released, waiting = [], [], []
    releasing = set()
    for path in (state / "releases").glob("*/*.json"):
        request = read(path)
        if request:
            releasing.add((request["task"], request["generation"]))
    victims = {(name, g) for head in journal.cache.values() if head.get("state") == "handover"
               for name, g in head.get("victims", {}).items()}
    for name, descriptor in journal.config["tasks"].items():
        head = journal.cache.get(name, {})
        task_control = plan["controls"].get(name, {}).get("status", "active")
        control[task_control] += 1
        parts = head.get("parts", [])
        running = head.get("state") in ("running", "claimed", "handover")
        if parts and head.get("state") != "accepted" and (
                running or task_control != "active" or head.get("reason") in ("cooperative_yield", "priority_yield")):
            area = journal.attempt(head)
            pending = (name, head["generation"]) in releasing
            may_yield = task_control == "deferred" or (name, head["generation"]) in victims or head.get("loan")
            if running and not pending and may_yield:
                pending = bool(live_yield(journal, head))
            receipts = [] if running and not pending else [read(area / f"released-{i}.json", {}) for i in range(len(parts))]
            if pending or any(receipts):
                complete = bool(receipts) and all((r.get("task"), r.get("generation"), r.get("node"), r.get("state")) ==
                              (name, head["generation"], p["node"], "released") for p, r in zip(parts, receipts))
                sample = dict(task=short_code(name), generation=head["generation"], nodes=len(parts))
                (released if complete else requested).append(sample)
        if task_control != "active":
            continue
        if head.get("state", "pending") not in {"opening", "pending"}:
            continue
        if head.get("checkpoint"):
            recover_count += 1
            if len(recover) < 6:
                recover.append(dict(task=short_code(name), generation=head["generation"]))
        parents = [k for k in descriptor["after"] if journal.cache.get(k, {}).get("state") != "accepted"]
        if parents:
            for parent in parents:
                gate = journal.config["tasks"][parent].get("metadata", {}).get("r4", {})
                if gate.get("stage") in ("probe", "restore"):
                    gates[gate.get("family") or gate.get("model_id") or parent] += 1
                    break
            continue
        npu = [v for v in descriptor["variants"] if v["backend"] == "npu"]
        if not npu or len(npu) != len(descriptor["variants"]):
            continue
        smallest = min(npu, key=lambda v: v["nodes"] * v["chips"])
        cards[f"{smallest['nodes']}×{smallest['chips']}"] += 1
        if len(waiting) < 3:
            row = work_view.task(state, name)
            waiting.append(dict(task=short_code(name), nodes=smallest["nodes"], chips=smallest["chips"],
                                hbm_mib=smallest.get("hbm_mib"), minimum_hbm_mib=smallest.get("min_hbm_mib"),
                                reasons=row.get("wait_reasons"), sampled=row.get("decision_at")))
    value = dict(at=time.time(), revision=plan["revision"], sealed=plan["sealed"], controls=dict(control),
                 ready_npu_shapes=dict(cards), waiting_for_gate=dict(gates), placement_examples=waiting, recover=recover, recover_count=recover_count,
                 awaiting_release=len(requested),
                 awaiting_release_examples=requested[:6], confirmed_release=len(released), released_examples=released[:6])
    from policy import applied_policies, definitions
    worksets,promotions=definitions(applied_policies(state,plan))
    index = read(state / "r4-decision-index.json")
    if index:
        index["decisions"].update(dict.fromkeys(promotions,"long96"))
    if index and (state / "authority/host.json").exists():
        # Each automatic R4 expansion is published before its corresponding decision receipt.
        published = {p.stem for p in (state / "r4-decisions").glob("*.json")}
        bounded = set(index["decisions"]) <= published and not (state / "r4-publishing/intent.json").exists()
        horizon = dict(batch_id=journal.identity, revision=plan["revision"], bounded=bounded)
        path = state / "authority/horizon.json"
        if read(path) != horizon:
            write(path, horizon)
    if any(d.get("metadata",{}).get("r4",{}).get("cohort") for d in journal.config["tasks"].values()):
        from research_groups import summarize, probe_summary
        from r5_groups import with_sampling, panel_models
        frozen = read((root or state.parent) / "base/inputs/research.json", {})
        worksets = with_sampling(worksets, (t["metadata"]["r4"]["case"] for t in journal.config["tasks"].values()),
                                 panel_models(frozen.get("design", {})))
        value["worksets"] = worksets
        value["research"] = summarize(journal.config["tasks"],journal.cache,plan["controls"],worksets)
        value["probes"] = probe_summary(journal.config["tasks"],journal.cache,plan["controls"])
        failures = [s for s in journal.cache.values() if s.get("capacity_failures")]
        value["capacity"] = dict(tasks=len(failures), events=sum(len(s["capacity_failures"]) for s in failures),
                                 accepted=sum(s["state"] == "accepted" for s in failures),
                                 exhausted=sum(s["state"] == "blocked" and s.get("reason") == "capacity_exhausted"
                                               for s in journal.cache.values()))
        if index and (state / "authority/host.json").exists():
            value["scientific_pending"] = sorted(set(index["decisions"])-published)
    write(state / "site-brief.json", value)
    return value


def maintain(root, state, journal, diagnose, *, final=False, science_reader=None):
    """One participant evaluates each observed frontier, including its final pre-exit frontier."""
    from decisions import hook
    from runqlib import work_view
    from runqlib.shared_io import locked
    from snapshots import active_plan

    directory = state / "site-policy"
    marker = state / "site-maintenance.json"

    def recent(record):
        return not final and 0 <= time.time() - record.get("poll_at", 0) < 4

    if recent(read(marker, {})):
        return 0
    try:
        with locked(directory / "apply.lock", nonblocking=not final):
            last = read(marker, {})
            if recent(last):
                return 0
            tick = time.time()
            write(marker, dict(last, poll_at=tick))
            report = work_view.overview(state)
            if (state / "authority/host.json").is_file():
                write(state / "coordinator-brief.json", report)
            plan = active_plan(journal)
            current = (root / "current").resolve(strict=True)
            inspected = diagnose(journal, read(current / "identity.json")["revision"])
            stamp = [current.name, plan["revision"], report["updated"], report["counts"]]
            unchanged = last.get("stamp") == stamp and not last.get("again")
            science = [current.name, plan["revision"], report["counts"].get("accepted", 0)]
            reconsider = last.get("science") != science or last.get("again") or last.get("science_pending")
            completed = last.get("science")
            added = int(inspected)
            if science_reader and (reconsider or science_reader.future is not None):
                changed, observed = science_reader.poll(root, state, science)
                added += changed
                completed = observed or completed
            elif reconsider:
                added += hook(root, state, "advance")
                completed = science
            if (not unchanged or added or
                    read(state / "site-brief.json", {}).get("awaiting_release")):
                publish(state, journal, active_plan(journal), root)
            write(marker, dict(stamp=stamp, science=completed, again=bool(added), poll_at=tick,
                               science_pending=bool(science_reader and (science_reader.future or completed != science))))
            return added
    except BlockingIOError:
        if final:
            raise
        return 0


def brief(state, report):
    field = read(state / "site-brief.json", {})
    recent = read(state / "site-events.json", [])
    out = dict(field, events=recent[:6])
    if (state / "authority/host.json").exists():
        out["coordinator"] = read(state / "authority/status.json", {})
    if "sealed" in report and report.get("workload_revision") is not None:
        out["revision"] = report["workload_revision"]
        out["sealed"] = report["sealed"]
    else:
        head = read(state / "plan/head.json")
        if head is not None:
            out["revision"] = head["revision"]
            rec = read(state / "plan/revisions" / (head["head"] + ".json"))
            out["sealed"] = rec["changes"].get("seal", False)
    return out


def brief_line(report):
    field, counts = report["field"], report["counts"]
    shapes = sorted(field.get("ready_npu_shapes", {}).items(), key=lambda item: (-item[1], item[0]))
    shape = ",".join(f"{k}:{n}" for k, n in shapes[:3]) or "—"
    if len(shapes) > 3:
        shape += f"+{len(shapes)-3}类"
    event = next(iter(field.get("events", [])), {})
    job = str(event.get("job") or event.get("session") or "")[:20]
    latest = f"{event.get('action', '—')} {job}".strip()
    active = sum(counts.get(k, 0) for k in ("running", "claimed", "handover"))
    sample = time.strftime("%m-%d %H:%M", time.localtime(field["at"])) if field.get("at") else "—"
    coord = field.get("coordinator")
    authority = "" if coord is None else " 协调器=" + (time.strftime("%H:%M:%S", time.localtime(coord["at"])) if coord else "待首报")
    if coord:
        authority += (f" 派发{coord.get('schedule_seconds', '?')}s 集中存盘占用{coord.get('io_active', 0)}/{coord.get('io_slots') or '∞'}"
                      f" 让位待核{coord.get('io_handovers', 0)}")
    if coord and coord.get("protocol") == 2:
        authority += (f" r{coord.get('revision')} 读{coord['readers']} 登记{coord['listed']} "
                      f"空卡待派{coord['waiting']} 最久{coord['oldest_wait_s']}s 未访{coord['unread']} "
                      f"派单待见{coord['unacknowledged_grants']} 实例待退{coord['release_pending']} 读错{coord.get('read_errors', 0)}")
        if "starts_committed" in coord:
            authority += (f" 可发开工{coord['ready_waiting']} 最久{coord['oldest_ready_s']}s "
                          f"等会话{coord['ready_unconfirmed']} 退回待收尾{coord['ready_closing']} "
                          f"就绪读错{coord['ready_read_errors']} 节点回执读错{coord.get('attempt_read_errors', 0)} 检查点回执读错{coord.get('checkpoint_read_errors', 0)} 本次累计开工{coord['starts_committed']}")
        policy = coord.get("dispatch") or {}
        if policy:
            recent = policy.get("outcomes_15m", {})
            authority += (f" 优先交接{policy['active']}/{policy['cap']} "
                          f"{'收紧' if policy['pressure'] else '常规'} 5分失联{policy['lost_sessions_5m']} "
                          f"15分获准/未成={recent.get('start',0)}/{recent.get('miss',0)}")
        gates = field.get("waiting_for_gate", {})
        if gates:
            authority += " 等门禁任务 " + ",".join(f"{k}={n}" for k,n in sorted(gates.items()))
    return (f"{report['id']} 清单r{field.get('revision','?')} 完成{counts.get('accepted',0)}/{report['total']} "
            f"在途{active} 阻塞{counts.get('blocked',0)} 暂缓{counts.get('deferred',0)} 撤{counts.get('withdrawn',0)} "
            f"实例{report['recent_nodes']} 空卡{report['idle_chips']}/{report['visible_chips']} NPU 卡组 {shape} "
            f"待恢复{field.get('recover_count','?')} 交卡已确认{field.get('confirmed_release','?')}/"
            f"待确认{field.get('awaiting_release','?')} 最近{latest} 采样{sample}{authority}")
