"""Small observations on the shared mount for the field operator."""

from collections import Counter
import socket
import time

from rank import read
from site_metrics import write
from task_codes import short_code


def event(state, **fields):
    from runqlib.shared_io import locked

    with locked(state / "site-events.lock"):
        path = state / "site-events.json"
        previous = read(path, [])
        write(path, [dict(at=time.time(), host=socket.gethostname(), **fields), *previous[:15]])


def publish(state, journal, plan):
    from runqlib import work_view
    from runqlib.work_ledger import live_yield

    journal.refresh()
    cards, recover, control = Counter(), [], Counter()
    recover_count = 0
    requested, released, waiting = [], [], []
    releasing = set()
    for path in (state / "releases").glob("*/*.json"):
        request = read(path)
        if request:
            releasing.add((request["task"], request["generation"]))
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
            if running and not pending and (area / "yield.json").is_file():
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
        if any(journal.cache.get(k, {}).get("state") != "accepted" for k in descriptor["after"]):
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
                 ready_npu_shapes=dict(cards), placement_examples=waiting, recover=recover, recover_count=recover_count,
                 awaiting_release=len(requested),
                 awaiting_release_examples=requested[:6], confirmed_release=len(released), released_examples=released[:6])
    write(state / "site-brief.json", value)
    return value


def maintain(root, state, journal, diagnose, *, final=False):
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
            plan = active_plan(journal)
            current = (root / "current").resolve(strict=True)
            inspected = diagnose(journal, read(current / "identity.json")["revision"])
            stamp = [current.name, plan["revision"], report["updated"], report["counts"]]
            unchanged = last.get("stamp") == stamp and not last.get("again")
            if unchanged and not read(state / "site-brief.json", {}).get("awaiting_release"):
                return int(inspected)
            added = int(inspected) + (0 if unchanged else hook(root, state, "advance"))
            publish(state, journal, active_plan(journal))
            write(marker, dict(stamp=stamp, again=bool(added), poll_at=tick))
            return added
    except BlockingIOError:
        if final:
            raise
        return 0


def brief(state, report):
    field = read(state / "site-brief.json", {})
    recent = read(state / "site-events.json", [])
    out = dict(field, events=recent[:6])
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
    return (f"{report['id']} 清单r{field.get('revision','?')} 完成{counts.get('accepted',0)}/{report['total']} "
            f"在途{active} 阻塞{counts.get('blocked',0)} 暂缓{counts.get('deferred',0)} 撤{counts.get('withdrawn',0)} "
            f"实例{report['recent_nodes']} 空卡{report['idle_chips']}/{report['visible_chips']} NPU 卡组 {shape} "
            f"待恢复{field.get('recover_count','?')} 交卡已确认{field.get('confirmed_release','?')}/"
            f"待确认{field.get('awaiting_release','?')} 最近{latest} 采样{sample}")
