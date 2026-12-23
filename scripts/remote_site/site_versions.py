"""Small, read-only view of installed and recently observed program identities."""
import json
from pathlib import Path
import time


def read(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def versions(program, state, *, now=None):
    now = time.time() if now is None else now
    result = {k:program[k] for k in ("kind","revision","base","runq","implementation")}
    if program.get("coordination") != "mount":
        return result
    directory = Path(state)/"authority"
    status = read(directory/"status.json")
    display = read(directory/"display.json")
    totals = dict(current=0, other=0, unknown=0, stale=0)
    def age(row):
        at = row.get("at")
        return round(now-at, 1) if isinstance(at, (int,float)) and 0 < at <= now else None
    def matches(row):
        if not row.get("executor") or row.get("revision") is None:
            return "unknown"
        return ("current" if row["executor"] == program["runq"]
                and str(row["revision"]) == str(program["revision"]) else "other")
    for row in display.values():
        if not isinstance(row,dict):
            totals["unknown"] += 1
            continue
        elapsed = age(row)
        lease = row.get("lease")
        if elapsed is None or not isinstance(lease,(int,float)):
            totals["unknown"] += 1
        elif elapsed >= lease:
            totals["stale"] += 1
        else:
            totals[matches(row)] += 1
    workers, listed = status.get("workers"), status.get("listed")
    return dict(result, coordinator=dict(revision=status.get("revision"), runq=status.get("executor"),
                age_s=age(status), match=matches(status)), instances=totals, registered=listed, samples=workers)


def summary(report):
    print(f"安装 r{report['revision']}  runq {report['runq']}")
    if "coordinator" not in report:
        return
    c, t = report["coordinator"], report["instances"]
    revision = c["revision"] if c["revision"] is not None else "?"
    age = f"{c['age_s']}s" if c["age_s"] is not None else "未知"
    print(f"协调器 r{revision}  runq {(c['runq'] or '?')[:12]}  心跳距今 {age}")
    print(f"实例 同版 {t['current']}  异版 {t['other']}  缺证 {t['unknown']}  过期 {t['stale']}  "
          f"登记 {report['registered'] if report['registered'] is not None else '?'}  "
          f"协调器采样 {report['samples'] if report['samples'] is not None else '?'}")
