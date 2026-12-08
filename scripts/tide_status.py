#!/usr/bin/env python3
"""在挂卷机上阅读 Tide R3 的任务、会话和故障记录。仅需 Python 标准库。"""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import sys
import tempfile
import time
from typing import Optional


FIELD_ROOT = Path("/efs-mi-east4-4/l00580095/tide")
RUN = Path("runs/r3-ab-v6")
RELEASE = Path("releases/r3-efs-v6")
UNKNOWN = "未知"
LIVE = "近期执行中"
VIEWS = {
    "overview": "全局进度、可接单资源、就绪任务和等待原因（默认）",
    "jobs": "各作业会话的心跳、卡数、认领数和最近一次显存余量",
    "running": "近期回报执行中的任务，--all 查全部认领，--observe 比较两次心跳、队列回执和训练进度",
    "errors": "当前阻塞任务的原因和 rank 证据，另列模型复核及异常退出的会话",
    "history": "历次重试、释放、失联接管和阻塞，按裁决时间从新到旧",
    "task": "指定任务 ID，查看依赖、进度、历次尝试和选定代次的现场",
    "storage": "扫描共享卷，统计冻结输入、检查点与运行文件占用",
    "io": "挂卷机读近期端点的检查点收尾耗时，训练实例加 --client 采样该挂载的 NFS 吞吐和延迟",
}
STATES = {
    "claimed": "已认领", "running": "执行中", "queued": "已排队", "pending": "等待启动",
    "completed": "完成", "imported": "已从冻结输入接纳", "blocked": "阻塞", "failed": "失败",
    "fenced": "失联代次已关闭", "released": "已释放", "retry": "可再派发",
    "cancelled": "已取消", "unconfirmed": "退出状态待确认", "stopped": "已退出",
    "exclusive": "独占", "shared": "可共享",
}
REASONS = {
    "waiting_for_chip_group_hbm_or_host": "等待满足卡组、每卡显存及主机资源的实例",
    "waiting_for_cpu_or_ram": "等待 CPU 线程或主存",
    "waiting_for_site_host_budget": "等待本站主机资源额度",
    "waiting_for_target_hbm_probe": "等待本站显存首测",
    "waiting_for_capacity_first_seed": "等待首个种子的容量复核",
    "preferring_unmeasured_recipe": "优先让其他尚未测量的配方首测",
    "capacity_exhausted_on_instance": "已有此实例容量档的失败证据",
    "waiting_for_untried_chip_group": "等待尚未测试过的卡组容量档",
    "waiting_for_wider_instance": "等待单个实例提供更多卡",
    "waiting_for_first_seed": "等待首个开发种子",
    "ready": "已就绪", "awaiting_dependencies_or_selection": "等待前置任务或配方选择",
    "assigned_to_peer": "归另一站点执行", "formal_recipe_frozen": "正式配方已锁定",
    "candidate_deferred_by_policy": "派发策略暂缓该候选", "not_tested": "本轮未测",
    "capacity_oom": "候选在相应硬件容量档已有独占 OOM 证据",
    "idle_no_admissible_task": "持续没有可接任务，已自然退出",
    "final": "本站收尾", "drained": "本站排空", "session_drained": "本会话排空",
    "allocation stopped": "作业停止，认领已释放", "lost_owner": "原会话失联",
    "shared NPU allocation OOM; repeat on an exclusive chip": "共享执行发生显存分配失败，后续改为独占重试",
    "exclusive NPU capacity exhausted on this hardware": "该候选在此硬件容量档有独占显存不足的证据",
    "NPU OOM with observed external or co-resident use": "发生显存分配失败，采样同时观察到同卡占用",
    "NPU OOM requiring capacity evidence review on this placement": "发生显存分配失败，独占容量证据仍待复核",
}


def reason(value):
    if not value:
        return "未记录原因"
    if value.startswith("NPU OOM with incomplete placement evidence"):
        return "显存分配失败，设备放置证据不全 · " + value
    if value.startswith("runq rank state "):
        return "队列报告训练进程退出 · " + value
    return REASONS.get(value, value)


def state(value, decision_reason=None):
    if value == "released" and decision_reason == "formal_recipe_frozen":
        return "已关闭（配方已冻结）"
    return STATES.get(value, value or UNKNOWN)


def gib(value, unit=1):
    return UNKNOWN if value is None else f"{value * unit / 2**30:.2f} GiB"


def size(value):
    if value is None:
        return UNKNOWN
    for label, unit in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if value >= unit:
            return f"{value / unit:.2f} {label}"
    return f"{value} B"


def age(stamp, now):
    if type(stamp) not in (int, float) or not math.isfinite(stamp):
        return UNKNOWN
    seconds = round(now - stamp)
    if seconds < 0:
        return f"比本机快 {-seconds} 秒"
    return f"{seconds} 秒前" if seconds < 600 else f"{seconds // 60} 分钟前"


def counts(values, unit):
    if values is None:
        return UNKNOWN
    return "、".join(f"{n} 卡 {count} {unit}" for n, count in sorted(values.items(), key=lambda p: int(p[0]))) or "无"


def visible(rows, limit):
    if limit and len(rows) > limit:
        print(f"显示 {len(rows)} 条中的前 {limit} 条，--limit 0 可看全部。")
        return rows[:limit]
    return rows


def query(args, *flags):
    paths = []
    for opt in ("run_dir", "state_dir", "checkpoint_dir", "results_dir", "object_dir"):
        path = getattr(args, opt)
        if path is not None:
            paths.extend(["--" + opt.replace("_", "-"), str(path)])
    result = subprocess.run([sys.executable, "-B", str(args.root / "job.py"), *paths, *flags],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"job.py 查询失败（退出码 {result.returncode}）\n{result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout)


def checkpoint_reader(args):
    # Cumulative releases can add ledgers (e.g. k1-005) to the original c945 layout.
    bundle = args.root / ".tide-program/current.bundle"
    if bundle.is_file():
        open_bundle = runpy.run_path(str(args.root / "job.py"))["open_bundle"]
        with open_bundle(bundle.read_bytes()) as archive, tempfile.TemporaryDirectory() as tmp:
            module = runpy.run_path(archive.extract("checkpoints.py", tmp))
    else:
        module = runpy.run_path(str(args.root / RELEASE / "checkpoints.py"))
    return module["Run"](args), module["work_dirs"]


def task_labels(root, names):
    """Only take model and stage from the frozen catalog. Runtime values come from EFS."""
    stages = {"prefix": "前缀训练", "screen": "开发初筛", "follow": "延长校准", "new_b": "正式 B",
              "confirmation": "独立确认", "original_b": "原配方 B"}
    wanted = set(names)
    if not wanted:
        return {}
    with (root / RELEASE / "baseline-tasks.csv").open(newline="", encoding="utf-8-sig") as src:
        return {r["task"]: f"{r['model']} · {stages.get(r['stage'], r['stage'])}"
                for r in csv.DictReader(src) if r["task"] in wanted}


def overview(data):
    pending = data.get("pending_protocol") or {}
    exchange = data.get("exchange") or {}
    models = pending.get("planned_models", exchange.get("owned_models", data.get("models")))
    print(f"本站 {models} 个模型 · 查询程序 {(data.get('program') or {}).get('revision', UNKNOWN)}")
    if pending:
        print("本站分工尚待初始化，首个作业完成登记后可查看派发进度。")
    else:
        progress = data.get("onsite_endpoints", {})
        print(f"本站已完成的端点  前缀 {progress.get('prefix_1mi', UNKNOWN)}  初筛 {progress.get('screen', UNKNOWN)}  "
              f"延长校准 {progress.get('follow', UNKNOWN)}")
        print(f"模型进度  已选配方 {data['decisions']}  正式 B 完成 {data['new_formals']}  "
              f"独立确认 {exchange.get('owned_confirmations', data['confirmations'])}/{models}")
    dispatch = "允许认领"
    if data["final_published"]:
        dispatch = "已发布本站终态"
    elif data["draining"]:
        dispatch = "正在排空"
    elif pending:
        dispatch = "等待初始化"
    print(f"派发  {dispatch} · 在途认领 {len(data['claimed'])} 项 · 当前阻塞 {len(data['blocked'])} 项 · "
          f"待复核模型 {len(data['models_requiring_review'])} 个")
    cap = data.get("site_capacity") or data.get("target_capacity") or {}
    widths = cap.get("observed_instances_by_healthy_chips")
    if widths:
        print(f"可接单实例（近期上报）  {counts(widths, '个')} · "
              f"已观测 {cap.get('total_observed_healthy_chips', UNKNOWN)} 张健康卡 · "
              f"缺近期采样 {cap.get('unobserved_instances', UNKNOWN)} 个")
    else:
        print("可接单实例  本次无有效容量样本 · 平台实际分配卡数未知 · "
              f"缺近期采样 {cap.get('unobserved_instances', UNKNOWN)} 个")
    if not (pending or data["draining"] or data["final_published"]):
        print("已就绪且未认领（按每项所需卡数）  " + counts(cap.get("unclaimed_ready_by_ranks"), "项"))
        beyond = cap.get("ready_beyond_observed_width_by_ranks")
        if beyond:
            print("超过当前最大单实例卡数  " + counts(beyond, "项"))
    for key, n in sorted(data.get("placement_waits", {}).items(), key=lambda p: -p[1]):
        print(f"  等待派发  {n} 项 · {reason(key)}")
    exited = sum(failed_session(row) for row in data["sessions"].values())
    if exited:
        print(f"会话异常退出记录 {exited} 条。")
    if data["blocked"] or data["models_requiring_review"] or exited:
        print("用 errors 查看现场和原始异常。")


def platform(session, owner):
    name = session.get("allocation") or owner
    suffix = "-" + owner
    return name[:-len(suffix)] if name.endswith(suffix) else name


def failed_session(row):
    return row.get("state") == "stopped" and (row.get("reason") or "").startswith("error:")


def session_state(row, now):
    if row.get("state") == "stopped":
        return "已退出"
    if row.get("state") != "running" or row.get("at") is None or row.get("last_heartbeat") is None:
        return "待上报"
    # R3 v6 uses a 120-second lease for both the sample and the heartbeat.
    if not all(recent(row[key], now) for key in ("at", "last_heartbeat")):
        return "读数过期"
    return "已请求排空" if row.get("drain_requested") else "近期在线"


def recent(stamp, now):
    return type(stamp) in (float, int) and abs(now - stamp) <= 120


def jobs(data, limit):
    sessions = data["sessions"]
    claimed = Counter(row["owner"] for row in data["claimed"].values())
    now = time.time()
    online = [owner for owner, row in sessions.items() if session_state(row, now) == "近期在线"]
    print(f"EFS 已登记 {len(sessions)} 个会话 · 近期在线且允许接单 {len(online)} 个 · "
          f"其中零认领 {sum(not claimed[o] for o in online)} 个。")
    print("平台排队中和登记前退出的作业需在平台查看。")
    order = {"近期在线": 0, "已请求排空": 1, "待上报": 2, "读数过期": 3, "已退出": 4}
    rows = sorted(sessions.items(), key=lambda p: (order[session_state(p[1], now)], platform(p[1], p[0]), p[0]))
    for owner, row in visible(rows, limit):
        free = row.get("free_hbm_bytes_per_chip") or []
        span = UNKNOWN
        if free:
            span = gib(min(free))
            if max(free) != min(free):
                span += " ～ " + gib(max(free))
        print(f"{platform(row, owner)} · {session_state(row, now)} · 最近健康卡 {row.get('healthy_chips', UNKNOWN)} · "
              f"认领 {claimed[owner]} 项 · 最近每卡空余 {span}")
        extra = " · " + reason(row["reason"]) if row.get("reason") else ""
        print(f"  会话 {owner} · 修订 {row.get('program_revision') or UNKNOWN} · 心跳 {age(row.get('last_heartbeat'), now)}"
              f" · 资源采样 {age(row.get('at'), now)}{extra}")


def token_progress(row):
    value, target = row.get("observed_tokens"), row.get("target_tokens")
    if value is not None and target:
        return f"累计 {value:,} / {target:,} token（{value / target:.1%}）"
    if target:
        return f"目标 {target:,} token，尚无进度读数"
    if row.get("checkpoint_tokens") is not None:
        return f"检查点 {row['checkpoint_tokens']:,} token"
    return "尚无 token 读数"


def matching_attempt(attempts, claim):
    return next((a for a in attempts if (a.owner["owner"], a.owner["generation"]) ==
                 (claim["owner"], claim["generation"])), None)


def latest_session(run, owner, sessions):
    # A full site query may take longer than a heartbeat lease. Refresh this owner on the mount.
    sample = optional_record(run.results / "sessions" / owner / "status.json")
    beat = optional_record(run.state / "sessions" / (owner + ".json"))
    if beat.get("owner", owner) != owner:
        beat = {}
    return {**sessions.get(owner, {}), "at": None, **sample, "last_heartbeat": beat.get("at"),
            "heartbeat_seq": beat.get("seq") if beat.get("owner") == owner else None}


def claim_activity(attempt, session, receipt, now, *, heartbeat_advanced=False, receipt_advanced=False):
    if attempt is None:
        return "未找到快照中的代次"
    if attempt.status != "claimed":
        return "查询期间该代已裁决 · " + state(attempt.status, attempt.decision.get("reason"))
    if session.get("state") == "stopped":
        return "持有会话已退出"
    if not (heartbeat_advanced or recent(session.get("last_heartbeat"), now)):
        return "缺少近期会话心跳"
    if not receipt:
        return "等待本代队列回执"
    if (receipt.get("key") or receipt.get("job_key")) != attempt.directory.name:
        return "队列回执身份待核对"
    if receipt.get("state") == "running":
        return LIVE if receipt_advanced or recent(receipt.get("at"), now) else "缺少近期执行回执"
    return "最后回执" + state(receipt.get("state"))


def frozen_calibrations(root, run, names, k1):
    bindings = {}
    for name in names:
        match = re.fullmatch(r"seg/([a-f0-9]{64})/s[01]-g\d+r\d+@\d+", name)
        if match:
            bindings[name] = match[1]
    if not bindings:
        return {}
    wanted = set(bindings.values())
    choices = {}
    for model, spec in optional_record(root / RELEASE / "study.json").get("models", {}).items():
        formal, folder = spec["binding"], run.state
        if model == k1.get("model"):
            formal = k1["binding"]
            if k1["enrollment"]["existing_recipe"] is None:
                folder = folder / "k1-005"
        dev = spec.get("development_binding") or formal
        if dev not in wanted:
            continue
        decision = optional_record(folder / "decisions" / (formal + ".json"))
        if ((decision.get("model"), decision.get("model_binding"), decision.get("development_binding")) ==
                (model, formal, dev)):
            choices[dev] = f"正式配方已冻结 {decision['batch']}/{decision['ranks']}，此校准不再派发"
    return {n: choices[b] for n, b in bindings.items() if b in choices}


@dataclass
class ClaimSample:
    attempt: object
    session: dict
    receipt: dict
    at: float
    tokens: Optional[int]
    error: str


def sample_claims(run, claims, sessions, work_dirs, with_progress):
    observations = {}
    for name, row in claims.items():
        error = ""
        try:
            attempt = matching_attempt(run.attempts(name), row)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = f"代次读取不全 · {exc}"
            attempt = None
        session = latest_session(run, row["owner"], sessions)
        receipt = optional_record(attempt.directory / "runq-receipt.json") if attempt else {}
        tokens = None
        if with_progress and attempt and attempt.status == "claimed" and name.startswith("seg/"):
            try:
                work = attempt.work()
                if work.get("kind") == "segment":
                    _, output = work_dirs(attempt, work)
                    progress = optional_record(output / "progress-0.json")
                    if (progress.get("rank") == 0 and progress.get("case") == work["case"]
                            and type(progress.get("tokens")) is int):
                        tokens = progress["tokens"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"  训练进度读取不全  {name} · {exc}")
        observations[name] = ClaimSample(attempt, session, receipt, time.time(), tokens, error)
    return observations


def increased(old, new):
    return all(type(v) in (int, float) and math.isfinite(v) for v in (old, new)) and new > old


def advancing_receipt(old, new):
    # Only the very same Tide generation and holder can corroborate an offset writer clock.
    if not (old.attempt and new.attempt and new.attempt.status == "claimed" and new.receipt.get("state") == "running"):
        return False
    token = new.attempt.directory.name
    return (old.attempt.directory.name == token
            and all((s.receipt.get("key") or s.receipt.get("job_key")) == token for s in (old, new))
            and increased(old.receipt.get("at"), new.receipt.get("at")))


def observed_pair(old, new):
    if old is None and new is None:
        return UNKNOWN
    return f"{old if old is not None else UNKNOWN} → {new if new is not None else UNKNOWN}"


def running(data, args):
    claims = data["claimed"]
    if not claims:
        print("近期执行中 0 项 · 账本认领 0 项。")
        return
    run, work_dirs = checkpoint_reader(args)
    seconds = args.observe
    list_all = args.all_claims or bool(seconds)
    previous = {}
    if seconds:
        previous = sample_claims(run, claims, data["sessions"], work_dirs, True)
        print(f"已读取首轮 {len(claims)} 项认领，{seconds} 秒后复读同一代次。", flush=True)
        time.sleep(seconds)
    observations = sample_claims(run, claims, data["sessions"], work_dirs, bool(seconds))
    activity, evidence = {}, {}
    for name, sample in observations.items():
        beat_tick = receipt_tick = token_tick = False
        if seconds:
            old = previous[name]
            old_seq, seq = old.session["heartbeat_seq"], sample.session["heartbeat_seq"]
            beat_tick = increased(old_seq, seq)
            receipt_tick = advancing_receipt(old, sample)
            receipt_label = "同代执行回执有更新" if receipt_tick else "未见同代执行回执更新"
            progress = observed_pair(old.tokens, sample.tokens)
            token_tick = increased(old.tokens, sample.tokens)
            if token_tick:
                progress += f"（推进 {sample.tokens - old.tokens:,}）"
            evidence[name] = f"心跳序号 {observed_pair(old_seq, seq)} · {receipt_label} · rank 0 进度 token {progress}"
        activity[name] = sample.error or claim_activity(sample.attempt, sample.session, sample.receipt, sample.at,
                                                        heartbeat_advanced=beat_tick, receipt_advanced=receipt_tick)
        if token_tick and activity[name] != LIVE:
            activity[name] = "观察期内训练有进展 · " + activity[name]
    counts_by_state = Counter(activity.values())
    print(f"已核实近期执行中 {counts_by_state[LIVE]} 项 · 账本认领 {len(claims)} 项。")
    other = "、".join(f"{label} {count} 项" for label, count in counts_by_state.items() if label != LIVE)
    if other:
        print(f"其他认领  {other}" + ("" if list_all else "。用 running --all 查看其代次和会话。"))
    if not counts_by_state[LIVE] and not seconds:
        print("本次快照中可核实执行的任务为零。用 running --observe 比较心跳序号及同代回执。")
    rows = sorted((n for n in claims if list_all or activity[n] == LIVE),
                  key=lambda n: (activity[n] != LIVE, claims[n]["owner"], n))
    rows = visible(rows, args.limit)
    labels = task_labels(args.root, rows)
    choices = frozen_calibrations(args.root, run, rows, data.get("k1") or {})
    for name in rows:
        row = claims[name]
        owner = row["owner"]
        sample = observations[name]
        session, receipt, sampled_at = sample.session, sample.receipt, sample.at
        if sample.tokens is not None:
            row = {**row, "observed_tokens": max(row.get("observed_tokens") or 0, sample.tokens)}
        print(f"{activity[name]} · {labels.get(name, '任务')} · 第 {row['generation']} 代 · {token_progress(row)}"
              f"\n  {name}\n  {platform(session, owner)} · 会话 {owner} · 修订 {session.get('program_revision') or UNKNOWN}"
              f" · 心跳 {age(session.get('last_heartbeat'), sampled_at)}"
              f" · 最后队列回执 {state(receipt.get('state'))}（{age(receipt.get('at'), sampled_at)}）")
        if name in evidence:
            print("  " + evidence[name])
        if name in choices:
            print("  " + choices[name])


EXCEPTION = re.compile(r"^(?:\[rank\d+\]:\s*)?(?:[\w.]+(?:Error|Exception)|Exception|KeyboardInterrupt|SystemExit)\b")
DEVICE_OOM = re.compile(r":\s*(?:NPU|HBM) out of memory\b|(?:torch\.npu|torch_npu\.npu)\.OutOfMemoryError\b", re.I)
AMOUNT = r"([\d.]+\s*(?:[KMGT]i?B|bytes?))"


def exception_lines(text):
    return [line.strip() for line in text.splitlines() if EXCEPTION.match(line.strip())]


def oom_text(line):
    fields = []
    for label, pattern in (("本次申请", r"tried to allocate\s+" + AMOUNT),
                           ("当时空闲", AMOUNT + r"\s+free\b"),
                           ("单卡总量", AMOUNT + r"\s+total capacity"),
                           ("已分配", AMOUNT + r"\s+already allocated"),
                           ("分配器已保留", AMOUNT + r"\s+reserved\b")):
        match = re.search(pattern, line, re.I)
        if match:
            fields.append(f"{label} {match[1]}")
    return "NPU 显存分配失败" + (" · " + " · ".join(fields) if fields else " · " + line[:240])


def show_logs(attempt, output):
    gen = attempt.owner["generation"]
    paths = [(int(p.stem.rsplit("-r", 1)[1]), p) for p in output.glob(f"failure-g{gen}-r*.json")
             if p.stem.rsplit("-r", 1)[1].isdigit()]
    paths.extend((int(p.stem[5:]), p) for p in attempt.directory.glob("rank-*.log") if p.stem[5:].isdigit())
    by_rank = {}
    for rank, path in paths:
        try:
            if path.suffix == ".json":
                body = json.loads(path.read_bytes())["trace"]
            else:
                with path.open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 32768))
                    body = stream.read(32768).decode("utf-8", "replace")
            if not isinstance(body, str):
                raise ValueError("异常记录缺少文本调用栈")
            lines = exception_lines(body)
            for line in lines:
                if DEVICE_OOM.search(line):
                    by_rank[rank] = (2, oom_text(line), path)
                    break
            else:
                if lines and by_rank.get(rank, (0,))[0] < 1:
                    extra = next((s.strip() for s in body.splitlines() if "operator" in s.lower()
                                  and "cannot be found" in s.lower()), "")
                    messages = dict.fromkeys(s[:240] for s in (lines[0], extra, lines[-1]) if s)
                    by_rank[rank] = (1, " → ".join(messages), path)
                elif not lines and rank not in by_rank:
                    fatal = next((s.strip() for s in reversed(body.splitlines())
                                  if re.search(r"segmentation fault|fatal error|terminate called|permission denied", s, re.I)), "")
                    if fatal:
                        by_rank[rank] = (0, fatal[:240], path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"  无法读取 {path.name} · {exc}")
    for rank, (priority, msg, path) in sorted(by_rank.items(), key=lambda p: (-p[1][0], p[0])):
        print(f"  rank {rank} {'异常' if priority else '日志提示'}  {msg}  [{path.name}]")
    if any(priority == 2 for priority, _, _ in by_rank.values()):
        print("  本次申请是失败的那次增量。采样峰值只覆盖已观测的占用，分配器已保留的空间包含已分配部分。")
    if not by_rank:
        print("  本代训练异常记录和 rank 日志末尾未找到可识别的异常行。")


def optional_record(path):
    try:
        record = json.loads(path.read_bytes())
        if not isinstance(record, dict):
            raise ValueError("记录应为 JSON 对象")
        return record
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"  读取不全  {path} · {exc}")
        return {}


def rank_readings(receipt, folder):
    placements = receipt.get("placements") or []
    for row in receipt.get("rank_observations") or []:
        rank = row["rank"]
        chip = row.get("physical_chip")
        valid = (isinstance(rank, int) and 0 <= rank < len(placements) and chip is not None
                 and placements[rank].get("physical") == chip
                 and receipt.get("id") is not None and row.get("job") == receipt["id"]
                 and receipt.get("generation") is not None and row.get("generation") == receipt["generation"]
                 and isinstance(row.get("missing_process_samples"), int)
                 and (row.get("samples") or 0) > row["missing_process_samples"])
        peak = row.get("peak_hbm_bytes") if valid else None
        company = "同卡占用未知"
        if valid and row.get("external_seen") is not None and row.get("max_queue_peers") is not None:
            company = "采样时见到同卡进程" if row["external_seen"] or row["max_queue_peers"] else "有效采样中未见同卡进程"
        print(f"  rank {rank} · 物理卡 {chip if chip is not None else UNKNOWN} · 进程显存采样峰值 {gib(peak or None)} · {company}")
    if not receipt.get("rank_observations"):
        print("  进程显存采样峰值 未知（没有 rank 采样）")
    for path in sorted(folder.glob("hbm-rank-*.json")):
        sample = optional_record(path)
        rank, chip = sample.get("rank"), sample.get("physical")
        if (type(rank) is not int or rank < 0 or chip is None or path.name != f"hbm-rank-{rank}.json"
                or placements and (rank >= len(placements) or placements[rank].get("physical") != chip)):
            print(f"  {path.name} 的 rank 或物理卡号无法对应本次尝试")
            continue
        print(f"  rank {rank} · 物理卡 {chip} · 分配器自报峰值  已分配 {size(sample.get('allocated_bytes'))}"
              f" · 已保留 {size(sample.get('reserved_bytes'))}")


def attempt_details(attempt, work_dirs, session=None):
    decision = attempt.decision
    print(f"  第 {attempt.owner['generation']} 代 · {state(attempt.status, decision.get('reason'))} · 会话 {attempt.owner['owner']}")
    if attempt.status == "completed" and attempt.owner["task"].startswith("seg/"):
        endpoint = (decision.get("product") or {}).get("endpoint") or {}
        tokens = endpoint.get("tokens")
        if type(tokens) is int and tokens > 0:
            print(f"  已验收训练终点  {tokens:,} token")
        else:
            print("  完成裁决未记录有效的训练终点 token 数")
    if decision.get("reason"):
        print("  账本原因  " + reason(decision["reason"]))
    if decision.get("capacity_review_count"):
        print(f"  累计容量复核 {decision['capacity_review_count']} 次")
    if decision.get("failures"):
        print(f"  累计普通失败 {decision['failures']} 次")
    recovery = decision.get("recovery") or {}
    point = recovery.get("record") or (recovery.get("observation") or {}).get("checkpoint") or {}
    if point.get("tokens") is not None:
        print(f"  裁决登记的恢复点 {point['tokens']:,} token")
    try:
        work = attempt.work()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        work = {}
        print(f"  任务描述读取失败  {exc}")
    if work:
        memory = work.get("target_memory") or {}
        batch = (memory.get("recipe") or {}).get("batch", work.get("hbm_batch"))
        print(f"  模型 {work.get('model', UNKNOWN)} · 配方 {work.get('case', UNKNOWN)} · {work.get('world', UNKNOWN)} 个 rank"
              + (f" · 全局 batch {batch}" if batch is not None else ""))
        if work.get("backend") == "npu" or work.get("hbm_mib"):
            hw = memory.get("hardware") or {}
            print(f"  每卡预约 {gib(work.get('hbm_mib'), 2**20)} · {state(work.get('chip_mode'))} · "
                  f"卡型 {hw.get('chip_model') or UNKNOWN} · 单卡容量 {gib(hw.get('total_mib'), 2**20)}")
    receipt = optional_record(attempt.directory / "runq-receipt.json")
    now = time.time()
    if session is not None:
        print(f"  执行状态  {claim_activity(attempt, session, receipt, now)} · "
              f"修订 {session.get('program_revision') or UNKNOWN} · 心跳 {age(session.get('last_heartbeat'), now)}")
    if receipt:
        code = f" · 退出码 {receipt['rc']}" if receipt.get("rc") is not None else ""
        print(f"  最后队列回执  {state(receipt.get('state'))} · {age(receipt.get('at'), now)}{code}"
              + (" · " + str(receipt["reason"]) if receipt.get("reason") else ""))
    if (attempt.status in ("blocked", "retry", "fenced", "released") and decision.get("reason") != "formal_recipe_frozen"
            or receipt.get("state") == "failed"):
        _, output = work_dirs(attempt, work)
        show_logs(attempt, output)
    if work.get("backend") == "npu" or receipt.get("backend") == "npu" or receipt.get("rank_observations"):
        rank_readings(receipt, attempt.directory)
    print(f"  现场目录  {attempt.directory}")


def errors(data, args):
    blocked = data["blocked"]
    print(f"当前阻塞 {len(blocked)} 项")
    if blocked:
        run, work_dirs = checkpoint_reader(args)
        for name in visible(sorted(blocked), args.limit):
            print(f"\n{name}")
            try:
                attempts = list(run.attempts(name))
                last = attempts[-1] if attempts else None
                if last and last.status == "blocked" and not (last.record_dir / "retry.json").exists():
                    attempt_details(last, work_dirs)
                else:
                    print("  查询期间该任务状态已变化，可重新查看。")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"  账本摘要  {reason(blocked[name])}\n  现场读取失败  {exc}")
    reviews = sorted(data["models_requiring_review"].items())
    if reviews:
        print(f"\n待复核模型 {len(reviews)} 个")
        for model, detail in visible(reviews, args.limit):
            print(f"  {model} · {detail}")
    exits = sorted(((o, s) for o, s in data["sessions"].items() if failed_session(s)),
                   key=lambda entry: -(entry[1].get("at") or 0))
    if exits:
        print(f"\n会话异常退出记录 {len(exits)} 条（按最近退出排序）")
        for owner, row in visible(exits, args.limit):
            print(f"  {platform(row, owner)} · {owner} · {row['reason']}")


def history(args):
    run, _ = checkpoint_reader(args)
    records, unreadable = [], []
    for attempt in run.attempts(errors=unreadable):
        if attempt.status in ("retry", "released", "blocked", "fenced"):
            try:
                stamp = (attempt.record_dir / "decision.json").stat().st_mtime
            except OSError as exc:
                unreadable.append(dict(record=str(attempt.record_dir), reason=str(exc)))
                continue
            records.append((stamp, attempt.owner, attempt.status, attempt.decision.get("reason")))
    task_count = len({row[1]["task"] for row in records})
    closed = sum(row[3] == "formal_recipe_frozen" for row in records)
    if closed:
        print(f"历次重试、释放、失联与阻塞 {len(records)} 次，涉及 {task_count} 项任务。其中 {closed} 次为选方后正常关闭。")
    else:
        print(f"历史异常与中断 {len(records)} 次，涉及 {task_count} 项任务。当前阻塞用 errors 查看。")
    for stamp, owner, status, detail in visible(sorted(records, key=lambda r: -r[0]), args.limit):
        when = datetime.fromtimestamp(stamp).strftime("%m-%d %H:%M")
        print(f"{when} · 第 {owner['generation']} 代 · 当时{state(status, detail)} · {owner['task']}\n  {reason(detail)}")
    for row in unreadable:
        print(f"读取不全  {row['record']} · {row['reason']}")


def task(data, args):
    info = data["task"]
    name = info["task"]
    dep = info.get("dependency")
    labels = task_labels(args.root, [name, dep])
    run, work_dirs = checkpoint_reader(args)
    choices = frozen_calibrations(args.root, run, [name], data.get("k1") or {})
    print(f"{labels.get(name, info['model'])} · {info['ranks']} 个 rank · 执行站点 {info.get('assigned_site', UNKNOWN)}\n{name}")
    if dep:
        if dep == "cohort/all-formals":
            dep = "本站正式 B 全部封存"
        elif re.fullmatch(r"[a-f0-9]{64}", dep):
            dep = "冻结前置记录 " + dep
        elif dep in labels:
            dep = labels[dep] + " · " + dep
        print("前置条件  " + dep)
    observed = info.get("observed") or {}
    if info.get("claim"):
        print(f"账本认领  第 {info['generation']} 代 · 会话 {info['claim']['owner']} · {token_progress(observed)}")
    elif name in data["blocked"] or info["decision"] in ("completed", "imported"):
        print("当前状态  " + state(info["decision"]))
    elif name in choices:
        print("当前无认领")
    else:
        print(f"当前未认领 · 下一认领代次 {info['generation']}")
    if name in choices:
        print("后续派发  " + choices[name])
    else:
        if info.get("waiting"):
            print("调度记录  " + reason(info["waiting"].get("reason")))
        for owner, wait in sorted(info.get("waits_by_session", {}).items()):
            request = wait.get("request_hbm_mib")
            print(f"  会话 {owner} · {reason(wait.get('reason'))}"
                  + (f" · 每卡预约 {gib(request, 2**20)}" if request is not None else ""))
    attempts = list(run.attempts(name))
    current = matching_attempt(attempts, info["claim"]) if info.get("claim") else None
    queue_key = (info.get("runq") or {}).get("key")
    head = current or next((a for a in attempts if a.directory.name == queue_key), None)
    if head is not None:
        # A K1 private ledger and the original ledger can have independent generation numbers for the same task.
        attempts = [a for a in attempts if a.record_dir.parent == head.record_dir.parent]
    elif len({a.record_dir.parent for a in attempts}) > 1:
        print("主账本与 K1 账本均有此任务，当前回执未指明所属账本。")
        for a in attempts:
            if args.generation is None or a.owner["generation"] == args.generation:
                scope = "主账本" if a.record_dir.parents[2] == run.state else "K1 账本"
                print(f"{scope} · 第 {a.owner['generation']} 代 · {state(a.status, a.decision.get('reason'))} · 会话 {a.owner['owner']}")
                if args.generation is not None:
                    attempt_details(a, work_dirs)
        if args.generation is not None and not any(a.owner["generation"] == args.generation for a in attempts):
            raise ValueError(f"此任务没有第 {args.generation} 代尝试记录")
        return
    if attempts:
        print("历次尝试  " + " → ".join(f"{a.owner['generation']} {state(a.status, a.decision.get('reason'))}" for a in attempts))
    if info.get("claim") and args.generation in (None, info["generation"]):
        if current is None:
            print("执行状态  未找到快照中该会话和代次的认领记录，可重新查询。")
            return
        chosen = current
    elif args.generation is not None:
        chosen = next((a for a in attempts if a.owner["generation"] == args.generation), None)
        if chosen is None:
            raise ValueError(f"此任务没有第 {args.generation} 代尝试记录")
    elif attempts:
        chosen = attempts[-1]
    else:
        print("尚无本站尝试记录。")
        return
    session = latest_session(run, current.owner["owner"], data["sessions"]) if current and chosen is current else None
    attempt_details(chosen, work_dirs, session)


def storage(data):
    labels = {"frozen_inputs": "冻结输入", "run_objects": "已保留检查点对象",
              "attempt_tensors": "工作目录内张量", "attempt_other": "日志及其他工作文件"}
    for key, label in labels.items():
        row = data["storage"][key]
        if key == "frozen_inputs" and not data.get("frozen_inputs_visible"):
            print(f"{label}  目录在此挂载机不可见")
        else:
            print(f"{label}  {row['files']:,} 个文件 · 去重后实际占盘 {size(row['allocated_bytes'])}")
    print("检查点文件系统可用  " + size(data.get("checkpoint_filesystem_available_bytes")))


def endpoint_io(receipt):
    product = receipt["product"]
    if not receipt["task"].startswith("seg/") or not product.get("attempt"):
        return None
    ep, records = product["endpoint"], product["records"]
    tokens = ep["tokens"]
    selected = records[f"selection-{tokens}.json"]
    done = records.get(f"done-{tokens}-0.json") or records["done-0.json"]
    identity = ("plan", "case", "tokens", "steps", "rank", "world", "job", "allocation")
    if (any(done[k] != selected[k] for k in identity) or done["rank"] != 0 or ep["world"] < 1
            or done["tokens"] != tokens or done["world"] != ep["world"]):
        raise ValueError("评估与完成回执不属于同一进程和端点")
    tail = done["elapsed_seconds"] - selected["elapsed_seconds"]
    evaluation = selected["selection"]["seconds"]
    if not all(math.isfinite(x) and x >= 0 for x in (tail, evaluation, selected["at"], done["at"])):
        raise ValueError("端点时间无效")
    # Both clocks above belong to rank 0. Use its training clock for the same
    # reason. A resumed partial window may include time measured by a predecessor.
    timing = done.get("efs_timing") or {}
    train = None
    if (timing.get("begin") == tokens - 131072 and timing.get("end") == timing.get("measured_to") == tokens
            and done.get("executed_train_tokens", 0) >= 131072
            and math.isfinite(timing["seconds"]) and timing["seconds"] > 0):
        train = timing["seconds"]
    return dict(at=done["at"], start=selected["at"], tail=tail, evaluation=evaluation, train=train,
                measured=train is not None, world=ep["world"], model=ep["model"], case=ep["case"],
                attempt=product["attempt"], parts=ep.get("checkpoints") or [])


def prior_window_seconds(checkpoints, receipt):
    """Estimate the same 128 Ki-token interval for endpoints without a training clock."""
    product = receipt["product"]
    ep, attempt = product["endpoint"], product["attempt"]
    tokens, case = ep["tokens"], ep["case"]
    _, binding, suffix = receipt["task"].split("/")
    if (not re.fullmatch(r"[a-f0-9]{64}", binding) or suffix != f"{case}@{tokens}"
            or not re.fullmatch(r"[A-Za-z0-9_-]+", case)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", attempt) or attempt in (".", "..")):
        return None
    directory = Path(attempt, "models", binding, "out", case)
    try:
        previous = json.loads((checkpoints / "attempts" / directory / "resume-previous.json").read_bytes())
    except FileNotFoundError:
        return None
    rank = previous["ranks"][0]
    generation = receipt["generation"]
    # A restored/parent receipt may have the same token count and generation on
    # another job. Only this worker's own rolling file shares the elapsed clock.
    rank_file = directory / "checkpoints" / f"g{generation}-t{tokens-131072}-r0.pt"
    selected = product["records"][f"selection-{tokens}.json"]
    if (previous["tokens"] != tokens - 131072 or previous["plan"] != selected["plan"]
            or previous["case"] != case or rank["generation"] != generation
            or Path(rank["path"]).parts[-len(rank_file.parts):] != rank_file.parts):
        return None
    elapsed = selected["elapsed_seconds"] - previous["elapsed_seconds"] - selected["selection"]["seconds"]
    return elapsed if math.isfinite(elapsed) and elapsed > 0 else None


def io_window(label, rows):
    if not rows:
        print(f"{label}  没有可用的本站已验收训练端点，无法判断这一时段。")
        return
    tails = sorted(r["tail"] for r in rows)
    print(f"{label}  {len(rows)} 个训练端点 · 评估后收尾中位 {median(tails):.2f} 秒"
          f" · P90 {tails[math.ceil(0.9 * len(tails)) - 1]:.2f} 秒")
    comparable = [r for r in rows if r["train"] is not None]
    if not comparable:
        print("  本次尝试可核对完整 131,072 token 训练窗的端点为 0，阶段占比未知。")
        return
    train, evaluation, tail = (sum(r[key] * r["world"] for r in comparable)
                               for key in ("train", "evaluation", "tail"))
    total = train + evaluation + tail
    measured = sum(r["measured"] for r in comparable)
    print(f"  可算占比 {len(comparable)} 组（训练段直接计时 {measured}，由相邻保存点估算 {len(comparable)-measured}）"
          f" · 最后 131,072 token、终点评估和一次收尾，按 rank·秒合计"
          f" · 训练 {100*train/total:.1f}% · 评估 {100*evaluation/total:.1f}%"
          f" · 检查点收尾 {100*tail/total:.1f}%")


def checkpoint_io(args):
    run, _ = checkpoint_reader(args)
    now = time.time()
    span = 60 * args.minutes
    earliest = now - 2 * span
    rows = {}
    errors = 0
    first_error = ""
    for folder in (run.results / "accepted", run.results / "k1-005" / "accepted"):
        try:
            entries = os.scandir(folder)
        except FileNotFoundError:
            continue
        with entries:
            for entry in entries:
                if not entry.name.endswith(".json"):
                    continue
                try:
                    if entry.stat().st_mtime < earliest:
                        continue
                    receipt = json.loads(Path(entry.path).read_bytes())
                    row = endpoint_io(receipt)
                    if row and earliest <= row["at"] <= now:
                        rows[row["attempt"]] = row
                        if row["train"] is None:
                            row["train"] = prior_window_seconds(run.cp, receipt)
                except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
                    errors += 1
                    if not first_error:
                        first_error = f"{entry.path} · {exc}"
    current = [r for r in rows.values() if r["at"] >= now - span]
    earlier = [r for r in rows.values() if r["at"] < now - span]
    io_window(f"最近 {args.minutes} 分钟", current)
    io_window(f"此前 {args.minutes} 分钟", earlier)
    if errors:
        print(f"回执或相邻保存点读取、匹配异常 {errors} 处 · 首例 {first_error}")
    detail = sorted(current, key=lambda r: r["tail"], reverse=True)
    for row in visible(detail, args.limit):
        start, end = (datetime.fromtimestamp(row[k]).strftime("%H:%M:%S") for k in ("start", "at"))
        train = "未知" if row["train"] is None else f"{row['train']:.1f} 秒"
        digests = [p.get("sha256") for p in row["parts"] if isinstance(p, dict)]
        group_bytes = None
        if len(digests) == row["world"] and all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in digests):
            try:
                group_bytes = sum((run.cp / "objects" / h).stat().st_size for h in digests)
            except OSError:
                pass  # The timing receipts also work on mounts without the tensor files.
        print(f"  {start}–{end} · 收尾 {row['tail']:.2f} 秒 · 训练窗 {train} · 评估 {row['evaluation']:.1f} 秒"
              f" · {row['world']} rank · 整组 {size(group_bytes)} · {row['model']} {row['case']}")
    print("训练及评估含数据准备、设备计算和同步。收尾含快照、写入、读回校验和等待其他 rank。")
    print("采样只含已验收端点；运行中的滚动保存和控制器后续固定对象的耗时缺少独立计时。")


def mount_path(value):
    return Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value))


def nfs_snapshot(path):
    # Match the visible VFS mount, including bind mounts, before reading its
    # counters; a parent NFS mount may be overlaid by an unrelated filesystem.
    dev = path.stat().st_dev
    device = f"{os.major(dev)}:{os.minor(dev)}"
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        mount = mount_path(fields[4])
        if fields[2] == device and (mount == path or mount in path.parents):
            matches.append((len(mount.parts), int(fields[0]), mount, right.split()[0]))
    if not matches:
        raise ValueError(f"本机找不到 {path} 的挂载信息")
    _, mount_id, mount, fs = max(matches)
    if fs not in ("nfs", "nfs4"):
        raise ValueError(f"{mount} 在当前实例显示为 {fs}，请在能看到 NFS 挂载的训练节点采样，或查看整卷监控")
    active = False
    counters = {}
    for line in Path("/proc/self/mountstats").read_text().splitlines():
        if line.startswith("device "):
            if active:
                break
            match = re.search(r" mounted on (.+) with fstype (nfs4?)(?:\s|$)", line)
            active = bool(match and mount_path(match[1]) == mount)
        elif active:
            key, _, value = line.strip().partition(":")
            if key in ("bytes", "READ", "WRITE", "COMMIT"):
                counters[key] = tuple(map(int, value.split()))
    if (len(counters.get("bytes", ())) < 6
            or any(len(counters.get(op, ())) < 8 for op in ("READ", "WRITE"))):
        raise ValueError(f"当前命名空间未提供 {mount} 的完整 NFS 计数器；可在训练宿主机或整卷监控查看")
    return mount_id, mount, counters


def client_io(path, interval=5, count=12):
    path = path.resolve(strict=True)
    mount_id, mount, old = nfs_snapshot(path)
    last = time.monotonic()
    print(f"{os.uname().nodename} · {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z} · 挂载 {mount}"
          f" · 每 {interval} 秒采样一次，共 {count} 次")
    print("时间      RPC       MiB/s     RPC/s     排队ms      RTTms     总耗时ms", flush=True)
    for _ in range(count):
        time.sleep(interval)
        new_id, _, new = nfs_snapshot(path)
        tick = time.monotonic()
        seconds = tick - last
        if (new_id != mount_id or new.keys() != old.keys()
                or any(n < o for key in new for n, o in zip(new[key], old[key]))):
            print("本次挂载或计数器已重置，跳过这一段。", flush=True)
        else:
            stamp = datetime.now().strftime("%H:%M:%S")
            for op, byte_field in (("READ", 4), ("WRITE", 5), ("COMMIT", None)):
                if len(new.get(op, ())) < 8:
                    continue
                calls = new[op][0] - old[op][0]
                rate = "—" if byte_field is None else f"{(new['bytes'][byte_field]-old['bytes'][byte_field])/seconds/2**20:.2f}"
                means = [f"{(new[op][k]-old[op][k])/calls:.2f}" if calls else "—" for k in (5, 6, 7)]
                print(f"{stamp}  {op:<6} {rate:>8} {calls/seconds:9.1f} "
                      + " ".join(f"{v:>10}" for v in means), flush=True)
        mount_id, old, last = new_id, new, tick


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(f"  {v:<10} {s}" for v, s in VIEWS.items()), allow_abbrev=False)
    parser.add_argument("view", nargs="?", choices=VIEWS, default="overview", metavar="视图")
    parser.add_argument("task_id", nargs="?", metavar="任务ID", help="从 errors、running 或 history 复制")
    parser.add_argument("--root", type=Path, help="含顶层 job.py、runs、releases 的 EFS 根目录")
    for opt, label in (("run", "运行"), ("state", "状态"), ("checkpoint", "检查点"), ("results", "结果"), ("object", "冻结对象")):
        parser.add_argument(f"--{opt}-dir", type=Path, help=f"自定义{label}目录")
    parser.add_argument("--generation", type=int, help="task 查看指定代次，默认最近一次")
    parser.add_argument("--all", action="store_true", dest="all_claims", help="running 列出全部账本认领及其执行证据")
    parser.add_argument("--observe", type=int, nargs="?", const=30, metavar="秒",
                        help="running 间隔指定秒数复读同一批认领一次，默认 30 秒，显示全部认领")
    parser.add_argument("--limit", type=int, help="列表最多显示多少项，0 表示全部。errors 默认 10，history 默认 20，io 默认 5")
    parser.add_argument("--minutes", type=int, help="io 对照最近和此前两个等长时段，每段默认 30 分钟")
    parser.add_argument("--client", action="store_true", help="io 在当前训练实例采样检查点挂载的 NFS 计数器，约 1 分钟后退出")
    args = parser.parse_args(argv)
    if args.all_claims and args.view != "running":
        parser.error("--all 仅用于 running")
    if args.observe is not None and (args.view != "running" or args.observe < 1):
        parser.error("--observe 仅用于 running，观察间隔须为正整数秒")
    if (args.view == "task") != bool(args.task_id):
        parser.error("查看单项请用 task 任务ID")
    if args.generation is not None and (args.view != "task" or args.generation < 1):
        parser.error("--generation 仅用于 task，代次从 1 开始")
    if args.client and args.view != "io":
        parser.error("--client 仅用于 io")
    if args.minutes is not None and (args.minutes <= 0 or args.view != "io" or args.client):
        parser.error("--minutes 用于挂卷机 io 回执视图，需要正整数")
    if args.limit is not None and (args.limit < 0 or args.client or args.view not in ("jobs", "running", "errors", "history", "io")):
        parser.error("--limit 用于 jobs、running、errors、history 和 io 回执列表，需要非负整数")
    if args.limit is None:
        args.limit = {"errors": 10, "history": 20, "io": 5}.get(args.view, 0)
    if args.minutes is None:
        args.minutes = 30
    if args.root is None:
        if args.run_dir:
            args.root = args.run_dir.resolve().parent.parent
        else:
            candidates = (Path(__file__).resolve().parent, Path.cwd(), FIELD_ROOT)
            args.root = next((p for p in candidates if (p / "job.py").is_file() and (p / RUN / "manifest.json").is_file()), FIELD_ROOT)
    args.root = args.root.resolve()
    args.run_dir = (args.run_dir or args.root / RUN).resolve()
    if args.client:
        client_io(args.checkpoint_dir or args.run_dir / "checkpoints")
        return
    if not (args.root / "job.py").is_file() or not (args.run_dir / "manifest.json").is_file():
        parser.error(f"找不到顶层 job.py 或运行清单，请用 --root 指定已挂载的 Tide 根目录（当前 {args.root}）")
    if args.run_dir.parent.parent != args.root:
        parser.error("--run-dir 与 --root 必须属于同一个 Tide 根目录")
    print("挂卷机查询时间", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"), flush=True)
    if args.view == "io":
        checkpoint_io(args)
    elif args.view == "storage":
        storage(query(args, "--checkpoints", "usage"))
    elif args.view == "history":
        history(args)
    else:
        flags = ["--task=" + args.task_id] if args.task_id else []
        data = query(args, "--status", *flags)
        if args.view == "overview":
            overview(data)
        elif args.view == "jobs":
            jobs(data, args.limit)
        elif args.view == "running":
            running(data, args)
        elif args.view == "errors":
            errors(data, args)
        else:
            task(data, args)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"查询失败 · {error}")
