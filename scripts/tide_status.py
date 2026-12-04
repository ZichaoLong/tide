#!/usr/bin/env python3
"""在挂卷机上阅读 Tide R3 的任务、会话和故障记录。仅需 Python 标准库。"""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time


FIELD_ROOT = Path("/efs-mi-east4-4/l00580095/tide")
RUN = Path("runs/r3-ab-v6")
RELEASE = Path("releases/r3-efs-v6")
UNKNOWN = "未知"
VIEWS = {
    "overview": "全局进度、可接单资源、就绪任务和等待原因（默认）",
    "jobs": "各作业会话的心跳、卡数、认领数和最近一次显存余量",
    "running": "逐项查看在途认领、所属作业和已记录的 token 进度",
    "errors": "当前阻塞任务的原因和 rank 证据，另列模型复核及异常退出的会话",
    "history": "历次重试、释放、失联接管和阻塞，按裁决时间从新到旧",
    "task": "指定任务 ID，查看依赖、进度、历次尝试和选定代次的现场",
    "storage": "扫描共享卷，统计冻结输入、检查点与运行文件占用",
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


def state(value):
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
    if stamp is None:
        return UNKNOWN
    seconds = round(now - stamp)
    if seconds < 0:
        return f"比本机快 {-seconds} 秒"
    return f"{seconds} 秒前" if seconds < 120 else f"{seconds // 60} 分钟前"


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
    # The frozen v6 reader validates mount identity, attempt owners and retry permits.
    # Load it only for the views that need individual generations.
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
    print(f"可接单实例（近期上报）  {counts(cap.get('observed_instances_by_healthy_chips'), '个')} · "
          f"共 {cap.get('total_observed_healthy_chips', UNKNOWN)} 张健康卡 · "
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
    if row.get("drain_requested"):
        return "已请求排空"
    if row.get("state") != "running" or row.get("at") is None or row.get("last_heartbeat") is None:
        return "待上报"
    # R3 v6 uses a 120-second lease for both the sample and the heartbeat.
    if any(abs(now - row[key]) > 120 for key in ("at", "last_heartbeat")):
        return "读数过期"
    return "近期在线"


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


def running(data, args):
    print(f"账本在途认领 {len(data['claimed'])} 项，含正在准备和排队的任务。")
    rows = visible(sorted(data["claimed"].items(), key=lambda p: (p[1]["owner"], p[0])), args.limit)
    labels = task_labels(args.root, (name for name, _ in rows))
    for name, row in rows:
        owner = row["owner"]
        session = data["sessions"].get(owner, {})
        print(f"{labels.get(name, '任务')} · 第 {row['generation']} 代 · {platform(session, owner)} · {token_progress(row)}"
              f"\n  {name}")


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


def attempt_details(attempt, work_dirs):
    decision = attempt.decision
    print(f"  第 {attempt.owner['generation']} 代 · {state(attempt.status)} · 会话 {attempt.owner['owner']}")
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
    if receipt:
        code = f" · 退出码 {receipt['rc']}" if receipt.get("rc") is not None else ""
        print(f"  队列 {state(receipt.get('state'))}{code}" + (" · " + str(receipt["reason"]) if receipt.get("reason") else ""))
    if attempt.status in ("blocked", "retry", "fenced", "released") or receipt.get("state") == "failed":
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
    print(f"历史异常与中断 {len(records)} 次，涉及 {task_count} 项任务。当前阻塞用 errors 查看。")
    for stamp, owner, status, detail in visible(sorted(records, key=lambda r: -r[0]), args.limit):
        when = datetime.fromtimestamp(stamp).strftime("%m-%d %H:%M")
        print(f"{when} · 第 {owner['generation']} 代 · 当时{state(status)} · {owner['task']}\n  {reason(detail)}")
    for row in unreadable:
        print(f"读取不全  {row['record']} · {row['reason']}")


def task(data, args):
    info = data["task"]
    name = info["task"]
    dep = info.get("dependency")
    labels = task_labels(args.root, [name, dep])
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
        print(f"当前第 {info['generation']} 代已认领 · {token_progress(observed)}")
    elif name in data["blocked"] or info["decision"] in ("completed", "imported"):
        print("当前状态  " + state(info["decision"]))
    else:
        print(f"当前未认领 · 下一认领代次 {info['generation']}")
    if info.get("waiting"):
        print("调度记录  " + reason(info["waiting"].get("reason")))
    for owner, wait in sorted(info.get("waits_by_session", {}).items()):
        request = wait.get("request_hbm_mib")
        print(f"  会话 {owner} · {reason(wait.get('reason'))}"
              + (f" · 每卡预约 {gib(request, 2**20)}" if request is not None else ""))
    run, work_dirs = checkpoint_reader(args)
    attempts = list(run.attempts(name))
    if attempts:
        print("历次尝试  " + " → ".join(f"{a.owner['generation']} {state(a.status)}" for a in attempts))
    if args.generation is not None:
        chosen = next((a for a in attempts if a.owner["generation"] == args.generation), None)
        if chosen is None:
            raise ValueError(f"此任务没有第 {args.generation} 代尝试记录")
    elif attempts:
        chosen = attempts[-1]
    else:
        print("尚无本站尝试记录。")
        return
    attempt_details(chosen, work_dirs)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(f"  {v:<10} {s}" for v, s in VIEWS.items()), allow_abbrev=False)
    parser.add_argument("view", nargs="?", choices=VIEWS, default="overview", metavar="视图")
    parser.add_argument("task_id", nargs="?", metavar="任务ID", help="从 errors、running 或 history 复制")
    parser.add_argument("--root", type=Path, help="含顶层 job.py、runs、releases 的 EFS 根目录")
    for opt, label in (("run", "运行"), ("state", "状态"), ("checkpoint", "检查点"), ("results", "结果"), ("object", "冻结对象")):
        parser.add_argument(f"--{opt}-dir", type=Path, help=f"自定义{label}目录")
    parser.add_argument("--generation", type=int, help="task 查看指定代次，默认最近一次")
    parser.add_argument("--limit", type=int, help="列表最多显示多少项，0 表示全部。errors 默认 10，history 默认 20")
    args = parser.parse_args(argv)
    if (args.view == "task") != bool(args.task_id):
        parser.error("查看单项请用 task 任务ID")
    if args.generation is not None and (args.view != "task" or args.generation < 1):
        parser.error("--generation 仅用于 task，代次从 1 开始")
    if args.limit is not None and (args.limit < 0 or args.view not in ("jobs", "running", "errors", "history")):
        parser.error("--limit 用于 jobs、running、errors、history，需要非负整数")
    if args.limit is None:
        args.limit = {"errors": 10, "history": 20}.get(args.view, 0)
    if args.root is None:
        if args.run_dir:
            args.root = args.run_dir.resolve().parent.parent
        else:
            candidates = (Path(__file__).resolve().parent, Path.cwd(), FIELD_ROOT)
            args.root = next((p for p in candidates if (p / "job.py").is_file() and (p / RUN / "manifest.json").is_file()), FIELD_ROOT)
    args.root = args.root.resolve()
    args.run_dir = (args.run_dir or args.root / RUN).resolve()
    if not (args.root / "job.py").is_file() or not (args.run_dir / "manifest.json").is_file():
        parser.error(f"找不到顶层 job.py 或运行清单，请用 --root 指定已挂载的 Tide 根目录（当前 {args.root}）")
    if args.run_dir.parent.parent != args.root:
        parser.error("--run-dir 与 --root 必须属于同一个 Tide 根目录")
    print("挂卷机查询时间", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"), flush=True)
    if args.view == "storage":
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
