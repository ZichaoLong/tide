#!/usr/bin/env python3
"""在挂载机按失败原因查看、整组重派本次观察到的阻塞代次。"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys


LABELS = {
    "capacity_exhausted": "当前硬件的显存回退档或重试预算用尽，需先核实卡型和执行方案",
    "coordinator_start_timeout": "开工前退回，等待协调器或认领失效",
    "barrier_or_claim_expired": "整组就绪或认领过期",
    "dependency_failed": "前置任务阻塞",
    "CHECKPOINT": "检查点校验失败",
    "OOM": "内存分配失败", "NUMERIC": "数值异常", "OPERATOR": "算子加载失败",
    "PERMISSION": "权限错误", "DEVICE": "设备发现失败", "RESULT": "结果验收失败",
    "DIAGNOSTIC": "诊断入场失败", "PROBE": "诊断运行已结束",
    "unknown": "缺少具体原因，组内可能有不同故障", "rank_started": "同代已有 rank 开工记录",
    "OOM-008": "008 覆盖的旧版前向显存分配失败",
}

# Exact exploration tasks in the frozen 706-model input table. Never match a
# prefix, a later stage, or an arbitrary task reporting the same operator.
TILED_TASKS = frozenset("exploration24-" + suffix for suffix in (
    "080fb56268e991c80c4a3a", "3b3e1249eacff3c5db3bd2", "a2c6b7d365d3a25c262675", "674bad027c0733fa803075",
    "e7755ce76ea18d70790360", "77782674d544a28489c4cc", "ec0b7ef2fb3526d898d447", "2614324b85220376b9392d",
))


def tiled_failure(task, records, facts):
    if task not in TILED_TASKS or "OOM" not in facts or set(facts) - {"OOM", "unknown"}:
        return False
    # Peers may exit after the first rank fails. Every documented OOM must
    # match the old code and the observed forward traceback.
    ooms = [r for r in records if r["category"] == "OOM"]
    return bool(ooms) and all(
        type(r.get("revision")) is int and 1 <= r["revision"] < 8 and r.get("phase") == "forward"
        and re.search(r"\bscaled_arithmetic\.py:(?:67|69)\b", str(r.get("fact", "")))
        for r in ooms)


@dataclass(frozen=True)
class Candidate:
    task: str
    generation: int
    revision: int
    reason: str
    evidence: str


def directory_names(path):
    try:
        return set(os.listdir(path))
    except FileNotFoundError:
        return set()


def rank_evidence(state, area, names, digest, task, generation):
    from rank import read

    archive = state / "errors" / digest
    archived = directory_names(archive)
    paths = {int(m[1]): archive / n for n in archived
             if (m := re.fullmatch(rf"{generation}-r(\d+)\.json", n))}
    paths.update({int(m[1]): area / n for n in names if (m := re.fullmatch(r"error-r(\d+)\.json", n))})
    sources = sorted(paths.items())
    if f"{generation}.json" in archived:
        sources.append((None, archive / f"{generation}.json"))
    facts, documented, records = {}, set(), []
    for rank, path in sources:
        record = read(path)
        if (not isinstance(record, dict) or record.get("task") != task or record.get("generation") != generation
                or type(record.get("rank")) is not int or (rank is not None and record["rank"] != rank)):
            raise ValueError(f"{path.name} 与任务代次不符")
        category = record["category"]
        if not isinstance(category, str) or not re.fullmatch(r"[A-Z][A-Z_0-9]*", category):
            raise ValueError(f"{path.name} 缺少有效错误类别")
        documented.add(record["rank"])
        records.append(record)
        facts.setdefault("unknown" if category == "EXIT" else category, str(record.get("fact") or category))
    return facts, documented, records


def diagnose(state, attempts, row, *, tiled=False):
    from rank import classify, key, read

    task, generation = row["task"], row["generation"]
    ledger = str(row.get("reason") or "")
    if ledger == "capacity_exhausted":
        return ledger, LABELS[ledger]
    if ledger == "dependency_failed" or ledger.startswith("checkpoint verification:"):
        return ("dependency_failed" if ledger == "dependency_failed" else "CHECKPOINT"), ledger

    digest = key(task)
    area = attempts / digest / str(generation)
    names = directory_names(area)
    facts, documented, records = rank_evidence(state, area, names, digest, task, generation)
    if "prelaunch-return.json" in names:
        marker = read(area / "prelaunch-return.json")
        code = marker["reason"]
        if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", code):
            raise ValueError("开工前退回记录缺少有效原因")
        facts[code] = code

    # Old attempts may only have a node exit and the corresponding raw rank log.
    reported = [ledger]
    failed_ranks = set()
    nodes = []
    for n in sorted(names):
        node = re.fullmatch(r"node-(\d+)\.json", n)
        if node:
            part = int(node[1])
            nodes.append(part)
            receipt = read(area / n)
            why = str(receipt.get("reason") or "")
            reported.append(why)
            match = re.search(r"\brank (\d+) exited\b", why)
            if match:
                # Node receipts use local rank numbers. Attempt files use global numbers.
                spec = receipt.get("request", {})
                width = spec.get("chips") or (1 if spec.get("allowed") == ["cpu"] else None)
                if part == 0 or width:
                    failed_ranks.add(part * (width or 1) + int(match[1]))
    if not failed_ranks and all(part == 0 for part in nodes):
        match = re.search(r"\brank (\d+) exited\b", ledger)
        if match:
            failed_ranks.add(int(match[1]))
    for n in names:
        app = re.fullmatch(r"application-r(\d+)\.json", n)
        if app and int(app[1]) not in documented | failed_ranks:
            receipt = read(area / n)
            if (receipt.get("task"), receipt.get("generation"), receipt.get("rank")) != (
                task, generation, int(app[1])
            ):
                raise ValueError(f"{n} 与任务代次不符")
            if receipt.get("rc"):
                failed_ranks.add(int(app[1]))
    for rank in sorted(failed_ranks - documented):
        name = f"rank-{rank}.log"
        if name in names:
            with (area / name).open("rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                category, _, detail = classify(f.read().decode(errors="replace"))
            facts.setdefault("unknown" if category == "EXIT" else category, detail)

    # A peer can return at the gate after another rank already entered the application.
    if "prelaunch-return.json" in names and not documented and len(facts) == 1:
        if any(re.fullmatch(r"application-r\d+\.json|rank-\d+\.log", n) for n in names) or (
            "started" in names and directory_names(area / "started")
        ):
            facts["rank_started"] = "同代已有 rank 开工记录"
    for reason in filter(None, reported):
        category, _, detail = classify(reason)
        if category != "EXIT":
            facts.setdefault(category, detail)
        elif re.fullmatch(r"[a-z][a-z0-9_]*", reason) and reason not in {
            "rank_failure", "group_failed", "failed", "coordinator_start_timeout", "barrier_or_claim_expired"
        }:
            facts["ledger/" + reason] = reason
    if not facts:
        facts["unknown"] = next((r for r in reported if r), "缺少具体失败回执")
    code = "OOM-008" if tiled and tiled_failure(task, records, facts) else "+".join(sorted(facts))
    return code, " / ".join(" ".join(facts[k].split())[:120] for k in sorted(facts))


def blocked_candidates(state, attempts, *, tiled=False):
    from rank import read
    from runqlib import work_view

    meta = read(state / "view/batch.json")
    if not meta:
        raise ValueError("尚无本批任务视图")

    def shard_keys(number):
        shard = state / "view" / f"s{number}"
        names = set(read(shard / "blocked.json", []))
        intent = work_view.committed_intent(state, shard)
        if intent:
            row = intent["row"]
            if row["state"] == "blocked":
                names.add(row["task"])
            else:
                names.discard(row["task"])
        return names

    def inspect(task):
        try:
            row = work_view.task(state, task)
            if row["state"] != "blocked":
                return None, None
            reason, detail = diagnose(state, attempts, row, tiled=tiled)
            return Candidate(task, row["generation"], row["revision"], reason, detail), None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return None, (task, str(error))

    # Read each full blocked index once. Removing entries from page 0 cannot shift page 1 past us.
    with ThreadPoolExecutor(max_workers=4) as readers:
        keys = set().union(*readers.map(shard_keys, range(meta["shards"])))
        rows = list(readers.map(inspect, sorted(keys)))
    return [c for c, _ in rows if c], [e for _, e in rows if e]


def retry_one(journal, task, generation, program, *, tiled=False):
    labels = {"release_picker": "1"} if journal.raw.get("rolling") else {"program": {"min": program["revision"]}}
    if journal.raw.get("rolling"):
        labels = dict(journal.get(task).get("required_labels", {}), **labels)
    if tiled:
        labels["reception_tiles"] = "1"
    return journal.retry(task, generation, labels)


def apply_candidates(state, attempts, program, batch_id, selected):
    from runqlib.work_authority import operator_turn
    from runqlib.work_ledger import Journal
    from runqlib import work_view

    journal = Journal(state)
    if journal.identity != batch_id:
        raise ValueError("本批账本已更换，请重新查看原因")
    result = {"retried": [], "skipped": [], "failed": []}
    for item in selected:
        which = dict(task=item.task, generation=item.generation)
        try:
            row = work_view.task(state, item.task)
            if (row["state"], row["generation"], row["revision"]) != ("blocked", item.generation, item.revision):
                result["skipped"].append(dict(which, detail="状态或代次已变化"))
                continue
            tiled = item.reason == "OOM-008"
            reason, _ = diagnose(state, attempts, row, tiled=tiled)
            if reason != item.reason:
                result["skipped"].append(dict(which, detail="当前原因 " + reason))
                continue
            # The slow evidence reads and human confirmation take no coordinator turn.
            with operator_turn(state) if program.get("coordination") == "mount" else nullcontext():
                head = journal.get(item.task)
                if (head["state"], head["generation"], head["revision"]) != ("blocked", item.generation, item.revision):
                    result["skipped"].append(dict(which, detail="状态或代次已变化"))
                    continue
                try:
                    retry_one(journal, item.task, item.generation, program, tiled=tiled)
                except ValueError:
                    if journal.get(item.task)["revision"] != item.revision:
                        result["skipped"].append(dict(which, detail="状态或代次已变化"))
                        continue
                    raise
            result["retried"].append(which)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            result["failed"].append(dict(which, detail=str(error)))
    return result


def run(state, attempts, program, *, list_only=False, reason=None, yes=False, as_json=False):
    from rank import read
    from task_codes import short_code

    if yes and (not reason or list_only):
        raise ValueError("--yes 需要明确指定一种 --reason")
    if list_only and reason:
        raise ValueError("查看全部原因或选择一种原因重派")
    batch = read(state / "batch-id.json")
    if not batch:
        raise ValueError("找不到已初始化的本批账本")
    if not as_json:
        print("正在读取当前阻塞代次的回执…", flush=True)
    tiled = reason == "OOM-008"
    if tiled and (program.get("batch") != "tide-r4-f0589ec0de92" or program["revision"] < 8):
        raise ValueError("OOM-008 需要本批 008 或更新的累计版")
    candidates, errors = blocked_candidates(state, attempts, tiled=tiled)
    groups = defaultdict(list)
    for item in candidates:
        groups[item.reason].append(item)
    codes = sorted(groups, key=lambda k: (-len(groups[k]), k))
    if as_json and not yes:
        print(json.dumps(dict(batch=batch["id"], groups={k: [vars(c) for c in groups[k]] for k in codes
                                                        if reason is None or k == reason},
                              read_errors=errors), ensure_ascii=False))
        return int(bool(errors))
    if not as_json:
        print(f"当前阻塞快照 {len(candidates)} 项已归类，取证失败 {len(errors)} 项")
        for i, code in enumerate(codes, 1):
            first = groups[code][0]
            label = "、".join(LABELS.get(k, k) for k in code.split("+"))
            print(f"{i:>2}. {code}  {len(groups[code])} 项  {label}  例 {short_code(first.task)} g{first.generation} {first.evidence}")
        for task, error in errors:
            print(f"取证失败 {short_code(task)} {error}", file=sys.stderr)
    if list_only or (not codes and not as_json):
        return int(bool(errors))
    if reason is None:
        try:
            choice = input("重派哪组？输入编号，直接回车退出 > ").strip()
        except EOFError:
            choice = ""
        if not choice:
            return int(bool(errors))
        if not choice.isascii() or not choice.isdigit() or not 1 <= int(choice) <= len(codes):
            raise ValueError("无此组编号")
        reason = codes[int(choice) - 1]
    selected = groups.get(reason, [])
    if selected and not as_json:
        print(f"本次选中 {reason} 共 {len(selected)} 项")
        print("  ".join(f"{short_code(c.task)} g{c.generation}" for c in selected), flush=True)
    if selected and not yes:
        try:
            answer = input("重派以上代次？[y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"y", "yes"}:
            print("已取消")
            return int(bool(errors))
    result = apply_candidates(state, attempts, program, batch["id"], selected) if selected else {
        "retried": [], "skipped": [], "failed": []}
    if as_json:
        print(json.dumps(dict(reason=reason, read_errors=errors, **result), ensure_ascii=False))
    else:
        for name, title in (("skipped", "跳过"), ("failed", "操作失败")):
            for row in result[name]:
                print(f"{title} {short_code(row['task'])} g{row['generation']} {row['detail']}")
        print(f"{reason}  已重派 {len(result['retried'])}  已变化跳过 {len(result['skipped'])}  操作失败 {len(result['failed'])}")
    return int(bool(errors or result["failed"]))


def repair_reception(journal, task, generation, program):
    """One explicit, generation-fenced retry for a previously rectangular R5 receiver."""
    from rank import read
    from site_versions import versions

    status = versions(program, journal.path).get("coordinator", {})
    if (program.get("batch") != "tide-r5-b5f3c2163a99" or program["revision"] < 21 or
            journal.raw["id"] != program["batch"] or
            status.get("match") != "current" or status.get("age_s") is None or status["age_s"] > 300):
        raise ValueError("需先启动新版协调器并确认 version 心跳")
    head = journal.get(task)
    g = head["generation"]
    if (head["state"] != "blocked" or head.get("reason") != "capacity_exhausted"
            or generation is not None and generation != g):
        raise ValueError("该项已不在指定显存阻塞代次，未重派")
    desc = journal.config["tasks"][task]
    meta = desc["metadata"]["r4"]
    case = meta["case"]
    events = head.get("capacity_failures") or []
    if (not events or events[-1]["generation"] != g or events[-1]["kind"] not in ("oom", "unobserved_oom")
            or events[-1]["variant"] != head.get("variant") or meta["stage"] != "exploration24"
            or case.get("study") != "R5" or case.get("mode") != "train" or case["id"] != task
            or not re.fullmatch(r"E-d(128|256)-n(32|64)-two-(timed|settle)", case["model_id"])):
        raise ValueError("该项不符合 021 接收分组修复范围")
    # Read the actual pinned program receipt. An old instance can launch new code.
    receipt = read(journal.attempt(head) / "application-r0.json", {})
    if (receipt.get("diagnostic") or receipt.get("task") != task or receipt.get("generation") != g
            or receipt.get("variant") != head["variant"] or receipt.get("rank") != 0
            or receipt.get("revision") not in (17,18,19,20)
            or receipt.get("source_sha256") != "e022c5db4c18893917e1d1bcdbe8fc4ca0847a6b119ce6b8fa710ccbd2405bf9"):
        raise ValueError("缺旧训练程序开工证据或已用新版，请查看 task，未重复重派")
    top = max(v["memory_level"] for v in desc["variants"])
    for variant in desc["variants"]:
        if variant["memory_level"] == top:
            p = json.loads(variant["env"]["TIDE_EXECUTION"])
            if (p["mode"], p["rows"], p["tile"]) != ("regions", 1, 4):
                raise ValueError("缺少一行区域重算方案")
    labels = dict(head.get("required_labels", {}))
    required = labels.get("program", {"min": 21})
    if not isinstance(required, dict) or labels.get("release_picker", "1") != "1":
        raise ValueError("已有固定实例要求，未覆盖")
    labels.update(release_picker="1", program={"min": max(21, required["min"])})
    return journal.retry(task, g, labels, reset_capacity=True, memory_level=top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="job.py 所在目录")
    parser.add_argument("--list", action="store_true", help="只列出原因和数量")
    parser.add_argument("--reason", help="选定一种原因，也可在菜单输入编号")
    parser.add_argument("--yes", action="store_true", help="执行本次快照中匹配指定原因的代次")
    parser.add_argument("--json", action="store_true", help="输出结构化清单。重派时搭配 --reason 和 --yes")
    args = parser.parse_args()
    root = args.root.resolve()
    program = (root / "current").resolve(strict=True)
    if program.parent != root / "programs" or not (root / "job.py").is_file():
        raise ValueError("--root 应是本批已安装 job.py 的目录")
    sys.path[:0] = [str(program), str(program / "runq")]
    from entry import paths
    from rank import read
    state, _, attempts = paths(argparse.Namespace(site=None, state_dir=None, checkpoint_dir=None), root)
    return run(state, attempts, read(program / "identity.json"), list_only=args.list, reason=args.reason,
               yes=args.yes, as_json=args.json)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, ImportError) as err:
        sys.exit("重派工具 " + str(err))
    except KeyboardInterrupt:
        print("\n已中断，可重新查看当前阻塞项", file=sys.stderr)
        sys.exit(130)
