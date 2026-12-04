"""Manage R3 EFS checkpoint storage. Only local tensor inspection requires PyTorch."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
import tempfile
import time


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def component(name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._@-]*", name), f"无效名称 {name!r}")
    return name


def blob_name(h):
    require(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h), "无效的检查点摘要")
    return h


@dataclass
class Attempt:
    record_dir: Path
    directory: Path
    owner: dict
    decision: dict

    @property
    def status(self):
        return self.decision.get("status", "claimed")

    def work(self):
        path = self.directory / "task.json"
        if not path.is_file():
            return {}
        w = read(path)
        name = self.owner["task"]
        require(w["name"] == name, "任务与尝试目录不符")
        if w["kind"] in ("held", "segment"):
            blob_name(w["binding"])
            component(w["case"])
            expected = "held/" + w["model"] if w["kind"] == "held" else f"seg/{w['binding']}/{w['case']}@{w['limit']}"
            require(name == expected, "任务绑定不符 " + name)
        else:
            require(w["kind"] == "native", "未知任务类型")
        return w


class Run:
    def __init__(self, args):
        self.root = args.run_dir.resolve(strict=True)
        self.manifest = read(self.root / "manifest.json")
        require(self.manifest.get("schema") in ("tide-r3-efs-run/v1", "tide-r3-efs-run/v2", "tide-r3-efs-run/v3",
                                                "tide-r3-efs-run/v4", "tide-r3-efs-run/v5", "tide-r3-efs-run/v6"), "未知运行清单")
        if self.manifest["schema"] in ("tide-r3-efs-run/v4","tide-r3-efs-run/v5", "tide-r3-efs-run/v6"):
            require(self.manifest["deadline"] is None, "v4 清单的批次日期截止应为 null")
        self.state = (args.state_dir or self.root / "state").resolve()
        self.cp = (args.checkpoint_dir or self.root / "checkpoints").resolve()
        self.results = (args.results_dir or self.root / "results").resolve()
        default = self.root.parent.parent / "objects/sha256"
        self.inputs = (args.object_dir or default).resolve()
        layout = self.root / "locations.json"
        if not layout.is_file():
            require(not (self.state / "tasks").exists() and not (self.cp / "attempts").exists()
                    and not (self.cp / "objects").exists(), "运行布局缺失")
            return
        layout = read(layout)
        require(layout["release"] == self.manifest["release"], "运行布局摘要不符")
        for role, p in (("state", self.state), ("checkpoints", self.cp), ("results", self.results)):
            expected = dict(role=role, id=layout["roots"][role], release=self.manifest["release"])
            require(read(p / ".tide-efs-root.json") == expected, "挂载身份不符 " + role)

    def attempts(self, task=None, errors=None):
        roots = [self.state / 'tasks', self.state / 'k1-005/tasks']
        if task is None:
            folders = (p for root in roots for p in sorted(root.glob('*')))
        else:
            folders = [root / hashlib.sha256(task.encode()).hexdigest() for root in roots]
        for folder in folders:
            try:
                yield from self.generations(folder, task)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                if errors is None:
                    raise
                errors.append(dict(record=str(folder), reason=str(exc)))

    def generations(self, folder, task):
        g = 1
        while (folder / str(g) / "owner.json").is_file():
            record = folder / str(g)
            owner = read(record / "owner.json")
            name = owner["task"]
            require(isinstance(name, str) and hashlib.sha256(name.encode()).hexdigest() == folder.name
                    and owner["generation"] == g and (task is None or name == task), "认领记录不符 " + str(record))
            token = f"{folder.name}-g{g}-{component(owner['owner'])}"
            decision = read(record / "decision.json") if (record / "decision.json").is_file() else {}
            if decision:
                require(all(decision[k] == owner[k] for k in ("task", "generation", "owner")),
                        "裁决与认领不符 " + str(record))
            yield Attempt(record, self.cp / "attempts" / token, owner, decision)
            if not decision or decision["status"] == "completed":
                return
            if decision["status"] == "blocked":
                permit = record / "retry.json"
                if not permit.is_file():
                    return
                body = (json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
                require(read(permit) == dict(task=name, generation=g, blocked_sha256=hashlib.sha256(body).hexdigest()),
                        "人工重试授权与阻塞裁决不符 " + str(record))
            g += 1


def work_dirs(attempt, work):
    if work.get("kind") in ("segment", "held"):
        area = attempt.directory / "models" / work["binding"]
        return area, area / "out" / work["case"]
    return attempt.directory, attempt.directory / "output"


def rank_failure_details(attempt):
    folder = attempt.directory
    result = dict(task=attempt.owner["task"], generation=attempt.owner["generation"],
                  session=attempt.owner["owner"], decision=attempt.status,
                  reason=attempt.decision.get("reason"), attempt_dir=str(folder), ranks=[])
    errors = []
    try:
        work = attempt.work()
        result.update(model=work.get("model"), case=work.get("case"), world=work.get("world"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        work = {}
        errors.append(str(error))
    try:
        receipt = read(folder / "runq-receipt.json")
        result["runq"] = {k: receipt.get(k) for k in ("state", "rc", "reason", "placements", "launch", "log")}
    except (OSError, ValueError) as error:
        errors.append(str(error))
    _, out = work_dirs(attempt, work)
    generation = attempt.owner["generation"]
    try:
        logs = {p.stem[5:]: p for p in folder.glob("rank-*.log") if p.stem[5:].isdigit()}
        traces = {p.stem.rsplit("-r", 1)[-1]: p for p in out.glob(f"failure-g{generation}-r*.json")
                  if p.stem.rsplit("-r", 1)[-1].isdigit()}
    except OSError as error:
        logs, traces = {}, {}
        errors.append(str(error))
    for rank in sorted(logs.keys() | traces.keys(), key=int):
        row = dict(rank=int(rank))
        if rank in traces:
            try:
                body = read(traces[rank])["trace"]
                # Preserve the first cause in chained exceptions and the final wrapper.
                row["trace"] = body if len(body) <= 8192 else body[:4096] + "\n[…]\n" + body[-4096:]
            except (OSError, TypeError, KeyError, ValueError) as error:
                errors.append(f"{traces[rank]}: {error}")
        if rank in logs:
            try:
                with logs[rank].open("rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
                    row["log_tail"] = stream.read(4096).decode(errors="replace")
            except OSError as error:
                errors.append(str(error))
        result["ranks"].append(row)
    if errors:
        result["read_errors"] = errors
    return result


def rank_failures(run):
    """Count the reported queue failures, sampling one recent generation per task."""
    latest, last_status, sessions, errors = {}, {}, Counter(), []
    for attempt in run.attempts(errors=errors):
        task = attempt.owner["task"]
        last_status[task] = attempt.status
        if "runq rank state ['failed']" in (attempt.decision.get("reason") or ""):
            sessions[attempt.owner["owner"]] += 1
            latest[task] = attempt
    newest = sorted(latest.values(), key=lambda a: (a.record_dir / "decision.json").stat().st_mtime_ns, reverse=True)
    return dict(failed_attempts=sum(sessions.values()), distinct_tasks=len(latest),
                last_decision_by_task=dict(Counter(last_status[t] for t in latest)),
                failed_attempts_by_session=dict(sessions),
                recent_examples=[rank_failure_details(a) for a in newest[:3]], ledger_read_errors=errors)


def embedding_blocked(run):
    """Find current blocked generations whose exiting rank reports this specific kernel error."""
    latest, errors = {}, []
    for attempt in run.attempts(errors=errors):
        latest[attempt.owner["task"]] = attempt
    matched, other = [], 0
    for task, attempt in sorted(latest.items()):
        if attempt.status != "blocked" or (attempt.record_dir / "retry.json").exists():
            continue
        other += 1
        if "runq rank state ['failed']" not in (attempt.decision.get("reason") or ""):
            continue
        evidence = rank_failure_details(attempt)
        receipt = evidence.get("runq", {})
        failed = re.search(r"\brank\s+(\d+)\s+exited\s+1\b", receipt.get("reason") or "", re.I)
        if not failed or receipt.get("rc") != 1:
            continue
        for row in evidence["ranks"]:
            if row["rank"] != int(failed[1]):
                continue
            trace = (row.get("trace", "") + "\n" + row.get("log_tail", "")).lower()
            if "561103" in trace and re.search(r"""aclnnembedding_\d+_gatherv2aicore[\]"']*\s+can\s?not be found""", trace):
                matched.append(dict(task=task, generation=attempt.owner["generation"], rank=row["rank"],
                                    attempt_dir=evidence["attempt_dir"]))
                other -= 1
    return dict(matched=matched, other_blocked=other, ledger_read_errors=errors)


def usage(run):
    counts = {k: Counter(files=0, unique_file_bytes=0, allocated_bytes=0) for k in
              ("frozen_inputs", "run_objects", "attempt_tensors", "attempt_other")}
    seen = set()
    for root, group in ((run.inputs, "frozen_inputs"), (run.cp / "objects", "run_objects"),
                        (run.cp / "attempts", "attempts")):
        for parent, _, names in os.walk(root, followlinks=False, onerror=walk_error):
            for name in names:
                try:
                    info = (Path(parent) / name).lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(info.st_mode):
                    continue
                bucket = ("attempt_tensors" if name.endswith(".pt") else "attempt_other") if group == "attempts" else group
                c = counts[bucket]
                c["files"] += 1
                inode = info.st_dev, info.st_ino
                if inode not in seen:
                    seen.add(inode)
                    c["unique_file_bytes"] += info.st_size
                    c["allocated_bytes"] += info.st_blocks * 512
    vfs = os.statvfs(run.cp if run.cp.is_dir() else run.root)
    return dict(storage=counts, frozen_inputs_visible=run.inputs.is_dir(),
                checkpoint_filesystem_available_bytes=vfs.f_bavail * vfs.f_frsize)


def walk_error(exc):
    if not isinstance(exc, FileNotFoundError):
        raise exc


def accepted_parts(attempt, w, out):
    p = attempt.decision["product"]
    require(p["attempt"] == attempt.directory.name, "接受裁决指向另一尝试")
    if w["kind"] == "native":
        index = read(out / "checkpoint.json")
        parts = [index["current"]]
        require(parts[0]["sha256"] == p["checkpoint"], "原配方终点与索引不符")
        previous = [index["previous"]] if index.get("previous") else []
    else:
        rec = p["records"]["resume.json"]
        ep = p["endpoint"]
        parts = rec["ranks"]
        require(parts and read(out / "resume.json") == rec
                and rec["case"] == w["case"] == ep["case"] and rec["plan"] == ep["plan"]
                and rec["tokens"] == ep["tokens"] == w["limit"] and len(parts) == w["world"] == ep["world"]
                and [r["sha256"] for r in parts] == [r["sha256"] for r in ep["checkpoints"]],
                "分段终点与接受裁决不符")
        for i, part in enumerate(parts):
            g = attempt.owner["generation"]
            require(part["generation"] == g and part["tokens"] == w["limit"] and part["coverage"] == rec["coverage"]
                    and part["parameters"] == parts[0]["parameters"]
                    and Path(part["path"]).name == f"g{g}-t{w['limit']}-r{i}.pt", "分段终点的 rank 或保存位置不符")
        old = out / "resume-previous.json"
        previous = read(old)["ranks"] if old.is_file() else []
    return parts, previous


def compact_attempt(run, attempt, apply, drop_previous, totals):
    w = attempt.work()
    require(w, "已完成尝试缺少 task.json")
    if w["kind"] == "held":
        return
    _, out = work_dirs(attempt, w)
    folder = out / "checkpoints"
    require(folder.resolve() == folder and (run.cp / "objects").resolve() == run.cp / "objects",
            "张量目录不属于当前尝试")
    parts, previous = accepted_parts(attempt, w, out)
    pattern = (r"step-\d+-[0-9a-f]+\.pt" if w["kind"] == "native"
               else rf"g{attempt.owner['generation']}-t\d+-r\d+\.pt")
    actions, protected = [], set()
    for part in parts:
        h = blob_name(part["sha256"])
        target = run.cp / "objects" / h
        require(target.is_file() and not target.is_symlink(), "缺少已接受的固定对象 " + h)
        path = folder / Path(part["path"]).name
        require(re.fullmatch(pattern, path.name), "终点文件名与尝试不符")
        protected.add(path)
        if path.is_symlink():
            require(path.resolve() == target, "终点链接指向其他对象")
        elif path.exists() and not path.samefile(target):
            actions.append((path, h, target))
    if drop_previous:
        old = {folder / Path(r["path"]).name: r["sha256"] for r in previous
               if re.fullmatch(pattern, Path(r["path"]).name)}
        boundary = out / "small-batch-boundary.json"
        if boundary.is_file():
            old[folder / "small-batch-boundary.pt"] = read(boundary)["sha256"]
        actions.extend((path, blob_name(h), None) for path, h in old.items()
                       if path not in protected and not path.is_symlink() and path.is_file())
    if not actions:
        return
    if apply:
        # Inspect both the durable rank set and its working files before changing this attempt.
        for part in parts:
            h = part["sha256"]
            require(digest(run.cp / "objects" / h) == h, "固定对象校验失败 " + h)
        for path, h, _ in actions:
            if path.is_file() and not path.is_symlink():
                require(digest(path) == h, "工作文件与索引不符，保留用于排查 " + str(path))
    for path, h, target in actions:
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if apply:
            if target:
                with tempfile.TemporaryDirectory(dir=folder, prefix=".link-") as tmp:
                    link = Path(tmp) / "replacement"
                    link.symlink_to(os.path.relpath(target, folder))
                    os.replace(link, path)
            else:
                path.unlink(missing_ok=True)
        totals["duplicate_bytes" if target else "retired_bytes"] += size
        totals["files"] += 1


def compact(run, apply=False, drop_previous=False):
    totals = Counter(files=0, duplicate_bytes=0, retired_bytes=0, claimed=0)
    errors = []
    for attempt in run.attempts(errors=errors):
        if attempt.status == "completed":
            try:
                compact_attempt(run, attempt, apply, drop_previous, totals)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                errors.append(dict(task=attempt.owner["task"], generation=attempt.owner["generation"], reason=str(exc)))
        elif attempt.status == "claimed":
            totals["claimed"] += 1
    return dict(applied=apply, drop_previous=drop_previous, errors=errors, **totals)


def compact_reports(args):
    require(args.every is None or args.every > 0, "--every 需要正整数秒")
    while True:
        run = Run(args)
        deadline = run.manifest.get("deadline")
        if args.every and run.manifest["schema"] not in ("tide-r3-efs-run/v4","tide-r3-efs-run/v5", "tide-r3-efs-run/v6"):
            require(isinstance(deadline, (float, int)) and 0 < deadline < float("inf"), "运行清单缺少有效截止时间")
        final = (run.results / "final.json").is_file()
        report = compact(run, args.apply, args.drop_previous)
        yield report
        if not args.every or (final and not report["claimed"]):
            return
        remaining = args.every if deadline is None else deadline - time.time()
        if remaining <= 0:
            return
        time.sleep(min(args.every, remaining))


def snapshot(attempt, w, area, out, point):
    """Return rank-ordered hashes and their original common manifest."""
    recovery = attempt.decision.get("recovery")
    if point == "none":
        return "none", {}, []
    if point == "parent":
        require(w.get("kind") in ("held", "segment"), "--point parent 适用于分段和确认任务")
        plan = area / "plan.json"
        case = read(plan)["cases"][w["case"]]
        part = case.get("parent")
        if case.get("prefix_case"):
            prefix = read(area / "out" / component(case["prefix_case"]) / "prefix.json")
            require(prefix["plan"] == digest(plan) and prefix["tokens"] == case["start"], "父前缀与计划不符")
            part = prefix["checkpoint"]
        require(part, "该轨迹直接初始化，未指定父检查点")
        return "parent", part, [part]
    if point == "auto" and recovery:
        if recovery["kind"] == "native":
            part = recovery["observation"]["checkpoint"]
            require(part["sha256"] == recovery["resume"]["sha256"], "裁决恢复摘要不符")
            return "decision.recovery", part, [part]
        record = recovery["record"]
        source = "decision.recovery"
    elif point == "auto" and attempt.status == "completed" and w.get("kind") in ("native", "segment"):
        product = attempt.decision["product"]
        if w["kind"] == "native":
            part = {"sha256": product["checkpoint"]}
            index = out / "checkpoint.json"
            if index.is_file():
                part = read(index)["current"]
                require(part["sha256"] == product["checkpoint"], "原配方终点与索引不符")
            return "decision.product", part, [part]
        record = product["records"]["resume.json"]
        source = "decision.product"
    elif w.get("kind") in ("segment", "held"):
        name = "resume-previous.json" if point == "previous" else "resume.json"
        path = out / name
        if point == "auto" and not path.is_file():
            path = out / "resume-previous.json"
        if not path.is_file() and point == "auto":
            return "no_saved_point", {}, []
        record, source = read(path), path.name
    elif w.get("kind") == "native":
        path = out / "checkpoint.json"
        index = read(path) if path.is_file() else {}
        slot = "previous" if point == "previous" else "current"
        part = index.get(slot)
        if not part and point == "auto" and index.get("previous"):
            slot, part = "previous", index["previous"]
        if not part and point == "auto":
            return "no_saved_point", {}, []
        require(part, "该尝试缺少指定的原生保存点，可用 --point none 取日志")
        return "checkpoint.json/" + slot, part, [part]
    else:
        require(point == "auto", "该尝试尚未写入任务描述")
        return "no_saved_point", {}, []
    ranks = record["ranks"]
    plan = area / "plan.json"
    if not w and source == "decision.recovery":
        kind, binding, point_name = attempt.owner["task"].split("/")
        require(kind == "seg", "缺少分段任务绑定")
        blob_name(binding)
        w = dict(kind="segment", case=component(point_name.rsplit("@", 1)[0]), world=len(ranks))
    require(w and record["case"] == w["case"] and ranks and all(
        p["tokens"] == record["tokens"] and p["coverage"] == record["coverage"]
        and p["parameters"] == ranks[0]["parameters"] for p in ranks),
        "各 rank 的 case、token、覆盖或参数不一致")
    if plan.is_file():
        require(record["plan"] == digest(plan) and len(ranks) == read(plan)["cases"][w["case"]]["ranks"],
                "保存点的计划或 rank 数不符")
    else:
        require(w["kind"] != "held" and len(ranks) == w["world"], "无法核对完整 rank 组")
    require(len({p["generation"] for p in ranks}) == 1, "混合了不同代次的 rank")
    return source, record, ranks


def locate(run, out, part):
    h = blob_name(part["sha256"])
    paths = [run.cp / "objects" / h, run.inputs / h]
    if part.get("path"):
        paths.append(out / "checkpoints" / component(Path(part["path"]).name))
    for path in paths:
        if path.is_file():
            return path
    raise ValueError(f"缺少检查点 {h}，请核对挂载目录或用 --point previous / --point none")


def diagnostic_files(run, attempt, w, area, out):
    base = attempt.directory
    session = run.results / "sessions" / attempt.owner["owner"]
    files = {"run/manifest.json": run.root / "manifest.json", "state/site.json": run.state / "site.json",
             "state/retry.json": attempt.record_dir / "retry.json",
             "session/allocation.json": session / "allocation.json", "session/runq.log": session / "runq.log"}
    if attempt.owner["generation"] > 1:
        files["state/preceding-decision.json"] = attempt.record_dir.parent / str(attempt.owner["generation"]-1) / "decision.json"
    entries = [base / n for n in ("task.json", "recipe.json", "runtime-plan.json", "runq-receipt.json")]
    entries.extend(base.glob("rank-*.log"))
    if w.get("kind") in ("held", "segment"):
        entries.extend([area / "plan.json", area / "spec.json"])
        entries.extend(area.glob("arrivals/*.json"))
        entries.extend(out.glob("*.json"))
        entries.extend((out / "checkpoints").glob("rank-*.json"))
        if w["kind"] == "held":
            entries.extend(base.glob("confirmation/*/list.json"))
            entries.extend(base.glob("confirmation/*/results/" + component(w["model"]) + ".json"))
    else:
        entries.extend(out.glob("*.json"))
        entries.extend(out / n for n in ("steps.jsonl", "health.jsonl", "work.jsonl", "validation.jsonl"))
    for path in entries:
        files["attempt/" + str(path.relative_to(base))] = path
    return {name: path for name, path in files.items() if path.is_file() and not path.is_symlink()}


def add_bytes(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.mode, entry.size = 0o600, len(data)
    archive.addfile(entry, io.BytesIO(data))


class HashedReader:
    def __init__(self, stream):
        self.stream, self.hasher = stream, hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hasher.update(data)
        return data


def export_attempt(run, task, generation, point, ranks, output, suspect=None, *, owner=None):
    attempts = [a for a in run.attempts(task) if a.owner["generation"] == generation
                and (owner is None or a.owner["owner"] == owner)]
    require(attempts, "未找到指定任务、代次或会话")
    require(len(attempts) == 1, "该任务和代次有多份现场，请用 --owner 选择会话 "
            + ", ".join(a.owner["owner"] for a in attempts))
    attempt = attempts[0]
    metadata_error = None
    try:
        w = attempt.work()
    except (ValueError, KeyError, TypeError) as error:
        if point != "none" or suspect:
            raise
        w, metadata_error = {}, str(error)
    area, out = work_dirs(attempt, w)
    source, record, group = snapshot(attempt, w, area, out, point)
    selected = sorted(set(ranks)) if ranks is not None else list(range(len(group)))
    require(all(0 <= i < len(group) for i in selected), "指定的 rank 不在这个保存点中")
    metadata = diagnostic_files(run, attempt, w, area, out)
    bodies, weights = {}, []
    for i in selected:
        part = group[i]
        h = blob_name(part["sha256"])
        path = locate(run, out, part)
        name = "weights/" + h + ".pt"
        bodies[name] = (path, h)
        weights.append(dict(rank=i, member=name, sha256=h, bytes=path.stat().st_size))
    if suspect:
        filename = component(suspect)
        path = out / "checkpoints" / filename
        require(filename.endswith(".pt") and path.is_file() and not path.is_symlink()
                and path.parent.resolve() == path.parent, "请选择该尝试检查点目录下的实际 .pt 文件")
        bodies["suspect/" + filename] = path, None
    total = sum(path.stat().st_size for path, _ in bodies.values())
    report = dict(schema="tide-r3-checkpoint-diagnostic/v1", release=run.manifest["release"], task=task, model=w.get("model"),
                  generation=generation, owner=attempt.owner["owner"], status=attempt.status, reason=attempt.decision.get("reason"),
                  source=source, tokens=record.get("tokens"), world=len(group), weights=weights,
                  whole_saved_group=bool(group) and len(selected) == len(group), checkpoint_bytes=total)
    if metadata_error:
        report["task_metadata_error"] = metadata_error
    if not output:
        return report
    output = output.absolute()
    sidecar = output.with_name(output.name + ".sha256")
    require(not sidecar.exists() and not output.exists(), "输出已存在，请使用新文件名")
    require(not any(c in output.name for c in "\n\r\\"), "请选择常规文件名")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".r3-debug-") as tmp:
        staged = Path(tmp) / "archive"
        compression = {"mode": "w:gz", "compresslevel": 1} if output.name.endswith(".gz") else {"mode": "w"}
        with tarfile.open(staged, **compression) as archive:
            for name, value in (("owner", attempt.owner), ("decision", attempt.decision)):
                if value:
                    add_bytes(archive, "state/" + name + ".json", (json.dumps(value) + "\n").encode())
            for name, path in sorted(metadata.items()):
                with path.open("rb") as stream:
                    if path.suffix in (".log", ".jsonl"):
                        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 256 * 1024))
                        name += ".tail"
                        data = stream.read(256 * 1024)
                    else:
                        data = stream.read()
                add_bytes(archive, name, data)
            for name, (path, expected) in bodies.items():
                with path.open("rb") as stream:
                    entry = tarfile.TarInfo(name)
                    entry.size, entry.mode = os.fstat(stream.fileno()).st_size, 0o600
                    reader = HashedReader(stream)
                    archive.addfile(entry, reader)
                    actual = reader.hasher.hexdigest()
                if expected:
                    require(actual == expected, "正文摘要不符，请改用 --point previous，或用 --suspect-file 导出故障文件")
                else:
                    report["suspect"] = dict(member=name, observed_sha256=actual, bytes=entry.size)
            for name, value in (("snapshot.json", record), ("diagnostic.json", report)):
                add_bytes(archive, name, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
        staged.chmod(0o600)
        h = digest(staged)
        with output.open("xb"):
            pass
        try:
            os.replace(staged, output)
            with sidecar.open("x", encoding="utf-8") as f:
                f.write(f"{h}  {output.name}\n")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return dict(**report, archive=str(output), archive_bytes=output.stat().st_size, archive_sha256=h)


def inspect_bundle(directory, release):
    report = read(directory / "diagnostic.json")
    require(report["schema"] == "tide-r3-checkpoint-diagnostic/v1", "未知诊断包")
    require(report["release"] == digest(release / "release.json"), "请使用诊断包对应的冻结发布")
    suspect = report.get("suspect")
    if not report["weights"] and not suspect:
        return dict(task=report["task"], ranks=[], source=report["source"])
    catalog = read(release / "release.json")["files"]
    if report["task"].startswith("seg/"):
        binding = blob_name(report["task"].split("/")[1])
        path = release / "specs" / (binding + ".json")
        require(digest(path) == binding, "分段规格摘要不符")
        source = read(path)["source"]
    else:
        require(digest(release / "study.json") == catalog["study.json"]["sha256"], "实验名录摘要不符")
        study = read(release / "study.json")
        mid = report.get("model")
        if not mid:
            mid = next((m for m, r in study["native"].items() if r["task"] == report["task"]), None)
        source = study["models"][mid]["source"]
    prefix = "payload/bases/" + blob_name(source) + "/"
    base = release / prefix
    for name, entry in catalog.items():
        if name.startswith((prefix + "source/", prefix + "foundation/src/")):
            require(digest(release / name) == entry["sha256"], "冻结源码已改变 " + name)
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", ASCEND_VISIBLE_DEVICES="-1",
                      ASCEND_RT_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="")
    sys.path[:0] = [str(base / "source"), str(base / "foundation/src")]
    import torch
    from pilotlab.worker import leaves
    from pilotlab.worker3 import _read_checkpoint

    def decode(path, sha256):
        payload = _read_checkpoint(path, sha256)
        bad = []
        for field in ("model", "optimizer", "private_state"):
            for name, value in leaves(payload[field]):
                if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
                    if not torch.isfinite(value).all().item():
                        bad.append(field + name)
        return dict(checkpoint_task=payload["task_id"], tokens=payload["tokens"], steps=payload["steps"],
                    state_sha256=payload["state_sha256"], nonfinite_tensors=bad)

    record = read(directory / "snapshot.json")
    group = record.get("ranks", [record])
    checks = []
    for part in report["weights"]:
        h = blob_name(part["sha256"])
        rank = part["rank"]
        require(part["member"] == "weights/" + h + ".pt" and 0 <= rank < len(group)
                and h == group[rank]["sha256"], "诊断包里的张量与保存清单不符")
        observed = decode(directory / part["member"], h)
        for key in ("tokens", "steps", "state_sha256"):
            if key in group[rank]:
                require(observed[key] == group[rank][key], "张量与保存清单不符 " + key)
        checks.append(dict(rank=rank, **observed))
    result = dict(task=report["task"], source=source, map_location="cpu", ranks=checks)
    if suspect:
        filename = component(Path(suspect["member"]).name)
        require(suspect["member"] == "suspect/" + filename, "诊断包里的故障文件路径不符")
        path = directory / suspect["member"]
        h = blob_name(suspect["observed_sha256"])
        require(digest(path) == h, "故障文件与导出时的内容不符")
        try:
            result["suspect"] = dict(member=suspect["member"], decoded=decode(path, h))
        except (ValueError, KeyError, TypeError) as error:
            result["suspect"] = dict(member=suspect["member"], decode_error=str(error))
    return result


def main():
    p = argparse.ArgumentParser(description="在挂载 EFS 的客户机上管理 R3 检查点和定向取证。")
    p.add_argument("--run-dir", type=Path, help="EFS 运行目录，本机 inspect 使用解包目录")
    for name in ("state", "checkpoint", "results", "object"):
        p.add_argument("--" + name + "-dir", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("usage", help="统计冻结输入、运行对象、工作张量和其他工作文件的字节数")
    sub.add_parser("failures", help="列出重试、阻塞和失联接管的任务、代次及原因")
    sub.add_parser("rank-failures", help="统计各会话的 runq rank state ['failed']，读取最近三个不同任务的原始异常与队列回执")
    sub.add_parser("embedding-blocked", help="只读列出退出 rank 确认缺少 GatherV2 动态内核的当前阻塞代次")
    compact_cmd = sub.add_parser("compact", help="合并成功尝试的终点工作副本，默认预览")
    compact_cmd.add_argument("--drop-previous", action="store_true", help="同时回收成功尝试的上一滚动点与切换边界")
    compact_cmd.add_argument("--apply", action="store_true", help="复核完整终点摘要并执行")
    compact_cmd.add_argument("--every", type=int, metavar="SECONDS", help="按间隔复查，到批次截止或结案且无在途认领时退出")
    exp = sub.add_parser("export", help="按任务与代次取证，省略 --output 可预览张量字节数")
    exp.add_argument("--task", required=True)
    exp.add_argument("--generation", type=int, required=True)
    exp.add_argument("--owner", help="同一任务与代次在旧账本及 005 均有现场时，指定会话 ID")
    exp.add_argument("--point", choices=("auto", "current", "previous", "parent", "none"), default="auto")
    exp.add_argument("--rank", type=int, action="append", help="可重复指定，默认包含所选保存点的所有 rank")
    exp.add_argument("--suspect-file", metavar="NAME.pt", help="另带该尝试检查点目录内的原样故障文件")
    exp.add_argument("--output", type=Path, help="客户机上的新 .tar 或 .tar.gz")
    inspector = sub.add_parser("inspect", help="在本机用冻结源码和 PyTorch 将已导出 rank 解码到 CPU")
    inspector.add_argument("--bundle-dir", type=Path, required=True)
    inspector.add_argument("--release-dir", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.action == "inspect":
            report = inspect_bundle(args.bundle_dir.resolve(), args.release_dir.resolve())
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        require(args.run_dir, "EFS 操作需要 --run-dir")
        if args.action == "compact":
            for report in compact_reports(args):
                print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            return int(bool(report["errors"]))
        run = Run(args)
        if args.action == "usage":
            report = usage(run)
        elif args.action == "failures":
            report = [dict(**a.owner, status=a.status, reason=a.decision.get("reason"), attempt_dir=str(a.directory))
                      for a in run.attempts() if a.status in ("retry", "blocked", "fenced")]
        elif args.action == "rank-failures":
            report = rank_failures(run)
        elif args.action == "embedding-blocked":
            report = embedding_blocked(run)
        else:
            report = export_attempt(run, args.task, args.generation, args.point, args.rank, args.output,
                                    args.suspect_file, owner=args.owner)
    except (OSError, KeyError, ValueError, ImportError, tarfile.TarError) as error:
        p.exit(1, f"操作失败：{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
