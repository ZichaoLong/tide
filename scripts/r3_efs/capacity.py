"""Small, portable allocation evidence for R3 candidate selection. Standard library only."""
import hashlib
import json
from functools import wraps
from pathlib import Path
import re


SCREEN = 1179648
FOLLOW = 2097152
MIB = 2 ** 20
LOG_TAIL = 32768
CASE = re.compile(r"s[01]-g([1-9][0-9]*)r([1-9][0-9]*)")
# A host kill, collective failure, or allocator hint printed during startup cannot
# establish a device capacity failure. Preserve the actual Python exception.
OOM = re.compile(
    r"^(?:\[rank(?P<rank>\d+)\]:\s*)?(?:torch(?:\.npu)?\.OutOfMemoryError|RuntimeError): "
    r"NPU out of memory\. Tried to allocate (?P<amount>[0-9.]+) (?P<unit>GiB|MiB|KiB|bytes)"
    r" \(NPU \d+; (?P<total>[0-9.]+) (?P<total_unit>GiB|MiB|KiB|bytes) total capacity;"
    r"[^\n]*?; (?P<free>[0-9.]+) (?P<free_unit>GiB|MiB|KiB|bytes) free;[^\n]+$", re.MULTILINE,
)
UNITS = {"bytes": 1, "KiB": 1024, "MiB": MIB, "GiB": 1024 * MIB}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _checked_schema(validate):
    """Malformed portable JSON has the same validation contract as a mismatched field."""
    @wraps(validate)
    def checked(*args, **kwargs):
        try:
            return validate(*args, **kwargs)
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(f"容量证据字段缺失或类型错误 ({error})") from error
    return checked


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{64}", value))


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _read(path):
    return json.loads(path.read_bytes())


def _exception(log, rank):
    if "Traceback (most recent call last):" not in log:
        return None
    matches = list(OOM.finditer(log.rsplit("Traceback (most recent call last):", 1)[1]))
    if not matches:
        return None
    match = matches[-1]
    if match["rank"] is not None and int(match["rank"]) != rank:
        return None
    return match


def _log(folder, rank):
    path = folder / f"rank-{rank}.log"
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            offset = max(0, stream.tell() - LOG_TAIL)
            stream.seek(offset)
            tail = stream.read(LOG_TAIL).decode("utf-8", "replace")
    except FileNotFoundError:
        return None
    if _exception(tail, rank) is None:
        return None
    return dict(rank=rank, file=path.name, offset=offset, text=tail, sha256=_sha(tail.encode()))


def _validate_log(log, *, worker_file=None):
    rank, tail = log["rank"], log["text"]
    expected = worker_file or f"rank-{rank}.log"
    limit = 8 * LOG_TAIL if worker_file else LOG_TAIL
    _require(_int(rank) and log["file"] == expected and _int(log["offset"]) and (not worker_file or log["offset"] == 0)
             and isinstance(tail, str) and len(tail) <= limit and _sha(tail.encode()) == log["sha256"],
             "容量证据的 rank 日志或摘要不符")
    match = _exception(tail, rank)
    _require(match is not None, "容量证据缺少 NPU 分配器异常")
    requested = float(match["amount"]) * UNITS[match["unit"]]
    total = float(match["total"]) * UNITS[match["total_unit"]]
    free = float(match["free"]) * UNITS[match["free_unit"]]
    _require(requested > 0 and total > 0 and 0 <= free <= total, "NPU 分配器数值不符")
    return total


def has_target_oom(folder, world, *, worker=None):
    """Distinguish an allocator exception from a host kill or another worker error."""
    if any(_log(folder, rank) is not None for rank in range(world)):
        return True
    if worker:
        binding, case, generation = worker
        for rank in range(world):
            path = folder / failure_file(binding, case, generation, rank)
            if path.is_file() and path.stat().st_size <= 8 * LOG_TAIL:
                trace = _read(path).get("trace")
                if isinstance(trace, str) and _exception(trace, rank) is not None:
                    return True
    return False


def validate_profile(profile):
    _require(isinstance(profile, dict) and isinstance(profile.get("chip_model"), str)
             and profile["chip_model"].strip() and _int(profile.get("total_mib"), 1)
             and _int(profile.get("available_mib"), 1) and profile["available_mib"] <= profile["total_mib"]
             and isinstance(profile.get("image_digest"), str)
             and _digest(profile["image_digest"].removeprefix("sha256:"))
             and isinstance(profile.get("runtime"), dict)
             and all(isinstance(profile["runtime"].get(k), str) and profile["runtime"][k]
                     for k in ("torch", "torch-npu")), "目标卡型号、单卡容量、镜像或运行栈证据不全")


@_checked_schema
def validate_target_oom(raw):
    """Recheck the attempt identity, typed daemon/allocator evidence and exclusive observations."""
    b, world = raw["batch"], raw["ranks"]
    case = CASE.fullmatch(raw["case"])
    worker_trace = raw["schema"] == "tide-r3-target-worker-oom/v1"
    _require((worker_trace or raw["schema"] == "tide-r3-target-oom/v1") and raw["site"] == "target-npu"
             and _digest(raw["release"]) and _digest(raw["binding"]) and raw["model"] and case
             and _int(b, 1) and _int(world, 1) and (b, world) == tuple(map(int, case.groups()))
             and _int(raw["generation"], 1) and isinstance(raw["owner"], str) and raw["owner"]
             and Path(raw["owner"]).name == raw["owner"] and raw["limit"] in (SCREEN, FOLLOW)
             and raw["task"] == f"seg/{raw['binding']}/{raw['case']}@{raw['limit']}",
             "容量失败的发布、任务或代次身份不符")
    validate_profile(raw["profile"])
    log = raw["log"]
    worker_file = failure_file(raw["binding"], raw["case"], raw["generation"], log["rank"]) if worker_trace else None
    total = _validate_log(log, worker_file=worker_file)
    _require(total <= (raw["profile"]["total_mib"] + 8) * MIB, "NPU 分配器容量与所选硬件不符")
    receipt = raw["runq"]
    reason = re.fullmatch(r"rank (\d+) exited (-?\d+)", receipt["reason"] or "")
    token = f"{_sha(raw['task'].encode())}-g{raw['generation']}-{raw['owner']}"
    _require(receipt["key"] == token and receipt["state"] == "failed" and receipt["backend"] == "npu"
             and reason and int(reason[1]) == log["rank"] < world and int(reason[2]) != 0
             and receipt["request"]["chip_mode"] == "exclusive"
             and receipt["request"].get("chips", 1) == world and _int(receipt["request"]["hbm"], 1)
             and receipt["request"]["hbm"] <= raw["profile"]["total_mib"] * MIB,
             "主失败 rank 或独占预约与容量记录不符")
    placements = [v["physical"] for v in receipt["placements"]]
    _require(len(placements) == len(set(placements)) == world and all(_int(chip) for chip in placements),
             "容量失败的物理设备映射不全")
    starts = raw["rank_starts"]
    _require(len(starts) == world and {v["rank"] for v in starts} == set(range(world)), "容量准入缺少 rank")
    for v in starts:
        rank = v["rank"]
        validate_profile(v["profile"])
        _require(_int(rank) and v["physical"] == placements[rank] and v["card"] == receipt["placements"][rank]["card"]
                 and all(v["profile"].get(k) == value for k, value in raw["profile"].items()
                         if k != "available_mib"), "rank 实测的硬件或运行栈与认领不符")
    _require(raw["profile"]["available_mib"] == min(v["profile"]["available_mib"] for v in starts),
             "容量档与实际 rank 准入不符")
    rows = receipt["rank_observations"]
    _require(len(rows) == world and {v["rank"] for v in rows} == set(range(world)), "容量采样缺少 rank")
    for v in rows:
        _require(_int(v["rank"]) and v["physical_chip"] == placements[v["rank"]]
                 and v["job"] == receipt["id"] and v["generation"] == receipt["generation"]
                 and _int(v["samples"], 1) and _int(v["missing_process_samples"])
                 and v["samples"] > v["missing_process_samples"] and v["external_seen"] == 0
                 and v["max_queue_peers"] == 0 and _int(v["peak_hbm_bytes"], 1),
                 "容量证据有外部占用或缺少独占采样")


def failure_file(binding, case, generation, rank):
    return f"models/{binding}/out/{case}/failure-g{generation}-r{rank}.json"


def build_target_oom(work, claim, folder, receipt, profile, release, *, read_worker=False):
    """Keep the original evidence source when reviewing the primary failed rank."""
    _require(work.get("chip_mode") == "exclusive" and work.get("backend") == "npu", "此代没有独占 NPU 预约")
    case = CASE.fullmatch(work.get("case", ""))
    reason = re.fullmatch(r"rank (\d+) exited (-?\d+)", receipt.get("reason") or "")
    _require(case and reason and 0 <= int(reason[1]) < work["world"] and int(reason[2]) != 0,
             "队列没有记录主失败 rank 及非零退出码")
    rank = int(reason[1])
    log = _log(folder, rank)
    schema = "tide-r3-target-oom/v1"
    if log is None and read_worker:
        name = failure_file(work["binding"], work["case"], claim.generation, rank)
        path = folder / name
        _require(path.is_file(), f"主失败 rank {rank} 缺少当代 {path.name} 和分配器 traceback")
        _require(path.stat().st_size <= 16 * LOG_TAIL, f"{path.name} 超过容量回执的取证大小")
        trace = _read(path)["trace"]
        _require(isinstance(trace, str) and _exception(trace, rank) is not None,
                 f"主失败 rank {rank} 的 {path.name} 没有可核验的 NPU 分配器 OOM")
        log = dict(rank=rank, file=name, offset=0, text=trace, sha256=_sha(trace.encode()))
        schema = "tide-r3-target-worker-oom/v1"
    _require(log is not None, f"rank {rank} 日志没有 NPU 分配器 traceback")
    starts = [_read(folder / f"capacity-rank-{i}.json") for i in range(work["world"])]
    _require(profile, "各 rank 的独占准入、卡号或硬件档不一致")
    queue = {k: receipt[k] for k in ("key", "state", "backend", "reason", "request", "placements",
                                      "rank_observations", "id", "generation")}
    raw = dict(schema=schema, site="target-npu", release=release, binding=work["binding"], model=work["model"],
               task=work["name"], generation=claim.generation, owner=claim.owner, case=work["case"], limit=work["limit"],
               batch=int(case[1]), ranks=work["world"], profile=profile, rank_starts=starts, runq=queue, log=log)
    validate_target_oom(raw)
    return raw


def target_oom(work, claim, folder, receipt, profile, release):
    try:
        return build_target_oom(work, claim, folder, receipt, profile, release)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


@_checked_schema
def validate_exclusion(row, *, release, binding, model, candidates):
    b, world, limit = row["batch"], row["ranks"], row["limit"]
    _require(_int(b, 1) and _int(world, 1) and [b, world] in [list(pair) for pair in candidates]
             and limit in (SCREEN, FOLLOW), "排除的候选或端点不在冻结范围内")
    evidence = row["proof"]
    if row["kind"] == "not_tested":
        _require(evidence["mode"] in ("finish", "first-results") and type(evidence["fillers"]) is bool
                 and isinstance(evidence["prefer_models"], list)
                 and all(isinstance(x, str) and x for x in evidence["prefer_models"])
                 and _int(evidence["max_candidate_ranks"], 1) and evidence["max_candidate_ranks"] < world,
                 "未测候选缺少明确的 rank 上限策略")
        return
    _require(row["kind"] == "capacity_oom" and (evidence["status"] == "retry" or
             evidence["status"] == "reviewed" and _digest(evidence.get("decision_sha256"))), "候选排除缺少目标容量裁决")
    raw = evidence["capacity_oom"]
    validate_target_oom(raw)
    _require(all(raw[k] == evidence[k] for k in ("task", "owner", "generation"))
             and (raw["release"], raw["binding"], raw["model"]) == (release, binding, model)
             and (raw["batch"], raw["ranks"], raw["limit"]) == (b, world, limit), "候选排除与获胜裁决或实现不符")


@_checked_schema
def validate_review(review, decision):
    """A supplement references the original winning decision without changing it or its retry permit."""
    canonical = json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    raw = review["capacity_oom"]
    _require(review["status"] == "reviewed" and decision["status"] in ("retry", "blocked")
             and review["decision_sha256"] == _sha(canonical.encode()) and "capacity_oom" not in decision
             and re.fullmatch(r"runq rank state \['failed'(?:, 'failed')*\]", decision.get("reason") or "")
             and all(review[k] == decision[k] == raw[k] for k in ("task", "owner", "generation")),
             "容量复核与该代原始失败裁决不符")
    validate_target_oom(raw)


def _local_attempt(folder, job, state, generation):
    attempt, failure = _read(folder / "attempt.json"), _read(folder / "failure.json")
    if attempt["task"] != job["id"] or attempt["generation"] != generation:
        raise ValueError("本机失败记录与冻结任务或代次不符")
    first = [r for r in failure["ranks"] if r.get("first_failed_in_group")]
    if failure.get("reason") != "out of memory" or len(first) != 1:
        return None
    rank = first[0]["rank"]
    if not _int(rank) or rank >= job["ranks"]:
        return None
    log = _log(folder, rank)
    if log is None or not first[0].get("oom_evidence") or first[0]["oom_evidence"] not in log["text"]:
        return None
    if not all((folder / name).is_file() for name in ("group-rank-exits.json", "admission.json", "coverage.json")):
        return None
    group = _read(folder / "group-rank-exits.json")
    if (group.get("first_failed_ranks") != [rank] or len(group.get("returncodes", [])) != job["ranks"]
            or first[0].get("group_rank_exit") != group["returncodes"][rank]):
        return None
    admission, coverage = _read(folder / "admission.json"), _read(folder / "coverage.json")
    record = dict(task=job["id"], case=job["case"], seed=job["seed"], generation=generation,
                  devices=attempt["devices"], image=state["image_id"], requested_mib=job["hbm_mib_per_rank"],
                  start=attempt["begin_tokens"], limit=job["target_tokens"], admission=admission,
                  coverage=coverage, group_exits=group, log=log)
    try:
        _validate_local_attempt(record, job["batch"], job["ranks"])
    except (ValueError, KeyError, TypeError):
        # A local OOM with uncertain attribution remains in the original window ledger.
        return None
    return record


def _validate_local_attempt(row, batch, ranks):
    devices = row["devices"]
    case = CASE.fullmatch(row["case"])
    _require(case and tuple(map(int, case.groups())) == (batch, ranks) and _int(row["generation"], 1)
             and isinstance(row["task"], str) and row["task"].endswith("-" + row["case"])
             and _int(row["seed"]) and _int(row["start"]) and _int(row["limit"], row["start"] + 1)
             and isinstance(row["image"], str) and _digest(row["image"].removeprefix("sha256:"))
             and len(devices) == len(set(devices)) == ranks and all(_int(x) for x in devices),
             "本机容量提示的模型形状、执行或镜像不符")
    admission, coverage = row["admission"], row["coverage"]
    _require(_int(row["requested_mib"], 1) and admission["requested_hbm_mib"] == row["requested_mib"]
             and set(admission["ranks"]) == set(map(str, devices))
             and set(coverage["ranks"]) == {str(rank) for rank in range(ranks)}, "本机容量采样不全")
    for rank, chip in enumerate(devices):
        before, sample = admission["ranks"][str(chip)], coverage["ranks"][str(rank)]
        counts = [sample[k] for k in ("clean", "interference", "unknown")]
        _require(before["observed"] is True and before["health"] == "OK" and before["processes"] == 0
                 and before["remaining_hbm_mib"] >= row["requested_mib"] and sample["physical_chip"] == chip
                 and all(_int(n) for n in counts) and sum(counts) == sample["samples"]
                 and sample["clean"] > 0 and sample["interference"] == 0 and _int(sample["peak_hbm_bytes"], 1),
                 "容量提示缺少本机独占观测")
    _validate_log(row["log"])
    rank = row["log"]["rank"]
    group = row["group_exits"]
    _require(rank < ranks and group["first_failed_ranks"] == [rank] and len(group["returncodes"]) == ranks
             and type(group["returncodes"][rank]) is int and group["returncodes"][rank] != 0, "本机主失败 rank 不符")


@_checked_schema
def validate_local_watch(row):
    """Existing failures are local risk hints, including when a release rebinds the model."""
    _require(isinstance(row["model"], str) and row["model"] and _int(row["batch"], 1) and _int(row["ranks"], 1),
             "本机容量提示形状或模型不符")
    attempts = row.get("attempts", [])
    if attempts:
        _require(_digest(row["binding"]) and _digest(row["source_release"]), "本机容量提示缺少原始绑定")
    seen = set()
    for attempt in attempts:
        _validate_local_attempt(attempt, row["batch"], row["ranks"])
        k = attempt["task"], attempt["generation"]
        _require(k not in seen and row["binding"][:12] in attempt["task"], "本机容量提示任务重复或来自其他绑定")
        seen.add(k)


def local_capacity_watch(run, plan):
    """Collect independently attributable device OOMs from the actual local run, keeping their old binding."""
    run = Path(run)
    if not (run / "window-state.json").is_file():
        return []
    state = _read(run / "window-state.json")
    frozen = run / "window.json"
    _require(_read(frozen) == plan and _sha(frozen.read_bytes()) == state["plan_sha256"]
             and state["release_sha256"] == plan["source_release"] and state["image_id"] == plan["image_config"],
             "本机容量调查与原冻结窗口不符")
    groups = {}
    for job in plan["tasks"]:
        if job["mode"] == "prefix" or job["chip_mode"] != "exclusive" or not CASE.fullmatch(job["case"]):
            continue
        base = run / "attempts" / job["id"]
        for path in sorted(base.glob("g*/failure.json")):
            if not re.fullmatch(r"g[1-9][0-9]*", path.parent.name):
                continue
            generation = int(path.parent.name[1:])
            identity = _read(run / "jobs" / job["id"] / "identity.json")
            _require(identity["release"] == state["release_sha256"] and identity["work_order"] == state["plan_sha256"],
                     "容量调查与任务的原始执行清单不符")
            row = _local_attempt(path.parent, job, state, generation)
            if row:
                k = job["model"], job["batch"], job["ranks"], job["binding"]
                group = groups.setdefault(k, dict(model=k[0], batch=k[1], ranks=k[2], binding=k[3],
                                                  source_release=state["release_sha256"], attempts=[]))
                group["attempts"].append(row)
    for group in groups.values():
        validate_local_watch(group)
    return list(groups.values())
