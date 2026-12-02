"""Attest a local four-update restart, retaining portable JSON after reading the rank weights on CPU."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_bytes())


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def verify_receipt(proof, job, result, fork, spec):
    """Recheck the attested parent → rank sets → completed endpoint using only returned JSON."""
    case = spec["cases"][job["case"]]
    task = spec["tasks"][case["task"]]
    parent = fork["parents"][str(job["seed"])]["checkpoint"]
    begin = job["start_tokens"]
    quantum = job["batch"] * task["sequence_length"]
    updates = job.get("verify_restart_after_updates")
    _check(job["mode"] == "screen" and updates == task["stream_chunks"] and type(updates) is int and updates > 0
           and begin == case["start"] and begin % (quantum * task["stream_chunks"]) == 0,
           "恢复检查需要注册的完整训练块和更新数")
    boundary = begin + updates * quantum
    _check(proof["schema"] == "tide-r3-window-restart/v1" and result["status"] == "completed"
           and result["work_order"] == job and proof["release"] == result["release"]
           and proof["task"] == result["task"] == job["id"] and proof["case"] == result["case"] == job["case"]
           and proof["binding"] == result["binding"] == job["binding"] == fork["binding"]
           and proof["model"] == result["model"] == job["model"] == fork["model"] == spec["model"]
           and proof["seed"] == result["seed"] == job["seed"] == task["seed"]
           and proof["plan"] == result["execution_plan"] == result["plan"] and _sha(proof["plan"])
           and proof["task_id"] == case["task"] == task["id"] and proof["source"] == fork["source"] == spec["source"]
           and proof["source"] == _hash(task["source_identity"]) and fork["old_source"] != proof["source"]
           and proof["parent"] == result["parent"] == case["parent"]["sha256"] == parent and _sha(parent)
           and proof["boundary_tokens"] == boundary < result["tokens"] == job["target_tokens"],
           "恢复证明的任务、冻结来源、父权重或暂停边界不符")
    parts = result["checkpoints"]
    final = result["records"]["resume.json"]
    selection = result["records"][f"selection-{result['tokens']}.json"]
    world = job["ranks"]
    _check(len(parts) == len(final["ranks"]) == world > 0, "最终端点缺少 rank")
    previous = [parent] * world
    last_generation, last_tokens = 0, begin
    previous_row = None
    stopped = False
    for row in proof["generations"]:
        generation, tokens = row["generation"], row["tokens"]
        _check(type(generation) is int and generation > last_generation and type(tokens) is int
               and last_tokens <= tokens <= result["tokens"] and (tokens - begin) % quantum == 0
               and row["steps"] == begin // (task["batch_size"] * task["sequence_length"]) + (tokens - begin) // quantum
               and all(_sha(row[k]) for k in ("coverage", "parameters", "stream_rng", "resume_sha256"))
               and len(row["ranks"]) == world, "恢复代次、学习暴露或训练覆盖证据不全")
        if tokens == last_tokens:
            _check(previous_row and all(row[k] == previous_row[k] for k in ("coverage", "parameters", "stream_rng"))
                   and [p["state_sha256"] for p in row["ranks"]] == [p["state_sha256"] for p in previous_row["ranks"]],
                   "同一暴露的恢复代次改变了训练状态")
        for i, part in enumerate(row["ranks"]):
            _check(part["rank"] == i and part["predecessor_sha256"] == previous[i]
                   and _sha(part["sha256"]) and _sha(part["state_sha256"]), "恢复 rank 前件或状态摘要不符")
        previous = [p["sha256"] for p in row["ranks"]]
        last_generation, last_tokens, previous_row = generation, tokens, row
        if tokens == boundary and generation < result["run_generation"]:
            _check(proof["boundary_coverage"] == row["coverage"], "首个完整数据块与暂停覆盖摘要不符")
            stopped = True
    _check(stopped and last_generation == result["run_generation"] and last_tokens == final["tokens"] == result["tokens"]
           and previous == [p["sha256"] for p in parts] == [p["sha256"] for p in final["ranks"]]
           and previous_row["coverage"] == final["coverage"] == selection["coverage"]
           and previous_row["stream_rng"] == selection["stream_rng"]
           and previous_row["steps"] == selection["steps"]
           and all(p["rank"] == i and p["state_sha256"] == leaf["state_sha256"] == previous_row["ranks"][i]["state_sha256"]
                   and leaf["parameters"] == previous_row["parameters"] for i, (p, leaf) in enumerate(zip(parts, final["ranks"]))),
           "未证明在指定边界跨代恢复并训练至完整端点")
    return proof


def _inspected(root, job, result):
    from r3_window_worker import digest, file_sha, physical_group, plan_identity

    rel, run = root / "release", root / "run"
    release_hash = file_sha(rel / "release.json")
    order = _read(root / "window.json")
    _check(order["source_release"] == result["release"] == release_hash
           and [v for v in order["tasks"] if v["id"] == job["id"]] == [job], "运行输入身份不一致")
    b = job["binding"]
    _check(_sha(b) and Path(job["id"]).name == job["id"] and Path(job["case"]).name == job["case"], "无效模型绑定或任务")
    spec = _read(rel / "specs" / (b + ".json"))
    fork = _read(rel / "foundation-fork.json")
    case = spec["cases"][job["case"]]
    task = spec["tasks"][case["task"]]
    _check(_sha(spec["source"]), "无效冻结来源")
    base = rel / "payload/bases" / spec["source"]
    plan, body = plan_identity(job, spec, rel)
    _check(digest(spec) == b and _hash(task["source_identity"]) == spec["source"] == fork["source"]
           and result["execution_plan"] == digest(body) == plan, "恢复检查使用了不同的冻结计划")
    # Use the same portable decoder and state digest that wrote the training checkpoints.
    for folder in (base / "source", base / "foundation/src"):
        _check(folder.is_dir(), "缺少检查点冻结模块 " + str(folder))
    frozen = _read(base / "base.json")
    for folder in (base / "source", base / "foundation/src"):
        for code in folder.rglob("*.py"):
            _check(file_sha(code) == frozen["files"][code.relative_to(base).as_posix()]["sha256"], "解码器来源不符")
    sys.path[:0] = [str(base / "source"), str(base / "foundation/src")]
    from pilotlab import worker3 as worker
    _check(Path(worker.__file__).resolve().is_relative_to((base / "source").resolve()), "解码器离开冻结源码")
    import torch
    torch.set_num_threads(1)

    jobs = run / "jobs" / job["id"]
    _check(_read(jobs / "result.json") == result, "最终验收与待检查结果不同")
    candidates = {}
    for g in (jobs / "generations").iterdir():
        if not re.fullmatch(r"[1-9][0-9]*", g.name) or int(g.name) > result["run_generation"]:
            continue
        out = g / "models" / b / "out" / job["case"]
        for filename in ("resume.json", "resume-previous.json"):
            path = out / filename
            if not path.is_file():
                continue
            try:
                row = _read(path)
                if (row["plan"] != plan or row["case"] != job["case"] or len(row["ranks"]) != job["ranks"]
                        or any(p.get("generation") != int(g.name) for p in row["ranks"])):
                    continue
                key = tuple(p["sha256"] for p in row["ranks"])
            except (OSError, KeyError, TypeError, ValueError):
                # The worker may have recovered from a different, intact publication.
                continue
            candidates.setdefault(key, []).append((int(g.name), path, row))
    parent = case["parent"]["sha256"]
    boundary = job["start_tokens"] + job["verify_restart_after_updates"] * job["batch"] * task["sequence_length"]
    boundary_coverage = None
    wanted = tuple(p["sha256"] for p in result["checkpoints"])
    ceiling = result["run_generation"] + 1
    groups = []
    while wanted != (parent,) * job["ranks"]:
        eligible = [(g, path, r) for g, path, r in candidates.get(wanted, []) if g < ceiling]
        _check(eligible, "缺少实际恢复的前代完整 rank 检查点")
        generation, path, row = max(eligible, key=lambda group: group[0])
        tokens = row["tokens"]
        ceiling = generation
        model_dir = path.parent.parents[1]
        _check(file_sha(model_dir / "plan.json") == plan and file_sha(model_dir / "spec.json") == b,
               "恢复代次使用了不同的计划或绑定")
        physical_group(row["ranks"], job["ranks"], generation=generation)
        ranks, rng_hash, steps = [], None, None
        for rank, part in enumerate(row["ranks"]):
            cp_path = path.parent / "checkpoints" / f"g{generation}-t{tokens}-r{rank}.pt"
            _check(cp_path.resolve() == Path(part["path"]).resolve() and cp_path.resolve().is_relative_to(run)
                   and part["tokens"] == tokens and part["coverage"] == row["coverage"] and part["task_id"] == case["task"]
                   and part["window_usage"]["task"] == job["id"] and part["window_usage"]["end"] == tokens,
                   "恢复 rank 的文件、任务或覆盖不符")
            cp = worker._read_checkpoint(cp_path, part["sha256"])
            _check(cp["source_identity"] == task["source_identity"] and cp["task_id"] == case["task"]
                   and cp["tokens"] == tokens and cp["state_sha256"] == part["state_sha256"]
                   and cp["execution_profile"] == part["execution_profile"]
                   and worker.digest_tree(cp["model"]) == part["parameters"] and not cp.get("engineering_plan"),
                   "CPU 解码后的训练状态、参数或基座来源不符")
            stream = worker.digest_tree(cp["stream"]["rng"])
            _check(rank == 0 or (stream == rng_hash and steps == cp["steps"]), "各 rank 数据流或更新数不一致")
            if tokens == boundary:
                # The stage switches batches at a document boundary. Its first complete global block
                # is still in each rank's checkpoint and starts a fresh zero-initialized coverage chain.
                block = cp["stream"]["block"]
                width = task["sequence_length"] * task["stream_chunks"]
                _check(job["verify_restart_after_updates"] == task["stream_chunks"] and cp["stream"]["cursor"] == width
                       and tuple(block.shape) == (job["batch"], width + 1), "暂停点的实际数据块形状或游标不符")
                chain = bytes(32)
                for data in block:
                    chain = hashlib.sha256(chain + data.tobytes()).digest()
                boundary_coverage = chain.hex()
                _check(boundary_coverage == row["coverage"], "暂停点的实际数据覆盖与 rank 回执不符")
            rng_hash, steps = stream, cp["steps"]
            ranks.append(dict(rank=rank, sha256=part["sha256"], state_sha256=cp["state_sha256"],
                              predecessor_sha256=cp["predecessor_sha256"]))
            del cp
        groups.append(dict(generation=generation, tokens=tokens, steps=steps, coverage=row["coverage"],
                           parameters=row["ranks"][0]["parameters"], stream_rng=rng_hash, resume_sha256=file_sha(path),
                           ranks=ranks))
        wanted = tuple(r["predecessor_sha256"] for r in ranks)
    proof = dict(schema="tide-r3-window-restart/v1", release=release_hash, task=job["id"], case=job["case"],
                 binding=b, model=job["model"], seed=job["seed"], plan=plan, source=spec["source"], parent=parent,
                 task_id=case["task"], boundary_tokens=boundary, boundary_coverage=boundary_coverage,
                 generations=list(reversed(groups)))
    return verify_receipt(proof, job, result, fork, spec)


def verify_restart(root, job, result):
    """Read trusted, SHA-bound weights on CPU in a separate process, returning the checked small receipt."""
    here = Path(__file__).resolve()
    project_python = here.parents[1] / ".venv-pilot-r3/bin/python"
    python = os.environ.get("TIDE_R3_PROOF_PYTHON") or (project_python if project_python.is_file() else sys.executable)
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "ASCEND_RT_VISIBLE_DEVICES": "-1",
           "ASCEND_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    p = subprocess.run([python, "-B", "-I", str(here), str(Path(root).resolve())], env=env,
                       input=json.dumps([job, result]).encode(), capture_output=True)
    if p.returncode:
        raise ValueError("CPU 检查点恢复核验失败\n" + p.stderr.decode(errors="replace")[-3400:])
    return json.loads(p.stdout)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print(json.dumps(_inspected(Path(sys.argv[1]), *json.load(sys.stdin)), allow_nan=False))
