"""Read a bounded production step window on each R3 site and project the current critical tasks."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
from itertools import islice
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import time

from tide_cloud_allocation import REPO
from tide_cloud_submit import pinned_ssh
from tide_portable import read, sha
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotlab.cloud_campaign3 import cloud_forecast

LOCAL = "tide-r3-local-cpu"
MI = 2**20


def recent_window(file):
    # Read only a small tail of the live file, including during an append.
    with file.open("rb") as src:
        src.seek(0, 2)
        start = max(0, src.tell() - 131072)
        src.seek(start)
        if start:
            src.readline()
        lines = src.read().split(b"\n")[:-1]
    return step_window([json.loads(line) for line in lines[-33:] if line])


def step_window(rows):
    if len(rows) < 2:
        return None
    first, last = rows[0], rows[-1]
    steps = last["step"] - first["step"]
    seconds = last["time_unix"] - first["time_unix"]
    tokens = last["tokens"] - first["tokens"]
    if steps != len(rows) - 1 or seconds <= 0 or tokens <= 0:
        return None
    return {"from_step":first["step"], "step":last["step"], "steps":steps, "tokens":tokens,
            "from_time":first["time_unix"], "until":last["time_unix"], "total_tokens":last["tokens"],
            "wall_seconds":seconds, "tokens_per_second":tokens/seconds,
            "finite":all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in rows[1:])}


def sample_files(root, jobs, before=None, cpu_environment=False):
    result = {}
    for key, name in jobs.items():
        out = root/key/"output"
        try:
            heart = json.loads((out/"heartbeat.json").read_bytes())
            if heart["task_id"] != name:
                raise ValueError("wrong worker heartbeat")
            if (out/"steps.jsonl").exists():
                log = out/"steps.jsonl"
                window = recent_window(log)
                if window:
                    with log.open("rb") as stream:
                        start = json.loads(stream.readline())
                    seconds = window["until"] - start["time_unix"]
                    work = window["total_tokens"] - start["tokens"]
                    if seconds > 0 and work > 0:
                        window["cumulative_tokens_per_second"] = work / seconds
                        window["cumulative_wall_seconds"] = seconds
                    checkpoint=out/"checkpoint.json"
                    if checkpoint.is_file():
                        window["checkpoint_steps"]=json.loads(checkpoint.read_bytes())["current"]["steps"]
                    if cpu_environment:
                        proc=Path("/proc")/str(int(heart["pid"]))
                        args=(proc/"cmdline").read_bytes().decode().split("\0")
                        if (args[args.index("--task")+1]!=name or args[args.index("--device")+1]!="cpu" or
                                Path(args[args.index("--output")+1])!=out):
                            raise ValueError("wrong CPU training process")
                        wanted={"OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TORCH_DEVICE_BACKEND_AUTOLOAD","RUNQ_JOB_ID"}
                        env=(proc/"environ").read_bytes().decode().split("\0")
                        window["cpu_environment"]=dict(pair.split("=",1) for pair in env if pair.partition("=")[0] in wanted)
                        window["os_threads"]=len(list((proc/"task").iterdir()))
                        window["worker_pid"]=heart["pid"]
                    if before and key in before:
                        from collections import deque
                        earlier = deque(maxlen=33)
                        with log.open("rb") as stream:
                            for line in stream:
                                if not line.endswith(b"\n"):
                                    break
                                point = json.loads(line)
                                if point["time_unix"] > before[key]:
                                    break
                                earlier.append(point)
                        window["before_handoff"] = step_window(list(earlier))
                    result[key] = window
        except FileNotFoundError:
            continue
    return result


def sample_cloud(node, jobs, before, *, cpu_environment=False):
    ssh = pinned_ssh(node)
    if not ssh:
        raise ValueError("maflow SSH unavailable on "+node["name"])
    code = ("import json, os, sys, math\nfrom pathlib import Path\n" + inspect.getsource(step_window)
            + inspect.getsource(recent_window) + inspect.getsource(sample_files)
            + "\nname,jobs,before,cpu_environment = json.load(sys.stdin)\n"
              "assert os.environ['MAFLOW_RUN']==name and os.environ['MAFLOW_WORKER']=='worker-0'\n"
              "root = Path(os.environ['MAFLOW_SHARED'])/'tide-r3/attempts'\n"
              "print(json.dumps(sample_files(root,jobs,before,cpu_environment)))")
    cmd = [*ssh, shlex.join(["python3","-I","-B","-c",code])]
    out = subprocess.run(cmd, input=json.dumps([node["name"], jobs, before,cpu_environment]), text=True, capture_output=True, timeout=50)
    if out.returncode:
        raise RuntimeError("cloud step observation failed: "+out.stderr[-300:])
    return json.loads(out.stdout)


def paired_cpu(area, claims):
    """Compare the very same contiguous optimizer updates, including wall time between them."""
    pairs = []
    local = {c["fingerprint"]:c for c in claims.values() if c["job"] == LOCAL}
    for old in claims.values():
        new = local.get(old["fingerprint"])
        if not new or not old.get("rollback"):
            continue
        archive = area/"attempts"/old["attempt"]
        previous = archive/"steps.jsonl"
        current = area/"local-work/attempts"/new["attempt"]/"output/steps.jsonl"
        if not previous.is_file() or not current.is_file():
            continue
        receipt = archive/("receipt-reconciled.json" if "reconciled" in old.get("receipt_key","") else "receipt.json")
        if sha(previous) != read(receipt)["artifacts"]["steps.jsonl"]["sha256"]:
            raise ValueError("archived step log differs")
        def first_steps(path):
            with path.open("rb") as stream:
                # Skip the first step, whose checkpoint is reloaded by local admission.
                return {v["step"]:v for line in islice(stream,1,34) if line.endswith(b"\n") for v in [json.loads(line)]}
        a, b = first_steps(previous), first_steps(current)
        steps = sorted(a.keys() & b.keys())
        if len(steps) < 3 or any(a[i]["tokens"] != b[i]["tokens"] for i in steps):
            continue
        wa, wb = step_window([a[i] for i in steps]), step_window([b[i] for i in steps])
        if not wa or not wb or not wa["finite"] or not wb["finite"]:
            continue
        pairs.append({"task":old["task"], "guiyang":wa, "local":wb,
                      "local_over_guiyang":wb["tokens_per_second"]/wa["tokens_per_second"]})
    return pairs


def chip_overlap(window, chip, tasks):
    start, end = window["from_time"], window["until"]
    total = sum(max(0., min(end, t.get("finished") or end) - max(start, t["started"])) for t in tasks
                if t.get("backend") == "npu" and t.get("started") and
                (t["physical_card"],t["chip"]["physical"]) == chip)
    return total / (end-start)


def production_windows(area, status, claims):
    """Sample all running production backends with a single read per serving site."""
    owners, states, windows, errors = {}, {}, {}, {}
    def jobs(name, rows, key):
        running = {}
        for row in rows:
            attempt = row.get(key)
            c = claims.get(attempt)
            if c and c["job"] == name:
                owners[attempt], states[attempt] = name, row["state"]
                if row["state"] == "running":
                    running[attempt] = c["task"]
        return running
    local = jobs(LOCAL, status.get("local_cpu", {}).get("jobs", []), "job_key")
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(sample_files, area/"local-work/attempts", local): LOCAL}
        npu = status.get("local_npu", status.get("local_stage_a_npu", {}))
        if npu.get("jobs"):
            local_npu = jobs(npu["site"], npu["jobs"], "job_key")
            futures[pool.submit(sample_files, area/"local-work/attempts", local_npu)] = npu["site"]
        for name, node in status["nodes"].items():
            if node["ready"]:
                running = jobs(name, node["queue"]["tasks"], "key")
                futures[pool.submit(sample_cloud, node, running, {})] = name
        for future in as_completed(futures):
            try:
                windows.update(future.result())
            except (ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as exc:
                errors[futures[future]] = str(exc)
    return states, windows, errors


def report(area):
    status, state = read(area/"status.json"), read(area/"state.json")
    claims = state["attempts"]
    locations, windows, sharing, errors = {}, {}, {}, {}
    npu = status.get("local_npu", status.get("local_stage_a_npu", {}))
    rows = [*status["local_cpu"]["jobs"], *npu.get("jobs", [])]
    local = {r["job_key"]:claims[r["job_key"]]["task"] for r in rows
             if r["state"] == "running" and r.get("job_key") in claims}
    for r in npu.get("jobs", []):
        if r["job_key"] in local and r.get("physical_card") is not None:
            locations[r["job_key"]] = (npu["site"], r["physical_card"], r["physical_card"])
    windows.update(sample_files(area/"local-work/attempts", local))
    for name, node in status["nodes"].items():
        if not node["ready"]:
            continue
        running = [j for j in node["queue"]["tasks"] if j["state"] == "running"]
        chips = Counter((j["physical_card"],j["chip"]["physical"]) for j in running if j.get("backend") == "npu")
        for j in running:
            if j.get("backend") != "npu":
                continue
            loc = (j["physical_card"],j["chip"]["physical"])
            locations[j["key"]] = (name,*loc)
            sharing[j["key"]] = chips[loc]
        try:
            previous = area/"cpu-handoff"/(name+"-before.json")
            before = read(previous) if previous.exists() else {}
            cutoffs = {r["key"]:before["at"] for r in before.get("npu",[])}
            observed = sample_cloud(node, {j["key"]:claims[j["key"]]["task"] for j in running if j["key"] in claims}, cutoffs)
            for key, window in observed.items():
                for period in (window, window.get("before_handoff")):
                    if period and key in locations:
                        period["mean_workers_on_chip"] = chip_overlap(period,locations[key][1:],node["queue"]["tasks"])
            windows.update(observed)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors[name] = str(exc)
    observed = time.time()
    models = []
    for k, w in windows.items():
        c = claims[k]
        t = read(c["row"]["path"])
        if t["phase"] not in {"a1","a2","a3","b","b_repeat"}:
            continue
        rate = w["tokens_per_second"]
        models.append({"task":c["task"], "model":t["model_id"], "legacy":c["row"].get("legacy_id"),
                       "backend":c["backend"], "recipe":t.get("recipe_id"), "phase":t["phase"], "seed":t["seed"],
                       "attempt":k, "site":c["job"], "window":w, "age_seconds":observed-w["until"],
                       "card_chip":locations[k][1:] if k in locations else None, "workers_on_chip":sharing.get(k),
                       "rung_train_remaining_hours":max(0,t["target_tokens"]-w["total_tokens"])/rate/3600,
                       "formal_train_hours_at_this_rate":12*MI/rate/3600})
    pairs = paired_cpu(area, claims)
    selected = read(area/"campaign/campaign/selected.json")
    estimate = cloud_forecast(selected, status["physical_budget"], accepted=state["accepted"])
    gate = {k:estimate[k] for k in ("reasons","fits","wall_seconds_range","allocated_board_seconds_range",
            "remaining_wall_seconds","remaining_device_seconds","parallelism_by_backend","training_observations") if k in estimate}
    gate["selected"] = len(selected)
    gate["matched_shapes"] = sum(bool(v["matched_cloud_workers"]) for v in estimate.get("rates",{}).values())
    return {"schema":"tide-r3-hybrid-timing/v1", "at":observed, "queue_observed":status["observed_unix"],
            "node_sample_errors":errors, "workers":sorted(models,key=lambda r:-r["formal_train_hours_at_this_rate"]),
            "paired_cpu":pairs, "median_local_over_guiyang":median(p["local_over_guiyang"] for p in pairs) if pairs else None,
            "partial_gate_forecast":gate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=REPO/".local/modelarts-r3/control")
    args = parser.parse_args()
    print(json.dumps(report(args.control.resolve()), ensure_ascii=False, allow_nan=False, indent=2))
