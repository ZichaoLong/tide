"""Coordinate registered ModelArts runq instances with one durable R3 task authority."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime
from itertools import zip_longest
import fcntl
import hashlib
import http.client
from itertools import islice
import json
import math
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import traceback
import tide_local_cpu as local_cpu
from tide_cpu_rollout import CloudCpuRollout, restart_route

from tide_cloud_allocation import (BOARDS, FLAVORS, MAFLOW, PREFIX, PROJECT, REPO, RETENTION_KEY, Store,
                                   allocation_boards, consolidation_policy, registered_jobs, stage_a_only, target_context, validate_retention, wire)
from tide_cloud_evidence import handoff_measurements, preparation_budget, snapshot_campaign
from tide_cloud_dispatch import (CANARIES, descriptor, evaluation_budget_summary, known_objects, object_key,
                                 objects_needed, priority, publish_claim_files, reopen_b_evaluation_blocks,
                                 reserve_claim, split_evaluation_budget, stage_objects, starting_budget,
                                 verified_regional_checkpoint)
from tide_cloud_results import archive_outputs, canary, ingest
from tide_portable import read, require, sha, write
from ma_jobs import status_ref, stop_ref
from ma_obs import ObsError
import ma_oms

ACTIVE = {"claimed", "awaiting_submission", "dispatched"}
PUBLISHERS = 8
RECEIPT_WORKERS = 18
RECEIPT_WINDOW = 3 * RECEIPT_WORKERS


def control_rung(row):
    phase = row["phase"]
    if phase in ("a1", "a2", "a3") and row["id"].startswith("control-"):
        return row["id"].rsplit("-" + phase + "-", 1)[0], phase


def stage_a_priority(row, remaining=None):
    value = priority(row)
    subject = not row["id"].startswith("control-")
    # Finishing A3 makes the control's selected recipe available to all matching subjects.
    finish_bonus = 1800 if not subject and row["phase"] == "a3" else 0
    if remaining == 1:
        finish_bonus += 4800
    return max(value, 1000000 + 50000 * subject + min(value + finish_bonus, 40000))


def receipt_order(row, finished, remaining, available=None, exclusive=()):
    rung = control_rung(row)
    count = remaining.get(rung)
    if row['phase']=='a3' and not row['id'].startswith('control-'):
        return 0, finished, row['id']
    if rung and rung[0] in exclusive and row['phase']=='a2':
        return 0, finished, row['id']
    if row['phase']=='a3' or count==1:
        return 1, finished, row['id']
    if count:
        # Complete a small outstanding group before opening another of equal size.
        can_finish = available is None or available.get(rung,0)>=count
        return 2, not can_finish, count, row['phase']!='a2', rung[0], finished, row['id']
    return 3, finished, row['id']


def mix_stages(rows):
    """Expose pending A dependencies and formal trajectories together, preserving priority within each."""
    stage_a = [r for r in rows if not r["phase"].startswith("b")]
    stage_b = [r for r in rows if r["phase"].startswith("b")]
    return [r for pair in zip_longest(stage_a, stage_b) for r in pair if r is not None]


def empty_chip_budgets(node, claims):
    """Idle chip headroom after outstanding NPU reservations, including other studies."""
    queue = node["queue"]
    if abs(time.time() - queue.get("at", 0)) > 150:
        return []
    waiting = {j["key"] for j in queue["tasks"] if j.get("backend") == "npu" and
               j["state"] in ("queued", "starting", "reserved")}
    visible = {j["key"] for j in queue["tasks"]}
    waiting.update(c["attempt"] for c in claims.values() if c["job"] == node["name"] and
                   c["backend"] == "npu" and c["status"] in ACTIVE | {"unconfirmed"} and c["attempt"] not in visible)
    occupied = {j["chip"]["physical"] for j in queue["tasks"] if j.get("chip") and j["state"] == "running"}
    free = sorted(min(chip["total"] - chip["used"], chip.get("admissible_bytes", chip["total"])) // 2**20
                  for worker in queue["workers"] if worker["state"] == "serving" and not worker.get("sample_error")
                  for card in worker["cards"].values() if card.get("process_table_observed")
                  for number, chip in card["chips"].items() if int(number) not in occupied and
                  chip["health"] == "OK" and chip.get("processes") == [])
    return free[:max(0, len(free) - len(waiting))]


def stage_a_chip_room(node, claims, target):
    running = {j["chip"]["physical"] for j in node["queue"]["tasks"] if j.get("chip") and j["state"] == "running"
               and (j["key"].startswith("k8a3-") or claims.get(j["key"], {}).get("row", {}).get("phase")
                    in {"preflight", "init", "a1", "a2", "a3"})}
    return max(0, len(empty_chip_budgets(node, claims)) - max(0, target - len(running)))


def place_checkpoint_retries(rows, attempts, nodes, plan):
    for key, placement in plan['attempts'].items():
        c = attempts.get(key, {})
        fp = placement['fingerprint']
        retry = rows.get(fp, {})
        prior = retry.get('prior_results') or []
        if (c.get('status') != 'interrupted' or c.get('fingerprint') != fp or c.get('job') != placement['source']
                or retry.get('backend') != 'npu' or not retry.get('resume') or not prior
                or Path(prior[-1]).parent.name != key):
            continue
        dest = placement['target']
        if nodes.get(dest, {}).get('id') == placement['target_id'] and nodes[dest]['ready']:
            hbm = placement['hbm_mib']
            require(type(hbm) is int and retry['hbm_mib'] <= hbm <= 65536, 'invalid destination HBM reservation')
            rows[fp] = {**retry, 'preferred_job':dest, 'hbm_mib':hbm}


def cpu_room(nodes, claims):
    """Deduct every outstanding request that the node's own runq has yet to charge."""
    room = {}
    for name, node in nodes.items():
        host = (node.get("queue") or {}).get("host_admission")
        if not node.get("ready") or not host or not -5 <= time.time() - host["at"] < 150:
            continue
        slots, threads, ram = host["free_cpu_slots"], host["free_threads"], host["free_ram_mib"]
        visible = set(host["seen"])
        for key, claim in claims.items():
            if key in visible or claim["job"] != name or claim["status"] not in ACTIVE | {"unconfirmed"}:
                continue
            slots -= claim["backend"] == "cpu"
            threads -= claim["row"]["threads"]
            ram -= claim["row"]["ram_mib"]
        room[name] = [slots, threads, ram]
    return room


def cpu_routes(rows, nodes, placements, retired, room=None, advice=None, local_open=0, restarts=None, attempts=None,
               *, local_stage_a=False):
    cloud, local = [], []
    # The caller supplies one fresh, mutable resource balance per allocation.
    # A pre-existing directed trial can still be delivered with an OBS-only heartbeat.
    room = room or {}
    advice = advice or {}
    # Hold an automatic CPU opening until the interrupted producer's canonical
    # successor is claimed. A receipt may arrive after runq frees its slot.
    if restarts:
        successors={c["row"].get("thread_restart_from") for c in attempts.values() if c["status"] in ACTIVE}
        for source, move in restarts.items():
            if (move["job"] in room and not move.get("verified_at") and source not in successors and
                    attempts[source]["status"] in ACTIVE | {"interrupted"}):
                room[move["job"]][0]-=1
    for row in rows:
        if row['backend'] != 'cpu':
            cloud.append(row)
            continue
        if local_stage_a and local_cpu.stage_a_row(row):
            local.append(row)
            continue
        placement = placements.get(row['fingerprint'], {})
        node = nodes.get(placement.get('job'), {})
        chosen = None
        restart = restart_route(row, restarts or {}, attempts or {})
        if (restart and restart[1] in nodes and not nodes[restart[1]].get('terminal') and
                nodes[restart[1]]['id']==restarts[restart[0]]['allocation']):
            if not nodes[restart[1]]['ready']:
                continue
            source, chosen = restart
            row = {**row, 'thread_restart_from':source, 'priority':max(950000,priority(row))}
        elif (row['phase']=='b' and not row.get('resume') and not row.get('prior_results')
                and row['fingerprint'] not in retired and node.get('ready') and node['id']==placement.get('id')):
            chosen = placement['job']
        elif advice.get(row['fingerprint'])==local_cpu.LOCAL_CPU and local_open>0:
            local_open-=1
        elif row['fingerprint'] not in retired:
            fits = [k for k,(slots,threads,ram) in room.items() if slots > 0 and
                    threads >= row['threads'] and ram >= row['ram_mib']]
            if fits:
                chosen = max(fits, key=lambda k:(advice.get(row['fingerprint'])==k,
                    min(room[k][0], room[k][1]//row['threads']), room[k][2], k))
        if chosen:
            cloud.append({**row,'cpu_pilot_job':chosen})
            if chosen in room:
                room[chosen][0] -= 1
                room[chosen][1] -= row['threads']
                room[chosen][2] -= row['ram_mib']
        else:
            local.append(row)
    return cloud, local


def formal_queue_counts(claims, nodes, local, npu=None):
    queues = {name: [(q["key"], q["state"]) for q in (node.get("queue") or {}).get("tasks", [])]
              for name, node in nodes.items() if node["ready"]}
    if local:
        queues[local_cpu.LOCAL_CPU] = [(j["job_key"], j["state"]) for j in local["jobs"]]
    if npu:
        queues[local_cpu.LOCAL_NPU] = [(j["job_key"], j["state"]) for j in npu["jobs"]]
    counts = {"cpu": Counter(), "npu": Counter()}
    for owner, rows in queues.items():
        for key, state in rows:
            claim = claims.get(key)
            if state in local_cpu.LIVE and claim and claim["job"] == owner and claim["row"]["phase"] == "b":
                counts[claim["backend"]][state] += 1
    return {backend: dict(values) for backend, values in counts.items()}


def surplus_allocations(nodes, rows, state, now, retained=()):
    """Give back extra idle nodes after a sustained lack of NPU work; retain one for successors."""
    since = state.setdefault("surplus_idle_since", {})
    ready = {k:n for k,n in nodes.items() if n["ready"] and k not in state["drained"]
             and k not in state.get("expiring_allocations", {})}
    if len(ready) < 2 or any(r["backend"] == "npu" for r in rows):
        since.clear()
        return set()
    owners = {c["job"] for c in state["attempts"].values() if c["backend"] == "npu"
              and (c["status"] in ACTIVE | {"unconfirmed"} or c.get("needs_relay"))}
    keep = set(retained).intersection(ready)
    if not keep:
        keep.add(min(ready, key=lambda k:(k not in owners, ready[k]["platform"].get("started") or now, k)))
    idle = {k for k,n in ready.items() if k not in keep and k not in owners and not n.get("observation_error") and
            all(q["state"] in {"completed","failed","blocked","cancelled"} for q in n["queue"]["tasks"])}
    for k in list(since):
        if k not in idle:
            del since[k]
    return {k for k in idle if now - since.setdefault(k, now) >= 600}


def allocation_drain_reason(reason, *, protected, handoff_complete, tail, surplus):
    if reason in {"campaign_deadline", "physical_board_budget"}:
        return reason
    if handoff_complete:
        return "allocation_limit_handoff"
    if protected:
        return None
    if reason:
        return reason
    if tail:
        return "confirmation_tail"
    return "surplus_idle_capacity" if surplus else None


def stamp(value):
    if isinstance(value, (float, int)) and value > 0:
        return value / 1000 if value > 10**11 else value
    if isinstance(value, str) and value:
        try:
            return stamp(float(value))
        except ValueError:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return None


def snapshot(region, key):
    try:
        # A runq heartbeat can be replaced every 15 seconds. Read one atomic OBS
        # version; an initial HEAD followed by a conditional GET can race every update.
        with region.response("GET", key) as response:
            headers = region.metadata(response)
            body = response.read()
        require(len(body) == headers["size"], "incomplete operation snapshot")
        if headers["sha256"]:
            require(hashlib.sha256(body).hexdigest() == headers["sha256"], "operation snapshot digest differs")
        return json.loads(body)
    except ObsError as exc:
        if exc.status == 404:
            return None
        raise


def queue_over_ssh(name, platform_id):
    """Use maflow's already host-key-pinned access to read the actual job-local cluster."""
    from tide_cloud_submit import pinned_ssh
    pinned = pinned_ssh({"name":name, "id":platform_id})
    if pinned is None:
        return None
    code = """import json,os,pathlib,re,subprocess,sys,time
name, job_id = sys.argv[1:]
if os.environ.get('MAFLOW_RUN') != name or os.environ.get('MAFLOW_WORKER') != 'worker-0':
    raise ValueError('wrong job or worker')
for field in ('MA_JOB_ID','MODELARTS_JOB_ID'):
    value = os.environ.get(field,'')
    if re.fullmatch('[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',value) and value.lower() != job_id.lower():
        raise ValueError('wrong platform allocation')
work = pathlib.Path(os.environ['MAFLOW_WORK'])
reg = json.loads((work/'runq-project.json').read_bytes())
shared = pathlib.Path(os.environ['MAFLOW_SHARED'])/'tide-r3/runq'
if reg['mode'] != 'project' or pathlib.Path(reg['shared']) != shared:
    raise ValueError('wrong project queue')
data = json.loads(subprocess.check_output([os.environ['MAFLOW_RUNQ'],'--json','cluster','status','--shared',str(shared)],timeout=15))
host = None
if len(data['workers']) == 1 and pathlib.Path(data['workers'][0]['queue']) == work/'tide-runq-state':
    try:
        balance = json.loads(subprocess.check_output([os.environ['MAFLOW_RUNQ'],'--root',str(work/'tide-runq-state'),
                                                     '--json','status'],timeout=6))
        limits = balance['limits']
        slots = limits['cpu']
        threads = min(limits['threads'], data['workers'][0]['capacity']['threads']) - balance['requested_threads']
        ram = balance['available_ram_bytes']
        if limits['ram'] is not None:
            ram = min(ram, limits['ram'] - balance['committed_ram_bytes'])
        running_free_threads,running_free_ram=threads,ram//2**20
        for j in balance['jobs']:
            if j['state'] not in ('queued','reserved','starting','running','stopping'):
                continue
            req = j['request']
            backend = j['backend'] or req['allowed'][0]
            slots -= backend == 'cpu'
            if j['state'] == 'queued':
                threads -= req['threads'][backend]
                ram -= req['ram'][backend]
        host = dict(at=balance['observed_at'], limits=limits, free_cpu_slots=slots,
            free_threads=threads, free_ram_mib=ram//2**20, running_free_threads=running_free_threads,
            running_free_ram_mib=running_free_ram, seen=[j['job_key'] for j in balance['jobs']])
        sys.path.insert(0,str(work/'tools/runq'))
        from runqlib.devices import accounting
        active=[j for j in balance['jobs'] if j['state'] in ('reserved','starting','running','stopping') and j.get('chip')]
        for board,card in data['workers'][0]['cards'].items():
            for number,chip in card['chips'].items():
                if not isinstance(chip.get('processes'),list):continue
                owners=[{'data':j['request'],'unit':j['unit']} for j in active if j['chip']['physical']==int(number)]
                chip['admissible_bytes']=min(balance['cards'][board]['available_bytes'],accounting(chip,owners)['available_bytes'])
    except (KeyError,ValueError,subprocess.SubprocessError):
        pass
counts = {}
for row in data['tasks']:
    counts[row['state']] = counts.get(row['state'],0) + 1
print(json.dumps(dict(at=time.time(), counts=counts, workers=data['workers'], tasks=data['tasks'],
    job=name, runq=os.environ['MAFLOW_RUNQ_COMMIT'], deadline=reg['deadline'],host_admission=host)))
"""
    command = [*pinned, shlex.join(["python3","-I","-B","-c",code,name,platform_id])]
    try:
        r = subprocess.run(command, capture_output=True, timeout=24)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def observe_allocations(area, spec, region, *, use_terminal_receipts=False):
    def observe(name):
        directory = area / "allocations" / name
        manifest = directory / "runtime-allocation.json"
        if not manifest.exists():
            return name, None
        m, receipt = read(manifest), read(directory / "submitted.json")
        boards = allocation_boards(area, name, spec)
        previous = directory / "last-platform.json"
        error = None
        platform_seen = None
        queue, queue_source = None, None
        try:
            cached = read(previous) if use_terminal_receipts and previous.is_file() else {}
            if cached.get("id")==receipt["id"] and cached.get("phase")=="Terminated":
                platform = cached
                platform_seen = previous.stat().st_mtime
            else:
                with target_context("guiyang"):
                    platform = status_ref(receipt["id"])
            require(platform["id"] == receipt["id"] and platform["name"] == name and platform["nodes"] == 1
                    and platform["flavor"] == FLAVORS[boards] and platform["accelerators"] == 2 * boards,
                    "allocation identity differs")
            if platform_seen is None:
                platform_seen = time.time()
                write(previous, platform)
        except (ValueError, OSError, RuntimeError, KeyError, http.client.HTTPException) as exc:
            platform = read(previous) if previous.is_file() else {"phase":"Unknown", "id":receipt["id"], "name":name}
            platform_seen = previous.stat().st_mtime if previous.is_file() else None
            error = str(exc)
        if platform["phase"].lower() == "running":
            try:
                queue = queue_over_ssh(name, receipt["id"])
                queue_source = "job-local runq via maflow SSH"
                if queue is None:
                    queue = snapshot(region, m["prefix"] + "/products/tide-status.json")
                    queue_source = "OBS heartbeat"
                if queue:
                    require(queue["job"] == name and queue["runq"] == spec["runq_commit"], "queue release differs")
            except (ValueError, OSError, RuntimeError, KeyError, http.client.HTTPException) as exc:
                error = str(exc)
                queue = None
        now = time.time()
        phase = platform["phase"].lower()
        started = stamp(platform.get("started"))
        terminal = phase in {"completed", "failed", "terminated", "stopped", "killed", "deleted", "succeeded", "rejected", "lost"}
        elapsed = max(0., (platform.get("duration") or 0) / 1000) if started else 0.
        if started and not terminal:
            elapsed = max(elapsed, now - started)
        return name, {"name": name, "id": receipt["id"], "prefix": m["prefix"], "platform": platform,
                      "run_seconds": m["run_seconds"], "physical_boards": boards,
                      "platform_observed_unix":platform_seen,
                      "platform_project": m["project"], "queue": queue, "queue_source":queue_source, "elapsed_seconds": elapsed,
                      "observation_error":error, "terminal": terminal,
                      "ready":bool(phase == "running" and queue and -5 <= now - queue["at"] < 150
                                   and any(w.get("state") == "serving" and -5 <= now-w.get("at",0) < 150
                                           for w in queue["workers"]))}
    with ThreadPoolExecutor(max_workers=len(spec["jobs"])) as pool:
        return {name:row for name,row in pool.map(observe, spec["jobs"]) if row is not None}


def allocation_until(node, spec, budget, now):
    starts = stamp(node["platform"].get("started"))
    if not starts or node["terminal"]:
        return None
    bounds = [starts + node.get("run_seconds", spec["run_seconds"]), spec["deadline_unix"]]
    if (node.get("queue") or {}).get("deadline"):
        bounds.append(node["queue"]["deadline"])
    if budget["allocated_physical_boards"]:
        bounds.append(now + budget["remaining_device_seconds"] / budget["allocated_physical_boards"])
    return min(bounds)


def stage_resource_report(area, spec, nodes, local=None, account_queue=None):
    sizes = {k:n.get("physical_boards", spec.get("boards_per_job", BOARDS)) for k,n in nodes.items()}
    spent = sum(n["elapsed_seconds"] * sizes[k] for k,n in nodes.items())
    active = sum(n["ready"] for n in nodes.values())
    allocated = sum(sizes[k] for k,n in nodes.items() if n["platform"].get("started") and not n["terminal"])
    data = {"schema": "tide-cloud-physical-budget/v1", "observed_unix": time.time(),
            "remaining_device_seconds": max(0, spec["remaining_device_seconds"] - spent),
            "cloud_device_seconds": spent, "physical_boards_by_job":sizes,
            "physical_boards_per_node": next(iter(sizes.values())) if sizes and len(set(sizes.values())) == 1 else None,
            "deadline_unix": spec["deadline_unix"], "active_nodes": active, "allocated_physical_boards": allocated,
            "local_budget": str(REPO / ".local/pilot-r3/budget.json"),
            "node_capacity": {k:{"job": v["id"], "phase": v["platform"]["phase"], "workers": (v["queue"] or {}).get("workers", [])}
                              for k,v in nodes.items()}}
    if local is not None:
        data["local_cpu"] = {k:v for k,v in local.items() if k != "jobs"}
    if account_queue and not account_queue.get("sample_error"):
        data["account_chip_headroom"] = {"at":account_queue["device_sample_at"], "host":socket.gethostname(),
            "available_mib":{chip:card["available_bytes"]//2**20 for chip,card in account_queue["cards"].items()
                             if not card["active_workers"]}}
    write(area / "campaign/resources.json", data)
    return data


def idle_review_reason(dag, state, nodes, expected_nodes):
    """Release an idle allocation only for a settled gate, with all authorized capacity accounted for."""
    if any(c.get("needs_relay") or c["status"] == "unconfirmed" for c in state["attempts"].values()):
        return None
    if len(state["canaries"]) < len(CANARIES):
        for c in state["attempts"].values():
            if (c["row"].get("legacy_id") in CANARIES and c["status"] == "failed"
                    and c["fingerprint"] in state["accepted"]):
                return "canary_needs_review"
        return None
    if state["blocked"]:
        return "awaiting_scientific_review"
    if dag.get("blocker_kind") == "scientific" and dag["blocked"]:
        return "awaiting_scientific_review"
    if len(nodes) != expected_nodes or any(n.get("observation_error") or not (n["ready"] or n["terminal"])
                                          for n in nodes.values()):
        return None
    blockers = dag["blocked"]
    if not blockers or dag["phase"] == "stage-a-or-b-evidence":
        return None
    transient = ("awaiting measured idle chip", "cloud allocation", "fresh runq chip maps",
                 "no observed execution capacity")
    if any(str(reason).startswith(transient) for reason in blockers):
        return None
    return "awaiting_scientific_review"


def normalized(item):
    row = dict(item)
    path = Path(row.get("task_path") or row["path"]).resolve(strict=True)
    t = read(path)
    backend = t["device"].split(":")[0]
    row.update(path=str(path), id=t["id"], fingerprint=sha(path), phase=t["phase"], backend=backend)
    row.setdefault("threads", t["cpu_threads"])
    row.setdefault("ram_mib", math.ceil(t.get("reserved_rss_bytes", 0) / 2**20))
    row.setdefault("hbm_mib", math.ceil(t.get("reserved_hbm_bytes", 0) / 2**20) if backend == "npu" else 0)
    row.setdefault("prior_results", [])
    require(row["ram_mib"] > 0 and row["threads"] > 0 and (backend == "cpu" or row["hbm_mib"] > 0),
            "missing required native resource reservation for " + t["id"])
    return row


def queued_window(node, backend, threads, running_npu_threads=0):
    workers = node["queue"]["workers"]
    if backend == "cpu":
        capacity = sum(w["capacity"]["threads"] for w in workers)
        return max(1, (capacity - running_npu_threads) // threads)
    chips = sum(len(c.get("chips", {})) for w in workers for c in w.get("cards", {}).values())
    return max(1, chips)


def native_queue_loads(nodes, attempts, cost):
    states = {(name, row["key"]): row["state"] for name, node in nodes.items() for row in node["queue"]["tasks"]}
    counts, waiting, loads, npu_threads = Counter(), Counter(), Counter(), Counter()
    for key, claim in attempts.items():
        if claim["status"] not in ACTIVE:
            continue
        name, backend = claim["job"], claim["backend"]
        if name not in nodes:
            continue
        state = states.get((name, key))
        # Results awaiting scientific acceptance keep their task identity. Their runq slot is free.
        if state in ("completed", "failed", "cancelled", "blocked"):
            continue
        slot = name, backend
        counts[slot] += 1
        loads[slot] += cost(claim["row"])
        if state != "running":
            waiting[slot] += 1
        elif backend == "npu":
            npu_threads[name] += claim["row"]["threads"]
    return counts, waiting, loads, npu_threads


def restore_input(area, source, h, size, east, region):
    key = object_key(h)
    if not region.head(key):
        head = east.head(key)
        if head:
            require(head["size"] == size and head.get("sha256") in (None, h), "East parent metadata differs")
            if not head.get("sha256"):
                east.stream(key, expected=h, etag=head["etag"])
        else:
            source = Path(source)
            require(source.stat().st_size == size and sha(source) == h, "late stage input does not match its native evidence")
            east.put_file(key, source, sha256=h)
        task = ma_oms.submit("east", "guiyang", [key], operation_id="tide-r3-in-" + h[:44], project=PROJECT, hashes={key:h})
        ma_oms.wait(task, timeout=3600)
    head = region.stream(key, expected=h)
    require(head["size"] == size, "late stage input size mismatch")
    write(area / "other-inputs" / (h + ".json"), {"key":key, "sha256":h, "size":size,
                                                   "etag":head["etag"], "version":head.get("version")})


class Controller:
    consolidation = None
    local_return = None
    stage_a_only = False
    def __init__(self, area, cache):
        self.area, self.cache = area, cache
        self.spec = read(area / "payload/production.json")
        self.east, self.region = Store.named("east"), Store.named("guiyang")
        state = area / "state.json"
        if state.exists():
            self.state = read(state)
        else:
            remote = snapshot(self.east, PREFIX + "/control/state.json")
            self.state = remote or {"schema": "tide-cloud-authority/v1", "project": PROJECT, "attempts": {},
                                    "accepted": {}, "canaries": {}, "retries": {}, "blocked": {}, "budget": starting_budget()}
            write(state, self.state)
        binding = sha(area / "payload/production.json")
        require(self.state["project"] == PROJECT and self.state.setdefault("production_sha256", binding) == binding,
                "restored authority state belongs to a different campaign")
        returned = area / "local-execution.json"
        if returned.is_file():
            self.local_return = read(returned)
            require(self.local_return["schema"] == "tide-r3-local-execution/v1"
                    and self.local_return["host"] == socket.gethostname()
                    and self.local_return["production_sha256"] == binding, "local return has another owner")
        policy_path = area / "consolidation/plan.json"
        if not policy_path.is_file() and self.state.get("consolidation"):
            write(policy_path, self.state["consolidation"])
        self.consolidation = consolidation_policy(area, binding)
        if self.consolidation:
            self.state["consolidation"] = self.consolidation
        if split_evaluation_budget(self.state, self.east):
            write(state, self.state)
        self.initial = read(area / "initial-tasks.json")
        self.hot = read(area.parent / "storage/hot.json")["objects"]
        # A late parent may occupy an OMS wait for an hour. Keep result archiving
        # and scientific snapshots responsive while those transfers are in flight.
        self.input_pool = ThreadPoolExecutor(max_workers=4)
        self.background = ThreadPoolExecutor(max_workers=5)
        self.input_futures, self.archive_future = {}, None
        self.prestage_futures = {}
        self.stage_pool = ThreadPoolExecutor(max_workers=4)
        self.stage_futures = {}
        self.collect_pool = ThreadPoolExecutor(max_workers=RECEIPT_WORKERS)
        self.collections = {}
        self.local_finished = {}
        self.local_npu_snapshot = {}
        self.relay_work = {}
        self.prestart_batches = {}
        self.science_future = None
        self.transport_cache = {}
        self.publication_pool = ThreadPoolExecutor(max_workers=PUBLISHERS)
        self.publications = {}
        self.submission_pool = ThreadPoolExecutor(max_workers=6)
        self.submissions = {}
        self.dag = {"phase": "stage-a-subjects", "finished":False, "blocked": [], "tasks": [], "selected_subjects":262}
        self.dag_version = None
        self.state.setdefault("drained", {})
        policy = area / "cpu-handoff/plan.json"
        if not policy.exists():
            archived = snapshot(self.east, PREFIX + "/control/cpu-handoff.json")
            if archived:
                write(policy, archived)
        self.local_policy = read(policy) if policy.exists() else None
        if self.local_policy:
            require(self.local_policy["production_sha256"] == binding, "CPU handoff is for a different campaign")
        fresh = area/"cpu-handoff/fresh-cloud.json"
        if not fresh.exists():
            archived=snapshot(self.east,PREFIX+"/control/fresh-cloud-cpu.json")
            if archived:
                write(fresh,archived)
        self.fresh_cloud_cpu={}
        if fresh.is_file():
            allocation=read(fresh)
            require(allocation['production_sha256']==binding, 'fresh CPU placements belong to a different campaign')
            self.fresh_cloud_cpu=allocation['tasks']
        moves=area/"relocations/plan.json"
        if not moves.exists():
            archived=snapshot(self.east,PREFIX+"/control/checkpoint-moves.json")
            if archived:
                write(moves,archived)
        self.local_snapshot = None
        self.handoff_future = None
        self.handoff_after = 0.
        self.handoff_pool = ThreadPoolExecutor(max_workers=1)
        self.expiry_futures = {}
        self.withdrawals = {}
        self.expiry_next = {}
        self.closing_times = None
        self.refresh_closing_times = 0.
        self.next_work_inventory = 0.
        self.completion_future = None
        self.next_completion = 0.
        self.cpu_move_future = None
        self.next_cpu_move = 0.
        self.cpu_threads = CloudCpuRollout()


    def finish_collections(self):
        state = self.state
        finished = []
        for attempt, future in list(self.collections.items()):
            if not future.done():
                continue
            try:
                updated, evidence = future.result()
            except Exception as exc:
                del self.collections[attempt]
                self.log_error("collect:" + attempt, exc)
                if state["attempts"][attempt]["job"] not in local_cpu.LOCAL_BACKENDS and isinstance(exc, (KeyError, FileNotFoundError, ValueError)):
                    state["attempts"][attempt]["needs_relay"] = True
                continue
            state["attempts"][attempt] = updated
            state["accepted"].update(evidence["accepted"])
            state["retries"].update(evidence["retries"])
            state.get("errors", {}).pop("collect:" + attempt, None)
            state.get("errors", {}).pop("local:" + attempt,None)
            finished.append(attempt)
        if finished:
            # Keep the futures replayable and local checkpoint generations intact
            # until the complete set of verdicts has reached durable storage.
            write(self.area / "state.json", state)
        for attempt in finished:
            del self.collections[attempt]
            updated = state["attempts"][attempt]
            if updated["job"] in local_cpu.LOCAL_BACKENDS and updated["status"] in {"accepted","interrupted"}:
                local_cpu.cleanup(self.area, updated)

    def receipts(self, nodes):
        state, area = self.state, self.area
        self.finish_collections()
        for attempt, future in list(self.relay_work.items()):
            if future.done():
                claim = state["attempts"][attempt]
                self.reconcile(attempt, {"name":claim["job"]}, claim)
        pending={}
        for attempt,job in self.local_finished.items():
            c=state['attempts'][attempt]
            if c['status']=='dispatched' and attempt not in self.collections:
                pending[attempt]=(job.get('finished') or c.get('submitted',0),local_cpu.collect,
                                  (area,self.cache,self.east,dict(c),job))
        for name, n in nodes.items():
            try:
                self.node_receipts(n,pending)
                state.get("errors", {}).pop("receipts:" + name, None)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                self.log_error("receipts:" + name, exc)
        remaining=Counter(rung for r in self.dag['tasks'] if (rung:=control_rung(r))
                          and r['fingerprint'] not in state['accepted'])
        available=Counter(control_rung(state['attempts'][k]['row']) for k in (*pending,*self.collections))
        exclusive = (self.consolidation or {}).get("exclusive_a3_models", ())
        ordered=sorted(pending,key=lambda k:receipt_order(state['attempts'][k]['row'],pending[k][0],remaining,available,exclusive))
        for attempt in ordered[:max(0,RECEIPT_WINDOW-len(self.collections))]:
            _,function,args=pending[attempt]
            self.collections[attempt]=self.collect_pool.submit(function,*args)

    def collect(self, prefix, claim, reader=None):
        updated = dict(claim)
        evidence = {"accepted": {}, "retries": {}}
        ingest(self.area, self.cache, self.region, self.east, prefix, updated, evidence, reader=reader)
        return updated, evidence

    def released_receipts(self, node, claims, pending):
        """Consume the handoff after the producer's runq and SSH endpoint disappear."""
        name = node["name"]
        if self.local_return and self.local_return["retire"].get(name) == node["id"]:
            record = read(self.area / "local-retirement-20261130/verified.json")
            require(record["allocation"] == node["id"] and record["production_sha256"] == self.state["production_sha256"]
                    and set(record["native"]) == set(self.local_return["native"]), "local handoff membership differs")
            for attempt, item in record["native"].items():
                claim = claims[attempt]
                require(claim["fingerprint"] == item["fingerprint"] and claim["task"] == item["task"],
                        "local handoff fingerprint differs")
                if claim["status"] in ACTIVE | {"unconfirmed"} and attempt not in self.collections:
                    source = dict(claim, needs_relay=False, receipt_sha256=item["receipt_sha256"])
                    pending[attempt] = (claim.get("submitted", 0), self.collect, (node["prefix"], source))
            return set(record["native"])
        policy = self.consolidation
        folder = self.area / "consolidation"
        release = folder / (name + "-release.json")
        if not policy or policy["retire"].get(name) != node["id"] or not release.is_file():
            return set()
        proof = read(release)
        require(proof["allocation"] == node["id"] and proof["job"] == name
                and proof["production_sha256"] == policy["production_sha256"] and proof["keeper"] == policy["keep"],
                "release certificate differs from the current allocation")
        keeper, allocation = next(iter(policy["keep"].items()))
        reader = {"name":keeper, "id":allocation}
        covered = set()
        for attempt, item in proof["native"].items():
            c = claims[attempt]
            require(item["fingerprint"] == c["fingerprint"], "released attempt fingerprint differs")
            if c["status"] not in ACTIVE | {"unconfirmed"} and not c.get("needs_relay"):
                covered.add(attempt)
                continue
            status = item["status"]
            if status == "not_started" and item.get("proof_sha256"):
                path = folder / "withdrawals" / name / (attempt + ".json")
                require(sha(path) == item["proof_sha256"], "withdrawal proof changed")
                data = read(path)
                q = data["result"]["queue"]
                require(data["claim"] == {k:c[k] for k in ("attempt","job","digest","task","fingerprint")}
                        and data["allocation"] == node["id"] and data["production_sha256"] == policy["production_sha256"]
                        and data["result"]["status"] == "never_started" and q["key"] == attempt
                        and q["state"] == "cancelled" and all(q.get(k) is None for k in ("started","pid","ticks")),
                        "release lacks a bound pre-start cancellation")
                self.record_reconciliation(c, node, data["result"])
            elif status == "failed_with_recoverable_checkpoint":
                path = folder / "failed-attempts" / (attempt + ".json")
                require(sha(path) == item["recovery_sha256"], "crash recovery evidence changed")
                data = read(path)
                require(data["attempt"] == attempt and data["job"] == name and data["allocation"] == node["id"]
                        and data["fingerprint"] == c["fingerprint"] and data["receipt_sha256"] == item["receipt_sha256"]
                        and data["production_sha256"] == policy["production_sha256"]
                        and data["scientific_status"] == "pending_endpoint_evaluation"
                        and {"current","previous"} == set(data["checkpoints"]), "unbound crash recovery record")
                c.update(status="failed", needs_relay=False, recovery_pending=str(path),
                         reason="worker exit " + str(data["exit"]) + ", terminal evaluation pending")
            elif status in {"completed","interrupted"} and item.get("sfs"):
                if attempt not in self.collections:
                    source = dict(c, needs_relay=False, receipt_key="products/receipts/"+attempt+".json",
                                  receipt_sha256=item["receipt_sha256"])
                    pending[attempt] = (c.get("submitted",0), self.collect, (node["prefix"], source, reader))
            else:
                continue
            covered.add(attempt)
        return covered

    def node_receipts(self, node, pending):
        prefix = node["prefix"]
        claims = {a:c for a,c in self.state["attempts"].items() if c["job"] == node["name"]}
        for attempt, claim in claims.items():
            old = claim["row"].get("legacy_id")
            if old not in CANARIES or claim["status"] in {"claimed", "awaiting_submission"}:
                continue
            proof = self.state["canaries"].get(str(old))
            if proof and (proof.get("uri") or proof["attempt"] != attempt):
                continue
            try:
                canary(self.area, self.state, self.region, prefix, claim)
                proof = self.state["canaries"].get(str(old))
                if proof:
                    key = PREFIX + "/first-updates/" + attempt + ".json"
                    self.east.put_file(key, self.area / "attempts" / attempt / "first-update.json", sha256=proof["sha256"])
                    proof["uri"] = self.east.uri(key)
                self.state.get("errors", {}).pop("canary:" + attempt, None)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self.log_error("canary:" + attempt, exc)
        covered = self.released_receipts(node, claims, pending)
        claims = {a:c for a,c in claims.items() if a not in covered}
        if not any(c["status"] in ACTIVE | {"unconfirmed"} or c.get("needs_relay") for c in claims.values()):
            return
        published = {Path(o["key"]).stem for o in self.region.list(prefix + "/products/receipts/") if o["size"]}
        recovered = {Path(o["key"]).stem for o in self.region.list(prefix + "/products/reconciled/") if o["size"]}
        by_key = {t["key"]:t for t in (node["queue"] or {}).get("tasks", [])}
        prestart = self.reconcile_cancelled_cpu(node, claims, by_key, published | recovered)
        for attempt,c in claims.items():
            recovery = "products/reconciled/" + attempt + ".json"
            if attempt in recovered and c.get("receipt_key") != recovery and c["status"] not in {"accepted","interrupted","not_started"}:
                c.update(receipt_key=recovery, status="dispatched", needs_relay=False)
            if attempt in self.collections or attempt in prestart:
                continue
            if attempt in published | recovered and not c.get("needs_relay"):
                if c["status"] in ACTIVE | {"unconfirmed"}:
                    finished=(by_key.get(attempt) or {}).get('finished') or c.get('submitted',0)
                    pending[attempt]=(finished,self.collect,(prefix,dict(c)))
                continue
            q = by_key.get(attempt)
            if node["ready"] and q and q["state"] in {"completed", "failed", "blocked", "cancelled", "unconfirmed"}:
                self.reconcile(attempt, node, c, q)
            elif node["terminal"] and c["status"] in ACTIVE:
                c.update(status="unconfirmed", reason="platform terminal without verified native receipt")

    def reconcile_cancelled_cpu(self, node, claims, by_key, published):
        if not self.local_policy or not node["ready"]:
            return set()
        from tide_cloud_relay import recover_batch
        name = node["name"]
        batch = self.prestart_batches.get(name)
        if batch is not None:
            ids, future = batch
            if not future.done():
                return set(ids)
            del self.prestart_batches[name]
            for key, result in future.result().items():
                if claims[key]["status"] in ACTIVE:
                    self.record_reconciliation(claims[key], node, result)
        entries = []
        for key,c in claims.items():
            q = by_key.get(key, {})
            evidence = c.get("reconciliation", {})
            if ((key in self.local_policy["attempts"] or c.get("rebalance_to") or name in self.state.get("expiring_allocations", {}))
                    and c["status"] in ACTIVE and key not in self.relay_work
                    and key not in published and q.get("state") == "cancelled" and not q.get("started")
                    and not q.get("pid") and not evidence.get("tries")):
                entries.append((dict(c), q))
        entries = entries[:32]
        ids = {c["attempt"] for c,_ in entries}
        if ids:
            self.prestart_batches[name] = (ids, self.background.submit(recover_batch, node, entries))
        return ids

    def reconcile(self, attempt, node, claim, queue_task=None):
        if claim["status"] in {"accepted", "interrupted", "not_started"}:
            self.relay_work.pop(attempt, None)
            return
        now = time.time()
        evidence = claim.setdefault("reconciliation", {"first_terminal":now, "tries":0})
        future = self.relay_work.get(attempt)
        if future is None:
            if (queue_task is None or now-evidence["first_terminal"] < 90 or now < evidence.get("check_after", 0)
                    or len(self.relay_work) >= 2):
                return
            from tide_cloud_relay import recover
            self.relay_work[attempt] = self.background.submit(recover, node, dict(claim), queue_task)
            return
        if not future.done():
            return
        del self.relay_work[attempt]
        try:
            result = future.result()
        except Exception as exc:
            result = {"status":"unavailable", "reason":str(exc)}
        self.record_reconciliation(claim, node, result)

    def record_reconciliation(self, claim, node, result):
        now = time.time()
        evidence = claim.setdefault("reconciliation", {"first_terminal":now, "tries":0})
        evidence.update(tries=evidence["tries"] + 1, last=result, at=now)
        evidence["check_after"] = now + min(600, 30 * evidence["tries"])
        status = result["status"]
        if status == "published":
            claim.update(status="dispatched", needs_relay=False, receipt_key=result["receipt_key"],
                         receipt_sha256=result.get("sha256"))
        elif status == "never_started":
            row = claim["row"]
            prior = list(row.get("unstarted_on", []))
            if node["name"] in prior:
                claim.update(status="unconfirmed", needs_relay=False, reason="repeated pre-start failure on the same allocation")
                self.state["blocked"][row["fingerprint"]] = claim["reason"]
                return
            claim.update(status="not_started", needs_relay=False)
            self.state["retries"][row["fingerprint"]] = {
                **row, "reserved_evaluation_tokens":row.get("reserved_evaluation_tokens", 0) + claim["reserved_evaluation_tokens"],
                "preparation_already_reserved":True, "unstarted_on":[*prior, node["name"]]}
            if claim.get("rebalance_to"):
                self.state["retries"][row["fingerprint"]]["preferred_job"] = claim["rebalance_to"]
        elif status == "incomplete" or (status == "unavailable" and evidence["tries"] >= 3):
            claim.update(status="unconfirmed", reason="native attempt requires evidence reconciliation")
            self.log_error("relay:" + claim["attempt"], RuntimeError(str(result)))

    def log_error(self, key, exc):
        message = f"{type(exc).__name__}: {exc}"
        if self.state.setdefault("errors", {}).get(key) != message:
            print(key, message, flush=True)
        self.state["errors"][key] = message

    def candidates(self, nodes):
        rows = {r["fingerprint"]:r for r in self.initial}
        try:
            from pilotlab.cloud_campaign3 import advance
        except ModuleNotFoundError as exc:
            if exc.name != "pilotlab.cloud_campaign3":
                raise
            advance = None
        catalog = self.area/"campaign/campaign"
        version = (len(self.state["accepted"]), (catalog/"early-control-k8.json").is_file(),
                   (catalog/"early-control-k8-local.json").is_file(),
                   tuple((k,n["ready"],n["terminal"]) for k,n in nodes.items()),
                   int(time.time()//300))
        if advance and self.dag_version != version:
            self.dag = advance(self.area / "campaign", self.area / "initial-tasks.json", self.state["accepted"])
            self.dag_version = version
        for t in self.dag["tasks"]:
            row = normalized(t)
            rows.setdefault(row["fingerprint"], row)
        for fp, retry in self.state["retries"].items():
            if retry.get("early_control_allocations"):
                if fp not in rows:
                    continue
                retry = {**retry, "early_control_allocations": rows[fp].get("early_control_allocations")}
            rows[fp] = retry
        rows = {fp:r for fp,r in rows.items() if r["phase"] != "b_repeat"}
        segmented = (self.area / "campaign/campaign/early-control-full.json").is_file()
        if segmented:
            rows = {fp:r for fp,r in rows.items() if not r["phase"].startswith("b") or
                    r.get("prior_results") or fp in self.state["accepted"]}
        moves = self.area/"relocations/plan.json"
        if moves.exists():
            plan = read(moves)
            require(plan['production_sha256']==self.state['production_sha256'], 'wrong checkpoint relocation plan')
            place_checkpoint_retries(rows, self.state['attempts'], nodes, plan)
        reopen_b_evaluation_blocks(self.state["blocked"], rows)
        self.reconcile_staging_errors(rows, nodes)
        if time.monotonic() >= self.next_work_inventory:
            write(self.area/"work-inventory.json", {"production_sha256":self.state["production_sha256"],
                  "at":time.time(), "rows":rows})
            self.next_work_inventory = time.monotonic() + 120
        if len(self.state["canaries"]) < len(CANARIES):
            rows = {k:r for k,r in rows.items() if r.get("legacy_id") in CANARIES}
        skip = {c["fingerprint"] for c in self.state["attempts"].values() if c["status"] not in {"interrupted","not_started"}}
        skip.update(self.state["blocked"])
        moves=self.state.get("cpu_performance_handoffs",{})
        local_bound={m["fingerprint"] for m in moves.values()}
        ready=[r for k,r in rows.items() if k not in skip]
        # Include in-flight siblings until their result is accepted. Only the last
        # missing seed/recipe releases the next rung of this particular control.
        remaining = Counter(control_rung(r) for r in self.dag["tasks"]
                            if segmented and control_rung(r) and r["fingerprint"] not in self.state["accepted"])
        for i,r in enumerate(ready):
            if segmented and r["phase"] in ("init","preflight","a1","a2","a3"):
                # Unblock the final A match before development gangs use the same available chips.
                r={**r,"priority":stage_a_priority(r, remaining.get(control_rung(r)))}
                if (self.consolidation and r["phase"] == "a3" and
                        control_rung(r) and control_rung(r)[0] in self.consolidation["exclusive_a3_models"]):
                    r.update(priority=max(r["priority"], 1100000),
                             hbm_mib=max(r["hbm_mib"], self.consolidation["exclusive_hbm_mib"]), reserve_chip=True)
                ready[i]=r
            if r["fingerprint"] in local_bound:
                # Wait for East verification of the stopped prefix before admitting its local successor.
                cp=(r.get("resume") or {}).get("sha256")
                if cp and not (self.area/"east-objects"/(cp+".json")).exists():
                    ready[i]=None
                else:
                    ready[i]={**r,"priority":max(priority(r),950000)}
        return mix_stages(sorted((r for r in ready if r), key=lambda r: (-priority(r),r["id"])))

    def reconcile_staging_errors(self, rows, nodes):
        # An input can finish staging while its target node has no dispatch window.
        errors = self.state.get("errors", {})
        delivered = {c["fingerprint"] for c in self.state.get("attempts", {}).values()
                     if c["status"] in ("accepted", "dispatched")}
        for key in tuple(errors):
            kind, _, location = key.partition(":")
            if kind == "input":
                proof = self.area / "other-inputs" / (location + ".json")
                if proof.is_file():
                    info = read(proof)
                    if (info.get("sha256") == location and info.get("key") == object_key(location)
                            and info.get("size", 0) > 0 and info.get("etag")):
                        del errors[key]
                continue
            if kind != "staging":
                continue
            name, _, fp = location.partition(":")
            node = nodes.get(name, {})
            if (self.local_return and node.get("terminal") and self.local_return["retire"].get(name) == node["id"]
                    and (name, fp) not in self.stage_futures and not any(
                        c["job"] == name and c["fingerprint"] == fp for c in self.state["attempts"].values())):
                self.state.setdefault("retired_staging_errors", {})[key] = {
                    "error":errors.pop(key), "allocation":node["id"], "at":time.time()}
                continue
            if fp in delivered and (name, fp) not in self.stage_futures:
                del errors[key]
                continue
            if name not in nodes or fp not in rows or (name, fp) in self.stage_futures:
                continue
            try:
                d, _ = descriptor(self.area, rows[fp], name, "staging-check", self.spec)
                for digest, (size, _) in objects_needed(self.area, d).items():
                    receipt = read(self.area / "staged" / name / digest)
                    if (receipt.get("sha256") != digest or receipt.get("size") != size
                            or receipt.get("key") != nodes[name]["prefix"] + "/inputs/objects/" + digest
                            or not receipt.get("etag")):
                        break
                else:
                    del errors[key]
            except (OSError, ValueError, RuntimeError, KeyError):
                continue

    def inputs(self, expected, available):
        for h, (size, path) in expected.items():
            if h in available:
                continue
            if h in self.hot and self.hot[h]["priority"] < 3:
                return False
            if (self.area / "other-inputs" / (h + ".json")).exists():
                continue
            f = self.input_futures.get(h)
            if f and f.done():
                try:
                    f.result()
                except Exception as exc:
                    self.log_error("input:" + h, exc)
                self.input_futures.pop(h)
            if h not in self.input_futures:
                self.input_futures[h] = self.input_pool.submit(restore_input, self.area, path, h, size, self.east, self.region)
            return False
        return True

    def transport(self, node):
        if (node.get("queue_source") == "job-local runq via maflow SSH" or any(
                c["job"] == node["name"] and c.get("transport") == "ssh" and
                (c.get("last_ingress") or {}).get("status") == "submitted" for c in self.state["attempts"].values())):
            return "ssh"
        cached = self.transport_cache.get(node["id"])
        if cached and time.monotonic() < cached[1]:
            return cached[0]
        # Only a positive machine-authenticated probe selects the private SFS route.
        # A node reachable solely through its job mount can accept native OBS descriptors.
        from tide_cloud_submit import ssh_ready
        mode = "ssh" if ssh_ready(node) else "obs"
        self.transport_cache[node["id"]] = mode, time.monotonic() + 300
        return mode

    def deliver(self, nodes):
        from tide_cloud_submit import refresh_native, submit_batch, submit_native
        self.finish_publications()
        for slot,future in list(self.submissions.items()):
            if not future.done():
                continue
            del self.submissions[slot]
            try:
                reply = future.result()
            except Exception as exc:
                self.log_error("ingress:" + slot[0], exc)
                continue
            self.state.get("errors", {}).pop("ingress:" + slot[0], None)
            for attempt, result in reply.items():
                c = self.state["attempts"][attempt]
                if slot[1] == "refresh":
                    c["last_native_refresh"] = result
                    c["retry_native_after"] = time.time() + 90
                    continue
                if c["status"] != "awaiting_submission":
                    continue
                c["last_ingress"] = result
                if result["status"] == "submitted":
                    c.update(status="dispatched", submitted=time.time())
                elif result["status"] == "rejected":
                    c.update(status="failed", reason=result["reason"])
                else:
                    c["retry_ingress_after"] = time.time() + 20
                    self.transport_cache.pop(nodes[slot[0]]["id"], None)
            write(self.area / "state.json", self.state)
        in_flight = {attempt for _, _, batch in self.submissions for attempt in batch}
        for name,node in nodes.items():
            if not node["ready"]:
                continue
            visible = {task["key"] for task in node["queue"]["tasks"]}
            per_mode = {"ssh":[], "obs":[], "refresh":[]}
            for attempt,c in self.state["attempts"].items():
                if c["job"] != name or attempt in in_flight:
                    continue
                if c.get("transport") == "obs" and c["status"] == "dispatched" and attempt not in visible:
                    if (node.get("queue_source") == "job-local runq via maflow SSH" and
                            time.time() >= c.get("retry_native_after", c["submitted"] + 60)):
                        per_mode["refresh"].append(dict(c))
                    continue
                if c["status"] != "awaiting_submission":
                    continue
                if attempt in visible:
                    c.update(status="dispatched", submitted=time.time())
                elif time.time() >= c.get("retry_ingress_after", 0):
                    per_mode[c["transport"]].append(dict(c))
            for mode,items in per_mode.items():
                slots = (2 if mode == "ssh" else 1) - sum(k[:2] == (name,mode) for k in self.submissions)
                if not items or slots <= 0:
                    continue
                # One slow checkpoint or regional request should hold only its own small batch.
                ordered = sorted(items, key=lambda c:-priority(c["row"]))
                func, args = {"ssh":(submit_batch, (self.area,)), "obs":(submit_native, (self.region,)),
                              "refresh":(refresh_native, (self.area,))}[mode]
                for start in range(0, min(len(ordered), slots*6), 6):
                    batch = ordered[start:start+6]
                    slot = name, mode, tuple(c["attempt"] for c in batch)
                    self.submissions[slot] = self.submission_pool.submit(func, node, batch, *args)

    def finish_publications(self):
        changed = False
        for attempt, future in list(self.publications.items()):
            if not future.done():
                continue
            del self.publications[attempt]
            claim = self.state["attempts"][attempt]
            try:
                publication = future.result()
            except Exception as exc:
                self.log_error("publish:" + attempt, exc)
                continue
            self.state.get("errors", {}).pop("publish:" + attempt, None)
            if claim["status"] == "claimed":
                claim.update(publication)
                self.state["retries"].pop(claim["fingerprint"], None)
                changed = True
        if changed:
            write(self.area / "state.json", self.state)

    def send(self, row, node, available, existing=None):
        error = "dispatch:" + node["name"] + ":" + row["fingerprint"]
        try:
            result = self.send_ready(row, node, available, existing)
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            self.log_error(error, exc)
            return False
        self.state.get("errors", {}).pop(error, None)
        return result

    def send_ready(self, row, node, available, existing):
        fp, name = row["fingerprint"], node["name"]
        if existing in self.publications or len(self.publications) >= PUBLISHERS:
            return False
        count = sum(c["fingerprint"] == fp for c in self.state["attempts"].values())
        attempt = existing or f"r3-{fp}-{count+1}"
        mode = self.state["attempts"][attempt].get("transport") if existing else self.transport(node)
        if not existing and row["backend"] == "cpu" and row["threads"] == 4:
            if row.get("thread_restart_from") and not self.cpu_threads.policy:
                return False
            if self.cpu_threads.policy:
                # Frozen OBS scanners cannot carry runq environment options.
                if mode != "ssh":
                    return False
                row = {**row, "cpu_thread_policy":self.cpu_threads.policy}
        d, plan = descriptor(self.area, row, name, attempt, self.spec)
        objs = objects_needed(self.area, d)
        if not self.inputs(objs, available):
            return False
        staging = {h:entry for h,entry in objs.items() if not (self.area / "staged" / name / h).is_file()}
        if mode == "ssh" and row.get("full_control_wave") and row["phase"] in ("a2", "a3"):
            # The authenticated relay can verify this parent directly from private regional OBS.
            staging = {h:entry for h,entry in staging.items()
                       if not verified_regional_checkpoint(available.get(h), h, entry[0])}
        if staging:
            key = name, fp
            if key not in self.stage_futures and len(self.stage_futures) < 8:
                self.stage_futures[key] = self.stage_pool.submit(
                    stage_objects, self.area, self.region, node["prefix"], staging, name, available)
            return False
        try:
            claim = reserve_claim(self.area, self.east, self.state, row, d, plan, transport=mode)
        except ValueError as exc:
            if str(exc).startswith(("evaluation_token_limit", "preparation_token_limit")):
                self.state["blocked"][fp] = str(exc)
                return False
            raise
        if claim["status"] != "claimed" or claim["job"] != name or claim.get("transport") != mode:
            return False
        self.publications[attempt] = self.publication_pool.submit(
            publish_claim_files, self.area, self.region, self.east, node["prefix"], dict(claim), d, plan)
        return True

    def dispatch(self, nodes, rows):
        for (name,fp), future in list(self.stage_futures.items()):
            if future.done():
                del self.stage_futures[name,fp]
                try:
                    future.result()
                except Exception as exc:
                    self.log_error("staging:" + name + ":" + fp, exc)
                else:
                    self.state.get("errors", {}).pop("staging:" + name + ":" + fp, None)
        available = known_objects(self.area, (read(self.area.parent / "storage/hot-guiyang.json")
                                              if (self.area.parent / "storage/hot-guiyang.json").exists() else {"objects":{}})["objects"])
        if len(self.state["canaries"]) < len(CANARIES):
            common = {}
            for r in self.initial:
                if r.get("legacy_id") in CANARIES:
                    d, _ = descriptor(self.area, r, "prestage", "prestage", self.spec)
                    common.update({h:x for h,x in objects_needed(self.area,d).items() if h in available})
            for name,n in nodes.items():
                active = self.prestage_futures.get(name)
                if active is not None and active.done():
                    try:
                        active.result()
                    except Exception as exc:
                        self.log_error("prestage:" + name, exc)
                    self.prestage_futures.pop(name)
                missing = any(not (self.area / "staged" / name / h).is_file() for h in common)
                if not n["terminal"] and missing and name not in self.prestage_futures:
                    self.prestage_futures[name] = self.background.submit(
                        stage_objects, self.area, self.region, n["prefix"], common, name, available)
        ready = {k:v for k,v in nodes.items() if v["ready"] and k not in self.state["drained"]}
        if not ready:
            return
        next_observation = time.monotonic() + 40
        for a,c in list(self.state["attempts"].items()):
            if (c["status"] == "claimed" and c["job"] in ready
                    and not (self.local_policy and c["backend"]=="cpu" and a in self.local_policy["attempts"])):
                self.send(c["row"], ready[c["job"]], available, a)
        ready = {k:v for k,v in ready.items() if k not in self.state.get("expiring_allocations", {})}
        reserve = 0
        if self.consolidation:
            ready = {k:v for k,v in ready.items() if self.consolidation["keep"].get(k) == v["id"]}
            if self.dag["phase"].startswith("stage-a"):
                reserve = self.consolidation["stage_a_spare_chips"]
        counts, waiting, loads, npu_threads = native_queue_loads(ready, self.state["attempts"], self.cost)
        idle = {name: empty_chip_budgets(node, self.state["attempts"]) for name,node in ready.items()
                if reserve or any(r.get("early_control_allocations") for r in rows)}
        keep_free = {k:len(idle[k])-stage_a_chip_room(n, self.state["attempts"], reserve) for k,n in ready.items()} if reserve else {}
        for row in sorted(rows, key=lambda r: (bool(reserve and r["phase"].startswith("b")), bool(r.get("early_control_allocations")))):
            if time.monotonic() >= next_observation:
                break
            backend = row["backend"]
            # Keep at most one hardware-width wave waiting behind active workers.
            # Longer-running attempts stay on their owner while late nodes can claim unassigned work.
            usable = [k for k,n in ready.items() if waiting[k,backend]
                      < queued_window(n, backend, row["threads"], npu_threads[k])]
            if reserve and backend == "npu" and row["phase"].startswith("b"):
                usable = [k for k in usable if len(idle[k]) > keep_free[k] and idle[k][-1] >= row["hbm_mib"]]
            backfill = row.get("early_control_allocations")
            if backfill and row.get("full_control_wave"):
                usable = [k for k in usable if backfill.get(k) == ready[k]["id"]]
            elif backfill:
                usable = [k for k in usable if backfill.get(k) == ready[k]["id"] and idle[k]
                          and idle[k][-1] >= row["hbm_mib"]]
            if self.local_policy and backend == 'cpu':
                usable = [k for k in usable if k == row.get('cpu_pilot_job')]
            if not usable:
                continue
            usable = [k for k in usable if k not in row.get("unstarted_on", ())] or usable
            if row.get("preferred_job") in usable:
                usable = [row["preferred_job"]]
            if backfill and row.get("full_control_wave") and backend == "npu":
                # Take a measured free chip first. Sharing stays available when
                # no otherwise eligible allocation can start on an empty chip.
                immediate = [k for k in usable if idle.get(k) and idle[k][-1] >= row["hbm_mib"]]
                usable = immediate or usable
            if len(self.state["canaries"]) < len(CANARIES):
                started = [c["job"] for c in self.state["attempts"].values() if c["row"].get("legacy_id") in CANARIES]
                chosen = started[0] if started and started[0] in usable else min(usable, key=lambda k:nodes[k]["platform"].get("started") or 0)
            else:
                chosen = min(usable, key=lambda k:(loads[k,backend], counts[k,backend], k))
            if backfill and not row.get("full_control_wave"):
                # Reserve the empty chip for this attempt. The native scientific request is unchanged.
                row = {**row, "hbm_mib": max(row["hbm_mib"], (idle[chosen][-1] // 1024) * 1024)}
            if self.send(row, ready[chosen], available):
                if idle.get(chosen) and backend == "npu":
                    index = bisect_left(idle[chosen], row["hbm_mib"])
                    if index < len(idle[chosen]):
                        idle[chosen].pop(index)
                counts[chosen,backend] += 1
                waiting[chosen,backend] += 1
                loads[chosen,backend] += self.cost(row)
                self.deliver(nodes)

    def balance_queued(self, nodes, rows):
        from tide_cloud_submit import remote_call
        for name, pending in list(self.withdrawals.items()):
            if pending.done():
                del self.withdrawals[name]
                try:
                    pending.result()
                except Exception as exc:
                    self.log_error("withdraw:" + name, exc)
                else:
                    self.state["errors"].pop("withdraw:" + name, None)
        ready = {k:n for k,n in nodes.items() if n["ready"] and k not in self.state["drained"]
                 and k not in self.state.get("expiring_allocations", {})}
        if len(ready) < 2:
            return
        claims = self.state["attempts"]
        counts = Counter(c["job"] for c in claims.values() if c["backend"] == "npu" and c["status"] in ACTIVE)
        widths = {name:queued_window(node, "npu", 0) for name,node in ready.items()}
        for dest in sorted(ready, key=lambda k:counts[k] / widths[k]):
            node = ready[dest]
            running = sum(q["state"] == "running" and claims.get(q["key"], {}).get("backend") == "npu"
                          for q in node["queue"]["tasks"])
            if counts[dest] > running:
                continue
            free = max(((chip["total"] - chip["used"]) // 2**20 for w in node["queue"]["workers"]
                        for card in w["cards"].values() for chip in card.get("chips", {}).values()
                        if chip["health"] == "OK"), default=0)
            if any(r["backend"] == "npu" and r["hbm_mib"] <= free for r in rows):
                continue
            for name in sorted(ready, key=lambda k:-counts[k] / widths[k]):
                # Equalize live NPU claims per chip. A positive move count
                # avoids oscillation between two nodes with spare HBM.
                moves = (counts[name]*widths[dest] - counts[dest]*widths[name]) // (widths[name]+widths[dest])
                if name == dest or name in self.withdrawals or moves < 1:
                    continue
                waiting = []
                for q in ready[name]["queue"]["tasks"]:
                    c = claims.get(q["key"], {})
                    if (q["state"] != "queued" or q.get("id") is None or q.get("started") or q.get("pid")
                            or c.get("status") != "dispatched" or c["backend"] != "npu" or c["job"] != name
                            or c["row"]["hbm_mib"] > free or dest in c["row"].get("unstarted_on", ())):
                        continue
                    waiting.append((c, q))
                if not waiting:
                    continue
                waiting.sort(key=lambda pair:-priority(pair[0]["row"]))
                batch = []
                for c, q in waiting[:min(widths[dest], moves)]:
                    c["rebalance_to"] = dest
                    item = {k:c[k] for k in ("job","attempt","task","fingerprint","digest")}
                    batch.append({**item, "id":q["id"], "generation":q["generation"]})
                write(self.area / "state.json", self.state)
                self.withdrawals[name] = self.background.submit(remote_call, ready[name], [],
                    files={"action":"withdraw_queued", "items":batch})
                break

    @staticmethod
    def cost(row):
        fraction = max(1/16, row.get("hbm_mib", 0)/(64*1024)) if row["backend"]=="npu" else row["threads"]
        return (row.get("estimated_seconds") or 1800) * fraction

    def observe_local(self):
        raw = local_cpu.queue()
        self.account_queue = raw
        if (self.area/"campaign/campaign/early-control-full.json").is_file():
            for key in local_cpu.withdraw_unstarted_formals(self.area,raw,self.state["attempts"]):
                self.state["attempts"][key].update(status="not_started",reason="segmented_protocol",finished=time.time())
        self.local_snapshot = local_cpu.summary(raw, self.state["attempts"])
        moves = dict(self.state.get("cpu_performance_handoffs",{}))
        if self.local_return:
            moves.update(self.local_return["native"])
        pin_claims = self.state["attempts"]
        if self.stage_a_only:
            pin_claims = {k:c for k,c in pin_claims.items() if local_cpu.stage_a_row(c["row"])}
        pins=local_cpu.pin_dependencies(raw,pin_claims,moves)
        if pins:
            self.state.setdefault("local_dependency_pins",{}).update({str(k):time.time() for k in pins})
            self.local_snapshot=local_cpu.summary(local_cpu.queue(),self.state["attempts"])
        jobs = {j["job_key"]:j for j in raw["jobs"]}
        self.local_finished = {}
        npu_jobs = [{**{k:j.get(k) for k in ("job_key","id","state","physical_card","started","finished")},
                     "task":c["task"], "phase":c["row"]["phase"]} for key,j in jobs.items()
                    if (c:=self.state["attempts"].get(key)) and c["job"] == local_cpu.LOCAL_NPU]
        native_keys = {j["job_key"] for j in npu_jobs}
        other_cards = set()
        for j in raw["jobs"]:
            if j["job_key"] in native_keys or j["state"] not in local_cpu.LIVE:
                continue
            if j.get("physical_card") is not None:
                other_cards.add(j["physical_card"])
            elif str(j.get("target")).startswith("npu:"):
                other_cards.add(int(j["target"][4:]))
        self.local_npu_snapshot = {"site":local_cpu.LOCAL_NPU, "observed_unix":raw["observed_at"],
                                   "counts":dict(Counter(j["state"] for j in npu_jobs)), "jobs":npu_jobs,
                                   "auto_card_limit":raw["limits"]["cards"],
                                   "other_reserved_cards":sorted(other_cards),
                                   "calibration_running":sum((j["job_key"] or "").startswith("sc30-")
                                                             and j["state"]=="running" for j in raw["jobs"])}
        markers = self.state.setdefault("local_first_updates", {})
        for key,c in list(self.state["attempts"].items()):
            if c["job"] not in local_cpu.LOCAL_BACKENDS or c["status"] != "dispatched" or key not in jobs:
                continue
            job = jobs[key]
            try:
                if key not in markers:
                    proof = local_cpu.first_update(self.area,self.east,c,job)
                    if proof:
                        markers[key] = proof
                if job["state"] not in local_cpu.LIVE:
                    self.local_finished[key]=dict(job)
            except (OSError,ValueError,RuntimeError,KeyError) as exc:
                self.log_error("local:"+key,exc)
        if self.handoff_future and self.handoff_future.done():
            try:
                self.handoff_future.result()
                self.state["errors"].pop("cpu-handoff",None)
            except Exception as exc:
                self.log_error("cpu-handoff",exc)
            self.handoff_future = None
        active = [a for a in self.local_policy["attempts"] if self.state["attempts"][a]["status"] in ACTIVE]
        if active and self.handoff_future is None and time.monotonic() >= self.handoff_after:
            from tide_cpu_handoff import apply
            self.handoff_future = self.handoff_pool.submit(apply,self.area,self.local_policy,running=len(markers)>=2)
            self.handoff_after = time.monotonic()+90

    def dispatch_stage_a_npu(self, rows, policy, *, returning=None):
        require(policy["schema"] == "tide-r3-stage-a-local-npu/v1"
                and policy["production_sha256"] == self.state["production_sha256"]
                and policy["host"] == socket.gethostname(), "local NPU placement belongs to another batch or host")
        active = [c for c in self.state["attempts"].values() if c["job"] == local_cpu.LOCAL_NPU and c["status"] in ACTIVE]
        pending = [(c["row"], c["attempt"]) for c in active if c["status"] == "claimed"]
        if rows and len(self.publications) < PUBLISHERS:
            try:
                sample = subprocess.check_output([str(local_cpu.RUNQ), "--json", "devices", "--utilization"], timeout=60)
                occupied = set()
                slots = 0
                if returning is not None:
                    for job in self.account_queue["jobs"]:
                        if job["state"] in local_cpu.LIVE and job["target"].startswith("npu:"):
                            occupied.add(int(job["target"][4:]))
                        if job["state"] in local_cpu.LIVE and job.get("physical_card") is not None:
                            occupied.add(job["physical_card"])
                    slots = self.account_queue["limits"]["cards"] - len(occupied | {c["row"]["local_chip"] for c in active})
                cards = json.loads(sample)["cards"]
                if self.stage_a_only:
                    policy = {**policy,"other_chips":sorted(map(int,cards))}
                placements = local_cpu.stage_a_placements(rows, policy, active, cards, returning=returning,
                                                         occupied=occupied, extra_slots=slots)
                if self.stage_a_only:
                    placements = islice(placements, max(0,slots))
                pending.extend((r, None) for r in placements)
                self.state["errors"].pop("local-npu-devices", None)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.log_error("local-npu-devices", exc)
        self.publish_local(pending)

    def dispatch_local(self, rows):
        slots = self.local_snapshot["cpu_slots"]
        if slots == 0:
            return
        local = [c for c in self.state["attempts"].values() if c["job"] == local_cpu.LOCAL_CPU and c["status"] in ACTIVE]
        candidates = [(c["row"],c["attempt"]) for c in local if c["status"] == "claimed"]
        # The four already profiled A2 attempts gate the longest live subject chain.
        priority_ids = {2197,2198,2199,2200}
        returning = {c["fingerprint"] for c in self.state["attempts"].values() if c.get("initial_handoff")}
        transferred = {c["fingerprint"] for c in self.local_policy["attempts"].values()}
        if self.local_return:
            returned = {c["fingerprint"] for c in self.local_return["native"].values()}
            returning.update(returned)
            transferred.update(returned)
        transferred.update(c["fingerprint"] for c in self.state.get("cpu_performance_handoffs",{}).values())
        def urgent(r):
            return r.get("legacy_id") in priority_ids or r["fingerprint"] in returning
        ready = sorted((r for r in rows if r["backend"] == "cpu"), key=lambda r:(
                       not urgent(r), r["phase"] != "preflight", -priority(r), r["id"]))
        ready = [r for r in ready if urgent(r)] + mix_stages([r for r in ready if not urgent(r)])
        first_formal = next((r["id"] for r in ready if r["phase"] == "b"), None) if not any(
            c["row"]["phase"] == "b" for c in local) else None
        window = max(2,2*slots)
        qualified = len(self.state.get("local_first_updates",{})) >= 2
        if not qualified:
            window = min(window, 4)
        for index, r in enumerate(ready):
            # Every retired cloud CPU request already has a fixed destination.
            # Expose the entire transferred cohort to runq's priority order.
            if index < max(0,window-len(local)) or r["id"] == first_formal or (qualified and r["fingerprint"] in transferred):
                candidates.append((r,None))
        self.publish_local(candidates)

    def publish_local(self, candidates):
        for row,existing in candidates:
            if self.stage_a_only and not local_cpu.stage_a_row(row):
                continue
            if len(self.publications) >= PUBLISHERS:
                break
            if existing and existing in self.publications:
                continue
            try:
                c,d = local_cpu.local_claim(self,row,existing)
                a = c["attempt"]
                self.publications[a] = self.publication_pool.submit(local_cpu.launch,self.area,self.east,dict(c),d)
            except (OSError,ValueError,RuntimeError,KeyError) as exc:
                if str(exc).startswith(("evaluation_token_limit","preparation_token_limit")):
                    self.state["blocked"][row["fingerprint"]] = str(exc)
                else:
                    self.log_error("local-dispatch:"+row["fingerprint"],exc)

    def allocation_handoffs(self, nodes, resources):
        from tide_cpu_handoff import request_exit
        now = time.time()
        if self.closing_times is None or now >= self.refresh_closing_times:
            self.closing_times = handoff_measurements(self.area, self.state)
            self.refresh_closing_times = now + 600
        retiring = self.state.setdefault("expiring_allocations", {})
        windows = {}
        for name,node in nodes.items():
            end = allocation_until(node, self.spec, resources, now)
            if end is None:
                continue
            windows[name] = {"hard_stop_unix":end, "handoff_at":end-self.closing_times["lead_seconds"]}
            requested = self.consolidation and self.consolidation["retire"].get(name) == node["id"]
            if requested or now >= windows[name]["handoff_at"]:
                retiring.setdefault(name,{"job_id":node["id"], "started_handoff":now, **windows[name]})
            if name not in retiring or not node["ready"]:
                continue
            future = self.expiry_futures.get(name)
            if future:
                if not future.done():
                    continue
                del self.expiry_futures[name]
                try:
                    future.result()
                    self.state.get("errors",{}).pop("expiry:"+name,None)
                except Exception as exc:
                    self.log_error("expiry:"+name,exc)
            jobs = {k:[c["task"],c["fingerprint"],c["backend"]] for k,c in self.state["attempts"].items()
                    if c["job"] == name and c["status"] in ACTIVE and
                    (not requested or now >= self.consolidation["finish_before"].get(k, 0))}
            if jobs and now >= self.expiry_next.get(name,0):
                self.expiry_futures[name] = self.handoff_pool.submit(request_exit, self.area/"allocation-handoffs",
                    node,jobs,dict.fromkeys(jobs,True),closing=True)
                self.expiry_next[name] = now+30
        return {"allocations":windows, "retiring":retiring, "measurements":self.closing_times}

    def allocation_retention(self, nodes):
        previous = self.state.get("allocation_retention")
        try:
            policy = snapshot(self.east, RETENTION_KEY)
            if policy is None:
                require(previous is None and not (self.area / "allocation-retention.json").exists(),
                        "retention disappeared from East; an explicit empty policy clears it")
            else:
                validate_retention(policy, self.state["production_sha256"])
                self.state["allocation_retention"] = policy
            self.state.get("errors", {}).pop("allocation-retention", None)
            verified = True
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            self.log_error("allocation-retention", exc)
            policy, verified = previous, False
        requested = (policy or {}).get("jobs", {})
        matched = {name: n["id"] for name, n in nodes.items() if requested.get(name) == n["id"]
                   and not n["terminal"] and name not in self.state["drained"]}
        return {"source": "east:/" + RETENTION_KEY, "verified": verified, "policy": policy, "held": matched}

    def update_completion(self):
        if self.completion_future and self.completion_future.done():
            try:
                self.completion_future.result()
                self.state["errors"].pop("completion-plan",None)
            except Exception as exc:
                self.log_error("completion-plan",exc)
            self.completion_future=None
        if self.completion_future is None and time.monotonic()>=self.next_completion:
            self.next_completion=time.monotonic()+600
            def refresh():
                from tide_completion_plan import refresh as completion_plan
                completion_plan(self.area)
                report = self.area.parent / "stage-ab.html"
                subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("render_r3_schedule.py")),
                                "--control", str(self.area), "--output", str(report)], check=True, timeout=300)
                self.east.put_file(PREFIX+"/control/completion-plan.json",self.area/"completion-plan.json",overwrite=True)
                self.east.put_file(PREFIX+"/reports/stage-ab.html", report, overwrite=True)
                area=REPO/".local/r3-segmented-20261129"
                if (area/"dispatch.json").exists():
                    # Load the experiment's torch modules in a fresh process for the 12 Mi comparison.
                    verifier=Path(__file__).with_name("tide_segmented_formal.py")
                    subprocess.run([sys.executable,"-B",str(verifier),"--area",str(area),"--control",str(self.area)],
                                   check=True,timeout=600)
                    binding=sha(area/"plan.json")
                    self.east.put_file(PREFIX+"/segmented/20261129/"+binding+"/formal-comparison.json",
                                       area/"formal-comparison.json",overwrite=True)
            self.completion_future=self.background.submit(refresh)

    def cpu_performance_handoff(self, nodes, report):
        """Move one proved slow CPU trajectory only when a faster local slot is imminent."""
        if self.cpu_move_future:
            if not self.cpu_move_future.done():
                return
            try:
                self.cpu_move_future.result()
            except Exception as exc:
                self.log_error("performance-handoff",exc)
            else:
                self.state["errors"].pop("performance-handoff",None)
            self.cpu_move_future=None
        moves=self.state.setdefault("cpu_performance_handoffs",{})
        destination=self.local_snapshot or {}
        if (time.monotonic()<self.next_cpu_move or not destination.get("cpu_slots")
                or destination.get("error") or not report):
            return
        claims=self.state["attempts"]
        for key,move in moves.items():
            if claims[key]["status"] in ACTIVE:
                source=key
                break
            # A completed result, or the local worker's verified first update, settles the transfer.
            fp=move["fingerprint"]
            if fp not in self.state["accepted"] and not any(claims[a]["fingerprint"]==fp
                    for a in self.state.get("local_first_updates",{}) if a in claims):
                return
        else:
            wait=report.get("local_next_uncommitted_slot_hours")
            in_place={m["fingerprint"] for m in self.state.get("cloud_cpu_thread_restarts",{}).values()
                      if not m.get("verified_at")}
            policy=getattr(getattr(self,"cpu_threads",None),"policy",None)
            source=next((r["attempt"] for r in report.get("cpu_checkpoint_candidates",[])
                         if r["attempt"] not in moves and claims.get(r["attempt"],{}).get("status")=="dispatched"
                         and claims[r["attempt"]]["fingerprint"] not in in_place
                         and (not policy or claims[r["attempt"]]["row"].get("cpu_thread_policy")==policy)),None)
            if source:
                row=claims[source]["row"]
                room=(destination.get("available_threads",0)>=row["threads"] and
                      destination.get("extra_ram_bytes",0)>=row["ram_mib"]*2**20)
                if not room and (wait is None or wait>0.5):
                    return
        if not source:
            return
        c=claims[source]
        n=nodes.get(c["job"],{})
        if (c["backend"]!="cpu" or c["row"]["phase"]!="b" or not n.get("ready") or
                not any(j["key"]==source and j["state"]=="running" for j in n["queue"]["tasks"]) or
                destination.get("available_ram_bytes",0)<c["row"]["ram_mib"]*2**20):
            return
        if source not in moves:
            moves[source]={"fingerprint":c["fingerprint"],"from":c["job"],"to":local_cpu.LOCAL_CPU,
                           "at":time.time(),"forecast_at":report["at"]}
            write(self.area/"state.json",self.state)
            self.east.put_file(PREFIX+"/control/state.json",self.area/"state.json",overwrite=True)
        from tide_cpu_handoff import request_exit
        folder=self.area/"cpu-performance-handoffs"
        folder.mkdir(mode=0o700,exist_ok=True)
        self.next_cpu_move=time.monotonic()+180
        self.cpu_move_future=self.handoff_pool.submit(request_exit,folder,n,{source:[c["task"],c["fingerprint"],"cpu"]},
                                                     {source:True},closing=False,relocate=True)

    def tick(self):
        self.stage_a_only = stage_a_only(self.area, self.state["production_sha256"])
        require(not self.stage_a_only or self.local_return, "stage-only dispatch requires the local R3 handoff")
        self.spec["jobs"] = registered_jobs(self.area, read(self.area / "payload/production.json"))
        nodes = observe_allocations(self.area, self.spec, self.region, use_terminal_receipts=bool(self.local_return))
        if self.local_policy:
            try:
                self.observe_local()
                self.state["errors"].pop("local-runq", None)
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                self.local_snapshot = {"site":local_cpu.LOCAL_CPU,"cpu_slots":0,"threads":0,"counts":{},"jobs":[],
                                       "observed_unix":time.time(),"error":str(exc)}
                self.log_error("local-runq",exc)
        resources = stage_resource_report(self.area, self.spec, nodes, self.local_snapshot,
                                          getattr(self,"account_queue",None) if self.local_return else None)
        handoffs = self.allocation_handoffs(nodes, resources)
        self.receipts(nodes)
        self.deliver(nodes)
        if self.archive_future is None or self.archive_future.done():
            if self.archive_future is not None:
                try:
                    self.archive_future.result()
                    self.state.get("errors", {}).pop("archive-outputs", None)
                except Exception as exc:
                    self.log_error("archive-outputs", exc)
            self.archive_future = self.background.submit(archive_outputs, self.area, self.east)
        rows = self.candidates(nodes)
        scope_finished = False
        held_candidates = 0
        if self.stage_a_only:
            stage_a_report = self.area / "campaign/campaign/stage-a-report.json"
            scope_finished = stage_a_report.is_file() and read(stage_a_report)["status"] == "passed"
            allowed = [row for row in rows if local_cpu.stage_a_row(row)]
            held_candidates = len(rows) - len(allowed)
            rows = [] if scope_finished else allowed
        if self.science_future is None or self.science_future.done():
            if self.science_future is not None:
                try:
                    self.science_future.result()
                except Exception as exc:
                    self.log_error("publish-science", exc)
            self.science_future = self.background.submit(snapshot_campaign, self.area, self.east)
        prep = preparation_budget(self.state, nodes, time.time())
        if prep["remaining_seconds"] <= 0:
            for row in rows:
                if row["phase"] == "preflight" and row["backend"] == "npu":
                    self.state["blocked"][row["fingerprint"]] = "preparation_device_hour_limit"
            rows = [r for r in rows if r["fingerprint"] not in self.state["blocked"]]
            # The platform continues to serve unrelated workers. Address exactly the
            # preparation cluster key that owns the exhausted experiment budget.
            for registration in prep["registrations"]:
                key = registration["key"]
                if self.state.setdefault("preparation_stops", {}).get(key):
                    continue
                code = ("import json,os,subprocess,sys; "
                        "p=json.load(open(os.environ['MAFLOW_RUNQ_QUEUE_FILE'])); "
                        "subprocess.run([os.environ['MAFLOW_RUNQ'],'cluster','cancel','--shared',p['shared'],"
                        "sys.argv[1]],check=True)")
                ref = "guiyang/" + nodes[registration["job"]]["id"]
                result = subprocess.run([sys.executable, "-B", str(MAFLOW), "job", "exec", ref, "--",
                                         "python3", "-c", code, key], capture_output=True, timeout=90)
                if result.returncode == 0:
                    self.state["preparation_stops"][key] = time.time()
        deadline = resources["deadline_unix"] - time.time()
        cloud_exhausted = resources["remaining_device_seconds"] <= 0
        if deadline > 360 and not self.dag["finished"] and not scope_finished and self.local_return:
            # Preserve the existing project authority and backend. There is no cloud dispatch in this mode.
            returns = {c["fingerprint"]: c for c in self.local_return["native"].values()}
            slots = read(self.area / "local-retirement-20261130/resources.json")
            require(slots["production_sha256"] == self.state["production_sha256"], "different local resource bindings")
            returns = {fp: {**c, **slots["requests"].get(fp, {})} for fp,c in returns.items()}
            retiring = any(self.state["attempts"][a]["status"] in ACTIVE | {"unconfirmed"}
                           for a in self.local_return["native"])
            npu = [r for r in rows if r["backend"] == "npu" and
                   (not retiring or local_cpu.stage_a_row(r) or r["fingerprint"] in returns)]
            if hasattr(self, "account_queue"):
                self.dispatch_stage_a_npu(npu, read(self.area/"stage-a-local-npu.json"), returning=returns)
            self.dispatch_local([r for r in rows if r["backend"] == "cpu"])
        elif deadline > 360 and not self.dag["finished"] and not scope_finished:
            cloud_rows, local_rows = rows, []
            if self.local_policy:
                eligible_nodes = {k:n for k,n in nodes.items() if k not in self.state['drained']
                                  and k not in self.state.get('expiring_allocations',{})}
                retired = {c['fingerprint'] for c in self.local_policy['attempts'].values()}
                if self.consolidation:
                    retired.update(c["fingerprint"] for c in self.state["attempts"].values()
                                   if c["backend"] == "cpu" and c["job"] in self.consolidation["retire"])
                retired.update(c["fingerprint"] for c in self.state.get("cpu_performance_handoffs",{}).values())
                forecast=self.area/"completion-plan.json"
                report=read(forecast) if forecast.exists() else {}
                if (report.get("production_sha256")!=self.state["production_sha256"] or
                        not 0 <= time.time()-report.get("queue_observed",0) <= 1200):
                    report={}
                try:
                    self.cpu_threads.update(self,eligible_nodes,report)
                    self.state["errors"].pop("cpu-thread-policy",None)
                except (KeyError,OSError,RuntimeError,ValueError,http.client.HTTPException) as exc:
                    self.log_error("cpu-thread-policy",exc)
                self.cpu_performance_handoff(nodes,report)
                # Submit NPU claims first so unpublished NPU requests also consume their host threads and RAM.
                npu_rows = [r for r in rows if r["backend"] == "npu"]
                placement = self.area/"stage-a-local-npu.json"
                local_stage_a = placement.is_file()
                if local_stage_a:
                    self.dispatch_stage_a_npu([r for r in npu_rows if local_cpu.stage_a_row(r)], read(placement))
                    npu_rows = [r for r in npu_rows if not local_cpu.stage_a_row(r)]
                if not cloud_exhausted:
                    self.dispatch(nodes, npu_rows)
                available_nodes = eligible_nodes if not cloud_exhausted else {}
                room = cpu_room(available_nodes, self.state["attempts"])
                pending_npu = {r["fingerprint"]:r for r in rows if r["backend"] == "npu"}
                for name, fp in self.stage_futures:
                    if name in room and fp in pending_npu:
                        room[name][1] -= pending_npu[fp]["threads"]
                        room[name][2] -= pending_npu[fp]["ram_mib"]
                local_open=2*self.local_snapshot["cpu_slots"]-sum(c["job"]==local_cpu.LOCAL_CPU and c["status"] in ACTIVE
                                                                 for c in self.state["attempts"].values())
                cloud_rows, local_rows = cpu_routes([r for r in rows if r["backend"] == "cpu"], available_nodes,
                    self.fresh_cloud_cpu, retired, room, report.get("cpu_routes"), local_open,
                    self.state.get("cloud_cpu_thread_restarts"), self.state["attempts"], local_stage_a=local_stage_a)
                cloud_rows.sort(key=lambda r: not bool(r.get("thread_restart_from")))
            if not cloud_exhausted:
                self.dispatch(nodes, cloud_rows)
                self.balance_queued(nodes, rows)
            if self.local_policy:
                self.dispatch_local(local_rows)
        counts = Counter(c["status"] for c in self.state["attempts"].values())
        terminal = not any(counts[k] for k in ACTIVE)
        reason = ("campaign_deadline" if deadline <= 360 else "physical_board_budget" if cloud_exhausted
                  else "completed" if self.dag["finished"] else None)
        if not reason and terminal and not rows and not self.relay_work and not self.collections:
            reason = idle_review_reason(self.dag, self.state, nodes, len(self.spec["jobs"]))
        retention = self.allocation_retention(nodes)
        # A failed policy read postpones discretionary releases until the next verified tick.
        protected = retention["held"] if retention["verified"] else nodes
        surplus = surplus_allocations(nodes, rows, self.state, time.time(), protected)
        for k,n in nodes.items():
            if n["terminal"] or k in self.state["drained"]:
                continue
            if (self.consolidation and self.consolidation["retire"].get(k) == n["id"]
                    and reason not in {"campaign_deadline", "physical_board_budget"}):
                # The native queue can empty before calibration checkpoints or products are verified.
                approval = self.area / "consolidation" / (k + "-release.json")
                if not approval.is_file() or read(approval).get("allocation") != n["id"]:
                    continue
            tail = (self.dag["phase"] == "stage-b-confirmation" and n["ready"] and not rows
                    and not self.dag["blocked"] and not self.relay_work and not self.collections
                    and counts["dispatched"] > 0 and not any(
                        c["job"] == k and (c["status"] in ACTIVE | {"unconfirmed"} or c.get("needs_relay"))
                        for c in self.state["attempts"].values()))
            retired = k in handoffs["retiring"] and not any(
                c["job"] == k and (c["status"] in ACTIVE | {"unconfirmed"} or c.get("needs_relay"))
                for c in self.state["attempts"].values())
            cause = allocation_drain_reason(reason, protected=k in protected, handoff_complete=retired,
                                            tail=tail, surplus=k in surplus)
            if cause:
                self.region.put_bytes(n["prefix"]+"/control/drain-tide.json", wire({"reason":cause}))
                if n["platform"]["phase"].lower() in {"pending", "waiting", "queuing"}:
                    with target_context("guiyang"):
                        stop_ref(n["id"])
                self.state["drained"][k]=cause
        samples = [n["platform_observed_unix"] for n in nodes.values() if n["platform_observed_unix"]]
        snapshot = {"observed_unix":min(samples, default=time.time()), "published_unix":time.time(),
                    "phase":self.dag["phase"], "finished": self.dag["finished"],
                    "selected_subjects":self.dag.get("selected_subjects"), "selected_controls":self.dag.get("selected_controls"),
                    "b_formal":self.dag.get("b_formal", {}),
                    "nodes": nodes, "physical_budget": resources, "counts":dict(counts), "canaries":self.state["canaries"],
                    "pending_candidates":len(rows), "initial_known_tasks":len(self.initial),
                    "native_ready_tasks":len(self.dag["tasks"]), "original_signals":sum(bool(r["resume"]) for r in self.initial), "gate_blockers": self.dag["blocked"], "budget_blockers":self.state["blocked"],
                    "evaluation_budget": evaluation_budget_summary(self.state["budget"]),
                    "preparation_budget":prep, "allocation_handoffs":handoffs, "allocation_retention":retention,
                    "errors":self.state.get("errors",{}), "drained":self.state["drained"]}
        if self.stage_a_only:
            snapshot.update(execution_scope="stage-a-only", stage_a_accepted=scope_finished, held_candidates=held_candidates)
            if scope_finished:
                snapshot["phase"] = "stage-a-complete"
        if self.local_policy:
            snapshot.update(local_cpu=self.local_snapshot, local_first_updates=len(self.state.get("local_first_updates",{})))
            if (self.area/"stage-a-local-npu.json").is_file() or self.local_npu_snapshot.get("jobs"):
                snapshot["local_npu"] = self.local_npu_snapshot
                a_jobs = [j for j in self.local_npu_snapshot.get("jobs", []) if
                          local_cpu.stage_a_row({"id":j["task"], "phase":j["phase"]})]
                snapshot["local_stage_a_npu"] = {**self.local_npu_snapshot, "jobs":a_jobs,
                                                 "counts":dict(Counter(j["state"] for j in a_jobs))}
            if self.local_return:
                snapshot["execution_site"] = "local"
                snapshot["platform_observed_unix"] = min(samples, default=None)
                snapshot["observed_unix"] = self.local_snapshot.get("observed_unix") or snapshot["published_unix"]
            snapshot.update(local_dependency_pins=self.state.get("local_dependency_pins",{}),
                            cpu_performance_handoffs=self.state.get("cpu_performance_handoffs",{}),
                            cloud_cpu_thread_restarts=self.state.get("cloud_cpu_thread_restarts",{}),
                            cloud_cpu_thread_policy=self.cpu_threads.policy)
        if snapshot["b_formal"]:
            snapshot["b_formal"] = {**snapshot["b_formal"], "queues":formal_queue_counts(
                self.state["attempts"], nodes, self.local_snapshot, self.local_npu_snapshot)}
        write(self.area / "state.json", self.state)
        write(self.area / "status.json", snapshot)
        self.update_completion()
        for name in ("state", "status"):
            self.east.put_file(PREFIX + "/control/" + name + ".json", self.area / (name + ".json"), overwrite=True)
        settled = ((self.dag["finished"] or deadline <= 360) and
                   len(nodes) == len(self.spec["jobs"]) and all(n["terminal"] for n in nodes.values()) and
                   terminal and not self.collections and not self.relay_work and
                   all((self.area / "east-objects" / p.name).exists() for p in (self.area / "regional-objects").glob("*.json")))
        if scope_finished and terminal and not self.collections and not self.relay_work:
            self.science_future.result()
            science = read(self.area / "science-snapshot.json")["files"]
            return science.get("stage-a-report.json") == sha(stage_a_report)
        if settled:
            self.science_future.result()
            if self.dag["finished"]:
                final = self.area / "campaign/campaign/report.json"
                require(read(self.area / "science-snapshot.json")["files"].get("report.json") == sha(final),
                        "the final scientific report has not yet been archived")
        return settled


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--checkpoint-cache", type=Path, required=True)
    cli.add_argument("--once", action="store_true")
    args=cli.parse_args(); area=args.control.resolve(); cache=args.checkpoint_cache.resolve()
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (area / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctl=Controller(area, cache)
        while True:
            try:
                end = ctl.tick()
                if args.once or end:
                    break
            except Exception:
                traceback.print_exc()
                if args.once:
                    raise
            time.sleep(15)
