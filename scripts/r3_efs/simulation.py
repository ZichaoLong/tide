"""Finite discrete-event replay of recipe dependencies, CPU jobs and instance-local chip groups."""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from itertools import count, cycle
import math

from .policy import CPU, NPU
from .sites import LOCAL

SEAL = "cohort/all-formals"
FINISH = "cohort/all-confirmations"


def jobs_for(rows, owners, policy, with_cpu, saved=None):
    chosen = {
        r["task"]: r
        for r in rows
        if int(r["scenario_selected"])
        and r["scope"] != "filler"
        and float(r["hours"]) > 0
        and r["state"] not in ("accepted", "imported", "excluded", "not_selected", "closed")
    }
    cal, formal = defaultdict(list), []
    for name, r in chosen.items():
        if r["stage"] in ("screen", "follow"):
            cal[r["model"]].append(name)
        elif r["stage"] == "new_b":
            formal.append(name)
    work = {}
    for name, r in chosen.items():
        phase = r["stage"]
        formal_chain = phase in ("new_b", "confirmation") or (phase == "prefix" and "/s2-" in name)
        role = owners[r["model"]] if with_cpu and formal_chain else NPU
        checkpoint = (saved or {}).get(name)
        measured_site = LOCAL if owners[r["model"]] == LOCAL else role
        resolved = policy.resolve(r, measured_site, len(chosen), checkpoint)
        deps = set(r["dependency"].split(" + ")) & chosen.keys()
        if phase == "new_b":
            deps.update(cal[r["model"]])
        if phase == "confirmation" and r["dependency"] in ("", SEAL):
            deps = {SEAL}
        probe = getattr(policy, "forecast_probes", {}).get(name) if measured_site == NPU else None
        if probe:
            deps.discard(probe["predecessor"])
        work[name] = dict(row=r, role=role, shape=resolved, deps=deps, checkpoint=checkpoint, probe=probe)
    work[SEAL] = dict(row=None, role=NPU, deps=set(formal))
    work[FINISH] = dict(
        row=None, role=NPU, deps={SEAL} | {n for n, r in chosen.items() if r["stage"] == "confirmation"}
    )
    return work


def replay(work, policy, chips, sharing, speed, preferred=(), tracked_formals=(), *, serialize_probes=False):
    cfg = policy.config["forecast"]
    events = cfg["capacity_events"]
    maxchips = max([chips, *[e["chips"] for e in events]])
    per = cfg["chips_per_instance"]
    limits = policy.config["sites"]
    cpu_limit = limits[CPU].get("thread_budget") or 160
    cpu_ram = min(cfg["cpu_ram_mib"], limits[CPU].get("ram_mib") or math.inf)
    cpu_workers = limits[CPU].get("worker_limit") or math.inf
    npu_threads = min(cfg["threads_per_instance"], limits[NPU].get("thread_budget") or math.inf)
    npu_ram = min(cfg["ram_mib_per_instance"], limits[NPU].get("ram_mib") or math.inf)
    spans = []
    by_chip = []
    for size in cycle(cfg["instance_chips"] or [per]):
        if len(by_chip) >= maxchips:
            break
        start = len(by_chip)
        stop = min(maxchips, start + size)
        by_chip.extend([len(spans)] * (stop - start))
        spans.append((start, stop))
    node_count = len(spans)
    shapes = {name: j["shape"] for name, j in work.items() if j["row"] is not None}
    # Every chip's active set is updated when its sharing width changes.
    on = [set() for _ in range(maxchips)]
    used_threads = [0] * node_count
    used_ram = [0] * node_count
    used_workers = [0] * node_count
    npu_workers = limits[NPU].get("worker_limit") or math.inf
    used_hbm = [0] * maxchips
    cpu_used = cpu_memory = cpu_count = 0
    active = {}
    completed_shapes = {}
    awaiting = {n: len(j["deps"]) for n, j in work.items()}
    unlock = defaultdict(list)
    for name, j in work.items():
        for d in j["deps"]:
            unlock[d].append(name)
    priority = {m: i for i, m in enumerate(preferred)}
    slots = defaultdict(list)
    q = []
    serial = count()
    done, when, stamp = {}, defaultdict(float), 0.0
    critical_parent = {}
    chip_busy = available_hours = cpu_thread_hours = 0.0
    idle_reasons = Counter()
    count_running = 0
    siblings = defaultdict(set)
    qualified = set()
    measuring = Counter()
    parked_shape = {}
    for name, job in work.items():
        probe = job.get("probe")
        if probe:
            siblings[probe["key"]].add(name)
            if probe["qualified"]:
                qualified.add(probe["key"])
    probe_idle = Counter()
    idle_probe = None

    def push(t, kind, name, version=0):
        heappush(q, (t, next(serial), kind, name, version))

    def saved_cpu_parent(name):
        j = work[name]
        row = j["row"]
        if j.get("checkpoint"):
            return j["checkpoint"]
        if j["role"] != CPU or row["stage"] != "new_b":
            return None
        prefix = row["dependency"].split(" + ")[0]
        if prefix not in completed_shapes:
            return None
        ref = work[prefix]["row"]
        parts = prefix.split("/")
        return dict(
            threads=completed_shapes[prefix]["threads"],
            backend="cpu",
            batch=int(ref["batch"]),
            binding=parts[1] if len(parts) == 3 else None,
            runtime=policy.profiles.get("runtime"),
        )

    def ready(name):
        if work[name]["row"] is None:
            push(stamp, "seal", name)
            return
        j = work[name]
        r = j["row"]
        if r["state"] in ("review", "blocked"):
            return
        s = shapes[name]
        parent = saved_cpu_parent(name) if j["role"] == CPU else None
        if parent:
            s = policy.resolve(r, CPU, 1, parent)
            shapes[name] = s
        n = int(r["ranks"])
        width = s["share_width"] if sharing and j["role"] == NPU else 1
        hbm = s["hbm_mib"]
        p = j.get("probe")
        if p:
            from .hbm import padded
            known = p["key"] in qualified
            cap = cfg["hbm_mib_per_chip"]
            hbm = padded(p["peak"]) if p["qualified"] else max(p["peak"], min(hbm, cap))
            if not known or p["shared_oom"] or hbm > cap:
                width = 1
                hbm = max(p["peak"], min(hbm, cap))
            hbm = max(hbm, p["manual"])
        shape = (j["role"], n, s["threads"], s["ram_mib"], hbm, width)
        order = (*policy.priority(r, priority, policy.mode), -s["estimated_seconds"], name)
        heappush(slots[shape], (order, name))
        if p:
            parked_shape[name] = shape

    def finish(name):
        done[name] = stamp
        for child in unlock.get(name, ()):
            arrival = stamp + (cfg["exchange_hours"] if work[child]["role"] != work[name]["role"] else 0)
            if arrival > when[child] or arrival == when[child] and name > critical_parent.get(child, ""):
                when[child] = arrival
                critical_parent[child] = name
            awaiting[child] -= 1
            if awaiting[child] == 0:
                push(when[child], "ready", child)

    for name, left in awaiting.items():
        if left == 0:
            ready(name)
    for e in events:
        push(e["hour"], "capacity", e["chips"])

    def reschedule(name):
        job = active[name]
        width = len(on[job["ids"][0]]) if job["ids"] else 1
        job["speed"] = speed / (1 + max(0, width - 1) * (cfg["shared_slowdown"] - 1))
        job["at"] = stamp
        job["v"] += 1
        push(stamp + max(0, job["remaining"]) / job["speed"], "end", name, job["v"])

    def advance(name):
        j = active[name]
        j["remaining"] -= max(0, stamp - j["at"]) * j["speed"]
        j["at"] = stamp

    def place(shape, seconds, holds):
        role, n, th, ram, hbm, width = shape
        if role == CPU:
            return (
                ()
                if cpu_used + th <= cpu_limit and cpu_memory + ram <= cpu_ram and cpu_count < cpu_workers
                else None
            )
        for node, (start, end) in enumerate(spans):
            stop = min(end, chips)
            if (
                stop - start < n
                or used_workers[node] >= npu_workers
                or used_threads[node] + th * n > npu_threads
                or used_ram[node] + ram * n > npu_ram
            ):
                continue
            bounded_seconds = seconds * (1 + (width - 1) * (cfg["shared_slowdown"] - 1))
            if node in holds and stamp + bounded_seconds / (3600 * speed) > holds[node]:
                continue
            eligible = []
            for k in range(start, stop):
                occupants = on[k]
                if (
                    used_hbm[k] + hbm <= cfg["hbm_mib_per_chip"]
                    and len(occupants) < width
                    and all(active[o]["width"] > len(occupants) for o in occupants)
                ):
                    eligible.append(k)
            if len(eligible) >= n:
                eligible.sort(key=lambda k: (len(on[k]), k))
                return tuple(eligible[:n])
        # Preserve one prospective start, while estimated short work can backfill it.
        if n > 1 and hbm <= cfg["hbm_mib_per_chip"] and ram * n <= npu_ram and th * n <= npu_threads:
            times = []
            for node, (begin, end) in enumerate(spans):
                span = range(begin, min(chips, end))
                if len(span) < n:
                    continue
                free = sorted(
                    max(
                        (active[i]["at"] + active[i]["remaining"] / active[i]["speed"] for i in on[k]),
                        default=stamp,
                    )
                    for k in span
                )
                if free[n - 1] > stamp:
                    times.append((free[n - 1], node))
            if times:
                t, node = min(times)
                holds[node] = min(holds.get(node, t), t)
        return None

    def schedule():
        nonlocal cpu_used, cpu_count, cpu_memory, count_running, idle_probe
        holds = {}
        heads = [(items[0][0], shape) for shape, items in slots.items() if items]
        heapify(heads)
        cpu_backlog = cpu_count + sum(len(bucket) for sh, bucket in slots.items() if sh[0] == CPU)
        duplicates, blocked = [], []
        second_pass = False
        while heads or duplicates:
            if not heads:
                second_pass = True
                for shape, item in duplicates:
                    heappush(slots[shape], item)
                heads = [(slots[sh][0][0], sh) for sh in {sh for sh, _ in duplicates}]
                heapify(heads)
                duplicates.clear()
            first, shape = heappop(heads)
            if not slots[shape] or slots[shape][0][0] != first:
                continue
            role, n, th, ram, hbm, width = shape
            name = slots[shape][0][1]
            p = work[name].get("probe")
            if p:
                needs_parent = p["predecessor"] in work and p["predecessor"] not in done
                busy_probe = p["key"] not in qualified and measuring[p["key"]] > 0
                must_wait = needs_parent or busy_probe and (serialize_probes or p["guarded"])
                if must_wait or busy_probe and not second_pass and first[1] >= len(priority):
                    bucket = blocked if must_wait else duplicates
                    bucket.append((shape, heappop(slots[shape])))
                    if slots[shape]:
                        heappush(heads, (slots[shape][0][0], shape))
                    continue
            if role == CPU:
                chosen = policy.resolve(work[name]["row"], CPU, cpu_backlog, saved_cpu_parent(name))
                shapes[name] = chosen
                updated = (role, n, chosen["threads"], chosen["ram_mib"], hbm, width)
                if updated != shape:
                    order, entry = heappop(slots[shape])
                    if slots[shape]:
                        heappush(heads, (slots[shape][0][0], shape))
                    heappush(slots[updated], (order, entry))
                    heappush(heads, (slots[updated][0][0], updated))
                    continue
            seconds = shapes[name]["estimated_seconds"]
            ids = place(shape, seconds, holds)
            if ids is None:
                continue
            heappop(slots[shape])
            if p:
                parked_shape.pop(name)
                measuring[p["key"]] += 1
            if slots[shape]:
                heappush(heads, (slots[shape][0][0], shape))
            if role == CPU:
                cpu_used += th
                cpu_memory += ram
                cpu_count += 1
            else:
                node = by_chip[ids[0]]
                used_workers[node] += 1
                used_threads[node] += th * n
                used_ram[node] += ram * n
            touched = {old for k in ids for old in on[k]}
            for old in touched:
                advance(old)
            for k in ids:
                count_running += int(not on[k])
                on[k].add(name)
                used_hbm[k] += hbm
            active[name] = dict(ids=ids, shape=shape, width=width, remaining=seconds / 3600, v=0)
            for old in touched:
                reschedule(old)
            reschedule(name)
        idle_probe = None
        for shape, item in blocked:
            heappush(slots[shape], item)
            name = item[1]
            if idle_probe is None:
                ids = place((*shape[:-1], 1), shapes[name]["estimated_seconds"], dict(holds))
                if ids:
                    idle_probe = (work[name]["row"]["model"], len(ids))

    schedule()
    while q and len(done) < len(work):
        moment = q[0][0]
        dt = moment - stamp
        chip_busy += count_running * dt
        draining = sum(bool(active_on_chip) for active_on_chip in on[chips:]) if events else 0
        capacity = chips + draining
        available_hours += capacity * dt
        idle = max(0, capacity - count_running) * dt
        if idle:
            waiting_chip = any(bucket for shape, bucket in slots.items() if shape[0] == NPU)
            if idle_probe:
                model, count_idle = idle_probe
                attributable = min(idle, count_idle * dt)
                probe_idle[model] += attributable
                idle_reasons["waiting_for_target_hbm_probe"] += attributable
                idle -= attributable
            idle_reasons[
                "instance_shape_or_host_budget" if waiting_chip else "waiting_for_dependencies_or_tail"
            ] += idle
        cpu_thread_hours += cpu_used * dt
        stamp = moment
        changed = False
        while q and q[0][0] <= stamp:
            _, _, kind, name, version = heappop(q)
            if kind == "end":
                if name not in active or active[name]["v"] != version:
                    continue
                job = active.pop(name)
                completed_shapes[name] = shapes[name]
                role, n, th, ram, hbm, _ = job["shape"]
                ids = job["ids"]
                if role == CPU:
                    cpu_used -= th
                    cpu_memory -= ram
                    cpu_count -= 1
                else:
                    node = by_chip[ids[0]]
                    used_workers[node] -= 1
                    used_threads[node] -= th * n
                    used_ram[node] -= ram * n
                touched = set()
                for k in ids:
                    on[k].remove(name)
                    used_hbm[k] -= hbm
                    count_running -= int(not on[k])
                    touched.update(on[k])
                for old in touched:
                    advance(old)
                    reschedule(old)
                p = work[name].get("probe")
                if p:
                    measuring[p["key"]] -= 1
                    row = work[name]["row"]
                    if p["key"] not in qualified and (row["stage"] == "confirmation" or int(row["remaining_train_tokens"]) > 0):
                        qualified.add(p["key"])
                        for sibling in siblings[p["key"]]:
                            old = parked_shape.get(sibling)
                            if old is not None:
                                slots[old] = [item for item in slots[old] if item[1] != sibling]
                                heapify(slots[old])
                                ready(sibling)
                finish(name)
            elif kind == "ready":
                ready(name)
            elif kind == "seal":
                finish(name)
            else:
                chips = name
            changed = True
        if changed:
            schedule()
    remaining = len(work) - len(done)
    last = max(done, key=lambda n: (done[n], n == FINISH, n)) if done else None
    path = []
    while last:
        path.append(last)
        last = critical_parent.get(last)
    widest = max((max(0, min(stop, chips) - start) for start, stop in spans), default=0)
    completed_stages, pending_stages, too_wide = Counter(), Counter(), Counter()
    for name, job in work.items():
        row = job["row"]
        if row is None:
            continue
        if name in done:
            completed_stages[row["stage"]] += 1
        else:
            pending_stages[row["stage"]] += 1
            ranks = int(row["ranks"])
            if (job["role"] == NPU and awaiting[name] == 0 and ranks > widest
                    and row["state"] not in ("blocked", "review")):
                too_wide[ranks] += 1
    result = dict(
        days=None if remaining else round(stamp / 24, 3),
        unfinished=remaining,
        last_completion_days=round(max(done.values(), default=0) / 24, 3),
        completed_tasks_by_stage=dict(completed_stages),
        remaining_tasks_by_stage=dict(pending_stages),
        ready_beyond_instance_width_by_ranks=dict(too_wide),
        blocked_examples=[n for n in work if n not in done and awaiting[n] == 0][:4] if remaining else [],
        last_dependency_chain=path[::-1],
        busy_chip_hours=round(chip_busy, 1),
        unused_chip_hours=round(max(0, available_hours - chip_busy), 1),
        cpu_thread_hours=round(cpu_thread_hours, 1),
        unused_chip_hours_by_reason={k: round(v, 1) for k, v in idle_reasons.items()},
    )
    if tracked_formals:
        milestones = {}
        for row in tracked_formals:
            name = row["task"]
            formal_hours = 0.0 if row["state"] in ("accepted", "imported") else done.get(name)
            milestones[row["model"]] = dict(task=name, batch=int(row["batch"]), ranks=int(row["ranks"]),
                                            days=round(formal_hours / 24, 3) if formal_hours is not None else None)
        result["tracked_formals"] = milestones
    if siblings:
        result["probe_idle_chip_hours_lower_bound"] = round(sum(probe_idle.values()), 4)
        result["probe_idle_by_model_chip_hours"] = {m: round(v, 4) for m, v in probe_idle.most_common() if v}
    return result


def scenarios(rows, owners, policy, chips, preferred=(), interval=True, only_cpu=False, saved=None, track_models=()):
    out = {}
    tracked = [r for r in rows if r["model"] in track_models and r["stage"] == "new_b" and int(r["scenario_selected"])]
    for use_cpu in (True,) if only_cpu else (False, True):
        if use_cpu and not only_cpu and CPU not in owners.values():
            out["cpu+npu"], out["cpu+npu+sharing"] = out["npu"], out["npu+sharing"]
            continue
        work = jobs_for(rows, owners, policy, use_cpu, saved)
        for share in (False, True):
            key = ("cpu+npu" if use_cpu else "npu") + ("+sharing" if share else "")
            results = {}
            for count in chips:
                center = replay(work, policy, count, share, 1.0, preferred, tracked)
                if share and not use_cpu and getattr(policy, "forecast_probes", None):
                    strict = replay(work, policy, count, share, 1.0, preferred, tracked, serialize_probes=True)
                    def difference(before, after):
                        return round(before - after, 3) if None not in (before, after) else None
                    prior = strict.get("tracked_formals", {})
                    center["first_probe_comparison"] = dict(
                        serialized_06_days=strict["days"], independent_07_days=center["days"],
                        days_saved=difference(strict["days"], center["days"]),
                        serialized_idle_chip_hours_lower_bound=strict.get("probe_idle_chip_hours_lower_bound", 0),
                        independent_idle_chip_hours_lower_bound=center.get("probe_idle_chip_hours_lower_bound", 0),
                        formal_days_saved={m: difference(v["days"], center["tracked_formals"][m]["days"])
                                           for m, v in prior.items()})
                if interval:
                    rates = reversed(policy.config["forecast"]["rate_range"])
                    if (
                        not policy.config["forecast"]["capacity_events"]
                        and not policy.config["forecast"]["exchange_hours"]
                    ):
                        # Uniform time scaling preserves dispatch order and the computed resource holds.
                        center["scenario_days_range"] = [
                            round(center["days"] / rate, 3) if center["days"] is not None else None
                            for rate in rates
                        ]
                    else:
                        center["scenario_days_range"] = [
                            replay(work, policy, count, share, rate, preferred)["days"] for rate in rates
                        ]
                results[str(count)] = center
            out[key] = results
    return out
