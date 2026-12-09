"""Project remaining R3 work from the frozen DAG, live step logs and measured worker capacity."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path
from statistics import median
import time

from tide_cloud_allocation import REPO
from tide_hybrid_forecast import LOCAL, MI, production_windows
from tide_portable import read, require, sha, write
from pilotlab.cloud_campaign3 import qualified_formal_result

ROLES = ("dense_total", "dense_active", "moe_joint")
FORMAL = 12 * MI
HELD_OUT = 131072
ACTIVE = {"claimed", "awaiting_submission", "dispatched", "unconfirmed"}
A_ORDER = ("preflight", "init", "a1", "a2", "a3")


def bound(ref):
    require(sha(ref["path"]) == ref["sha256"], "catalog source digest changed: " + ref["path"])
    return read(ref["path"])


def reference_rates(choice):
    train, evaluation, local_cpu = [], [], []
    for e in choice.get("confirmation", []):
        r = read(e["result_path"])
        if r["status"] != "completed":
            continue
        training = r["training"]
        if training.get("segment_tokens") and r.get("wall_seconds", 0) > 0:
            speed=training["segment_tokens"] / r["wall_seconds"]
            train.append(speed)
            task=read(e["task_path"])
            site=(r.get("execution_runtime") or {}).get("allocation",{}).get("name",LOCAL)
            if task["device"]=="cpu" and site==LOCAL:
                local_cpu.append((task["batch_size"],speed))
        ev = r.get("validation_final", {})
        if ev.get("tokens") and ev.get("seconds", 0) > 0:
            evaluation.append(ev["tokens"] / ev["seconds"])
    return (median(train) if train else None, median(evaluation) if evaluation else None, local_cpu)


def resources_by_site(status, claims):
    pools = {}
    local = status.get("local_cpu", {})
    if "cpu_slots" in local:
        pools[LOCAL, "cpu"] = min(local["cpu_slots"], local["threads"] // 4)
    npu = status.get("local_npu", status.get("local_stage_a_npu", {}))
    if npu.get("site"):
        running_cards = {j["physical_card"] for j in npu.get("jobs", []) if j["state"] == "running"}
        width = len(running_cards)
        if status.get("execution_site") == "local" and "auto_card_limit" in npu:
            width = max(0, npu["auto_card_limit"] - len(npu["other_reserved_cards"]))
        pools[npu["site"], "npu"] = width
    for name, node in status["nodes"].items():
        if not node["ready"]:
            continue
        queue = node["queue"]
        workers = [w for w in queue["workers"] if w.get("state") == "serving"]
        chips = sum(len(c["chips"]) for w in workers for c in w.get("cards", {}).values())
        active = [j for j in queue["tasks"] if j["state"] == "running"]
        occupied = {(j["physical_card"],j["chip"]["physical"]) for j in active if j.get("chip")}
        counts = Counter(claims[j["key"]]["backend"] for j in active if j["key"] in claims)
        # An unoccupied chip provides one initial slot. Shared chips keep their observed production width.
        pools[name, "npu"] = counts["npu"] + max(0, chips-len(occupied))
        host = queue.get("host_admission") or {}
        free = min(host.get("free_cpu_slots", 0), host.get("free_threads", 0) // 4)
        pools[name, "cpu"] = counts["cpu"] + max(0, free)
    return {k: v for k, v in pools.items() if v > 0}


def cpu_times(rows, refs, pools, new_policy=None):
    """Compare local/Guiyang CPU work at the same selected batch, retaining measurement scope."""
    samples=defaultdict(list)
    local_rates={}
    for row in rows:
        if row["backend"]!="cpu" or row["phase"] not in ("a1","a2","a3","b","b_repeat"):
            continue
        matching=[speed for batch,speed in refs.get(row["model"], (None,None,[]))[2] if batch==row["batch"]]
        if not matching:
            continue
        rate=median(matching)
        local_rates[row["id"]]=rate
        window=row.get("last_window") or {}
        if row["speed_source"]=="live_attempt_wall" and window.get("cumulative_wall_seconds",0)>=120:
            samples[row["site"],row.get("cpu_thread_policy")].append(row["tokens_per_second"]/rate)
    ratios={profile:median(values) for profile,values in samples.items()}
    for row in rows:
        bounded = row.get("cpu_thread_policy")
        needs_rate = bounded and row.get("speed_source") != "live_attempt_wall"
        if needs_rate:
            row.update(tokens_per_second=None, hours=None, speed_source="awaiting_bounded_cpu_measurement")
        local=local_rates.get(row["id"])
        if not local:
            continue
        speeds={}
        for site, backend in pools:
            profile = bounded if row["site"] == site else new_policy
            ratio = ratios.get((site, None if site == LOCAL else profile))
            if backend == "cpu" and ratio:
                speeds[site] = local * ratio
        if (LOCAL,"cpu") in pools:
            speeds.setdefault(LOCAL,local)
        if row.get("speed_source")=="live_attempt_wall":
            speeds[row["site"]]=row["tokens_per_second"]
        row["site_hours"]={site:round(row["remaining_tokens"]/rate/3600,4) for site,rate in speeds.items()}
        if row["site"] in speeds and row.get("speed_source")!="live_attempt_wall":
            row.update(tokens_per_second=speeds[row["site"]], hours=row["site_hours"][row["site"]],
                       speed_source="matched_native_A3_adjusted_to_site")
        row["cpu_comparison_basis"]="same selected model/batch native A3, adjusted by live site and thread environment"
        if new_policy and not row["site"]:
            row["route_with_measured_cpu_sites"]=True
    return {(site if policy is None else site+"/bounded-"+policy[:12]):
            {"median_ratio_to_local_A3":v,"matched_rows":len(samples[site,policy]),"policy":policy}
            for (site,policy),v in ratios.items()}


def timeline(work, pools):
    """List-schedule measured work on today's site/backend widths, honoring live owners and predecessors."""
    clocks = {k: [0.] * v for k,v in pools.items()}
    items = {r["id"]: r for r in work}
    ends = {}
    def remaining(row):
        duration = row.get("site_hours", {}).get(row["site"], row["hours"])
        return float("inf") if duration is None else duration
    pinned = sorted((r for r in work if r["state"] == "running"), key=lambda r: (-remaining(r),r["id"]))
    pending = {r["id"] for r in work if r["state"] != "running"}
    def finish(row, owner, slot, start):
        duration = row.get("site_hours", {}).get(owner[0], row["hours"])
        end = start + duration
        row.update(schedule_site=owner[0], wait_hours=round(start, 3), finish_hours=round(end, 3),
                   schedule_slot=slot,scheduled_run_hours=round(duration,3))
        if slot is not None:
            clocks[owner][slot] = end
        ends[row["id"]] = end
    # Do not put an unmeasured live owner or its dependants at time zero.
    occupied = Counter()
    for row in pinned:
        owner = row["site"], row["backend"]
        # When manual jobs exceed the refill limit, the shortest ones finish without replacement.
        slot = occupied[owner] if occupied[owner] < pools.get(owner, 0) else None
        occupied[owner] += 1
        if row["hours"] is None:
            if slot is not None:
                clocks[owner][slot]=float("inf")
            continue
        finish(row, owner, slot, 0.)
    while pending:
        free = {k: min(enumerate(v), key=lambda a:a[1]) for k,v in clocks.items()}
        best = None
        for key in pending:
            row = items[key]
            if row["hours"] is None or row["state"] in ("blocked","unconfirmed") or any(k not in ends for k in row["depends_on"]):
                continue
            release = max((ends[k] for k in row["depends_on"]), default=0.)
            assignment = None
            for owner, (slot, ready) in free.items():
                if ready==float("inf") or owner[1] != row["backend"] or (row["site"] and row["site"] != owner[0]):
                    continue
                if row.get("route_with_measured_cpu_sites") and owner[0] not in row.get("site_hours", {}):
                    continue
                start = max(ready, release)
                duration = row.get("site_hours",{}).get(owner[0],row["hours"])
                # Choose the site with the earliest finish for this job, then start eligible long jobs first.
                order = (start+duration, start, owner, slot)
                if assignment is None or order < assignment:
                    assignment = order
            if assignment:
                _, start, owner, slot = assignment
                order = (start, not bool(row["site"]), row["phase"] not in A_ORDER, -row["hours"], key, owner, slot)
                if best is None or order < best:
                    best = order
        if best is None:
            break
        start, _, _, _, key, owner, slot = best
        pending.remove(key)
        finish(items[key], owner, slot, start)
    return {"makespan_hours":round(max(ends.values(), default=0.), 2), "scheduled":len(ends),
            "unplaced":sorted(items.keys()-ends.keys()), "site_workers":{f"{s}/{b}":n for (s,b),n in pools.items()}}


def build(area, status, state, inventory, queue_states, windows, sample_errors):
    now = time.time()
    root = area / "campaign/campaign"
    refs = read(root / "original-inputs.json")
    require(inventory["production_sha256"] == state["production_sha256"], "work inventory differs from the production release")
    plans = {k:bound(refs[k+"_plan"]) for k in ("primary","deferred")}
    review = bound(refs["review"])
    owners = {m["id"]:group for group,plan in plans.items() for m in plan["subjects"]}
    require(len(owners)==sum(len(p["subjects"]) for p in plans.values())==344, "expected 270+74 distinct subjects")
    selected, profiles = {}, {}
    for group in refs["groups"].values():
        selected.update(bound(group["selected"]))
        profiles.update(bound(group["resources"]))
    selected.update(read(root/"selected.json"))
    profiles.update(read(root/"model-resources.json"))
    carried = bound(review["original_inputs"]["r07_selected"])
    selected.update({k:carried[k] for k,v in review["subjects"].items() if v["mode"]=="carry_recipe"})
    catalog_file = root/"control-catalog.json"
    catalog = read(catalog_file) if catalog_file.exists() else {"models":[], "matches":[]}
    by_role = {(r["subject_id"],r["kind"]):r["control_id"] for r in catalog["matches"]}
    relations = [{"subject":mid,"kind":kind,"control":by_role.get((mid,kind))} for mid in owners for kind in ROLES]
    models = {**owners, **{r["id"]:"control" for r in catalog["models"]}}
    early_file = root/"early-control-full.json"
    if not early_file.exists():
        early_file = root/"early-control-fill.json"
    early_models = set(read(early_file)["admitted"]) if early_file.is_file() else set()
    rates = read(root/"forecast.json").get("rates", {})
    refs_by_model = {mid:reference_rates(value) for mid,value in selected.items() if mid in models}
    claims = state["attempts"]
    live = {}
    for key,c in claims.items():
        if c["status"] in ACTIVE:
            require(c["fingerprint"] not in live, "duplicate active task fingerprint")
            live[c["fingerprint"]] = key
    existing = {**{c["fingerprint"]:c["row"] for c in claims.values()}, **inventory["rows"], **state.get("retries", {})}
    accepted = state["accepted"]
    for fp in set(accepted)-existing.keys():
        e = accepted[fp]
        existing[fp] = {"path":e["task_path"]}
    rows, active_a, formals, confirms = [], defaultdict(list), {}, {}
    train_windows = defaultdict(Counter)
    for fp,row in existing.items():
        task = read(row["path"])
        mid,phase = task["model_id"],task["phase"]
        if mid not in models and (mid not in early_models or phase not in A_ORDER):
            continue
        if phase not in (*A_ORDER,"b","b_confirmation"):
            continue
        if phase in A_ORDER and (mid in selected or fp in accepted):
            continue
        if fp not in accepted and fp not in inventory["rows"] and fp not in live:
            continue
        key = live.get(fp)
        c = claims.get(key,{})
        row = c.get("row", row)
        backend = task["device"].split(":")[0]
        site = c.get("job")
        qstate = queue_states.get(key)
        state_name = ("completed" if fp in accepted else "blocked" if fp in state.get("blocked",{}) else
                      "unconfirmed" if c.get("status")=="unconfirmed" else
                      qstate if qstate in ("running","queued","reserved","starting") else c.get("status","ready"))
        if fp in accepted and not qualified_formal_result(task,read(accepted[fp]["result_path"])):
            state_name="blocked"
        w = windows.get(key) or {}
        good = w.get("finite") and -5 <= now - w["until"] < 900
        target = HELD_OUT if phase=="b_confirmation" else task["target_tokens"]
        base = max(task.get("evaluation_start_tokens",0),
                   ((row.get("resume") or {}).get("steps") or 0)*task["batch_size"]*task["sequence_length"])
        observed = 0 if phase=="b_confirmation" else max(base,w.get("total_tokens",0))
        remaining = 0 if state_name == "completed" else max(0,target-observed)
        rate, eval_rate, _ = refs_by_model.get(mid,(None,None,[]))
        source = "same_model_A3_wall"
        if phase=="b_confirmation":
            rate, source = eval_rate, "same_model_selection_eval_proxy"
        elif good:
            rate = w.get("cumulative_tokens_per_second") or w["tokens_per_second"]
            source = "live_attempt_wall"
            train_windows[site][backend] += 1
        elif row.get("estimated_seconds"):
            rate = (target-task.get("evaluation_start_tokens",0)+2*task["eval_tokens"])/row["estimated_seconds"]
            source = "frozen_request_estimate"
        if not rate:
            rate = rates.get(mid,{}).get("reference_rate")
            source = "profile_rate" if rate else "awaiting_measurement"
        hours = remaining/rate/3600 if rate and rate>0 else None
        # The last training token can precede selection and checkpoint acceptance.
        if state_name != "completed" and good and phase!="b_confirmation" and eval_rate:
            hours += task["eval_tokens"]/eval_rate/3600
        item = dict(id=task["id"], model=mid, phase=phase, seed=task["seed"], batch=task["batch_size"],
            fingerprint=fp, state=state_name, backend=backend, site=site, attempt=key,
            threads=row.get("threads",task["cpu_threads"]), ram_mib=row.get("ram_mib"), hbm_mib=row.get("hbm_mib"),
            target_tokens=target, remaining_tokens=remaining, tokens_per_second=rate, speed_source=source,
            last_window=w or None, hours=round(hours,4) if hours is not None else None, wait_hours=None, depends_on=[])
        if row.get("cpu_thread_policy"):
            item["cpu_thread_policy"]=row["cpu_thread_policy"]
        if state_name == "completed":
            item.update(hours=0.,wait_hours=0.,finish_hours=0.)
        elif phase in A_ORDER:
            active_a[mid].append(item)
        if phase=="b":
            formals[mid]=item
        elif phase=="b_confirmation":
            confirms[task["id"]]=item
        rows.append(item)

    def planned(mid, key, phase, tokens, reference, deps=()):
        rate, eval_rate, _ = refs_by_model.get(mid, (None,None,[]))
        r = rates.get(mid,{})
        source = "same_model_A3_wall"
        if phase=="b_confirmation":
            rate,source = eval_rate,"same_model_selection_eval_proxy"
        elif not rate:
            rate = reference.get("tokens_per_second")
            source = "same_model_current_A_shape"
            if not rate:
                rate = r.get("reference_rate") or profiles.get(mid,{}).get("tokens_per_second")
                source = "provisional_profile_shape"
        row = dict(id=key, model=mid, phase=phase, state="awaiting_dependency", site=None, seed=None, batch=None,
            backend=reference.get("backend") or r.get("backend"), threads=reference.get("threads"),
            ram_mib=reference.get("ram_mib"),hbm_mib=reference.get("hbm_mib"),
            reservation_basis="provisional_until_native_request", target_tokens=tokens, remaining_tokens=tokens,
            tokens_per_second=rate, speed_source=source if rate else "awaiting_measurement",
            hours=round(tokens/rate/3600,4) if rate else None, wait_hours=None, depends_on=list(deps))
        rows.append(row)
        return row

    all_a = {}
    for mid in models:
        current = active_a[mid]
        reference = max(current, key=lambda r:A_ORDER.index(r["phase"]), default={})
        phase = reference.get("phase")
        deps = []
        if mid not in selected:
            # Count conditional successors by the frozen cohort size, never by every losing recipe.
            keep = min(2, len(review["subjects"].get(mid,{}).get("recipes", range(6))))
            for rung in A_ORDER:
                actual = [r for r in current if r["phase"]==rung]
                if actual:
                    for r in actual:
                        r["depends_on"] = list(deps)
                    deps.extend(r["id"] for r in actual)
                elif phase and A_ORDER.index(rung)>A_ORDER.index(phase) and rung in ("a2","a3"):
                    count, tokens = (keep*2, 3*MI//4) if rung=="a2" else (2,MI)
                    future = [planned(mid,f"{mid}/{rung}/conditional-{i+1}",rung,tokens,reference,deps) for i in range(count)]
                    for r in future:
                        r["target_tokens"]=MI if rung=="a2" else 2*MI
                    deps.extend(r["id"] for r in future)
            if not current or (phase in ("preflight","init")):
                # An unresolved capacity/recipe decision leaves part of Stage A unpriced.
                deps.append(mid+"/await_stage_a_requests")
        all_a[mid]=deps
        if mid not in formals:
            formals[mid]=planned(mid,mid+"/formal","b",FORMAL,reference,deps)
            formals[mid]["seed"]=2026112011

    formal_inputs = [r["id"] for r in formals.values() if r["state"]!="completed"]
    if not catalog_file.is_file():
        formal_inputs = ["complete_matched_control_catalog_and_formals"]
    for mid,formal in formals.items():
        key = formal["id"]+"-confirmation"
        if key not in confirms:
            confirms[key] = planned(mid,key,"b_confirmation",HELD_OUT,formal,formal_inputs)
            confirms[key]["seed"] = formal["seed"]
    work = [r for r in rows if r["state"]!="completed"]
    pools=resources_by_site(status,claims)
    cpu_ratios=cpu_times(work,refs_by_model,pools,status.get("cloud_cpu_thread_policy"))
    schedule = timeline(work, pools)
    for row in rows:
        hours = row["hours"]
        if row["state"]=="completed":
            action="reuse_accepted_endpoint"
        elif row["phase"]=="b_confirmation":
            action="fixed_held_out_evaluation"
        elif hours is None:
            action="measure_on_admission"
        elif hours > 72:
            action="critical_path_compare_checkpoint_placement_then_paired_batch"
        else:
            action="fill_on_frozen_recipe"
        row["action"]=action
    formal = list(formals.values())
    durations = sorted(r["hours"] for r in formal if r["hours"] is not None and r["state"]!="completed")
    formal_end = [r["finish_hours"] for r in formal if r.get("finish_hours") is not None]
    summary = dict(subjects=len(owners), selected_subjects=len(set(owners)&set(selected)), independent_controls=len(catalog["models"]),
        unresolved_control_roles=sum(r["control"] is None for r in relations), roles=len(relations), repeat_status="cancelled",
        formal_duration_bands={k:sum(lo<h<=hi for h in durations) for k,lo,hi in (
            ("up_to_24h",-1,24),("24_to_72h",24,72),("72_to_168h",72,168),("above_168h",168,float("inf")))},
        formal_without_rate=sum(r["hours"] is None for r in formal), active_live_rates={k:dict(v) for k,v in train_windows.items()},
        formal_known_schedule_hours=max(formal_end,default=None), formal_without_schedule=sum(r.get("finish_hours") is None for r in formal),
        whole_campaign_estimate_hours=schedule["makespan_hours"] if catalog_file.is_file() and not schedule["unplaced"] else None,
        schedule_basis="constant site concurrency; observed wall speed or proxy; unbound controls and publication latency excluded",
        longest_remaining_formal=sorted(({"model":r["model"],"hours":r["hours"],"site":r["site"],"source":r["speed_source"]}
            for r in formal if r["hours"] is not None), key=lambda r:-r["hours"])[:10])
    per_model={mid:dict(group=group, stage_a_selected=mid in selected, stage_a_pending=all_a[mid],
                   formal=formals[mid]["id"], repeat={"seeds":[],"state":"cancelled"},
                   confirmation_tokens_per_endpoint=HELD_OUT) for mid,group in models.items()}
    routes={r["fingerprint"]:r["schedule_site"] for r in work if r.get("fingerprint") and r.get("site_hours")
            and r.get("schedule_site") and not r["site"]}
    return dict(schema="tide-r3-completion-plan/v1", at=now, production_sha256=inventory["production_sha256"],
                inventory_at=inventory["at"], queue_observed=status["observed_unix"], site_sample_errors=sample_errors,
                summary=summary, models=per_model, control_relations=relations, schedule=schedule, tasks=rows,
                cpu_routes=routes,cpu_site_comparisons=cpu_ratios)


def refresh(area):
    state,status=read(area/"state.json"),read(area/"status.json")
    inventory=read(area/"work-inventory.json")
    states,windows,errors=production_windows(area,status,state["attempts"])
    report=build(area,status,state,inventory,states,windows,errors)
    local_width=report["schedule"]["site_workers"].get(f"{LOCAL}/cpu",0)
    committed=[r for r in report["tasks"] if r["site"]==LOCAL and r["state"]!="completed"
               and not (r["state"]=="running" and r.get("finish_hours") is not None and r.get("schedule_slot") is None)]
    free=[0.] * local_width
    for row in sorted(committed,key=lambda r:(r["state"]!="running",-(r["hours"] or 0))):
        if not free or row["hours"] is None:
            free=[]
            break
        i=free.index(min(free))
        free[i]+=row["hours"]
    wait=min(free) if free else None
    moves=[]
    if wait is not None:
        for row in report["tasks"]:
            local=row.get("site_hours",{}).get(LOCAL)
            current=row["hours"]
            if (row["phase"]=="b" and row["state"]=="running" and row["site"]!=LOCAL and local
                    and row["speed_source"]=="live_attempt_wall" and current>72 and
                    (row["last_window"] or {}).get("cumulative_wall_seconds",0)>=600
                    and current>=2*(local+wait) and current-local-wait>=24):
                moves.append(dict(attempt=row["attempt"],fingerprint=row["fingerprint"],site=row["site"],
                                  cloud_hours=current,local_hours=local,time_saved_hours=current-local-wait))
    report.update(local_next_uncommitted_slot_hours=wait,
                  cpu_checkpoint_candidates=sorted(moves,key=lambda r:-r["time_saved_hours"]))
    report["subject_formal_cpu_move_scenario"]=move_scenario(report,local_width)
    write(area/"completion-plan.json", report)
    return report


def move_scenario(report,width):
    """Price a finite alternative using real local slots after the already scheduled work on each."""
    lanes=[0.] * width
    ends={}
    for row in report["tasks"]:
        if row["phase"]=="b" and report["models"][row["model"]]["group"]!="control" and row.get("finish_hours") is not None:
            ends[row["model"]]=row["finish_hours"]
        if row.get("schedule_site")==LOCAL and row.get("schedule_slot") is not None:
            i=row["schedule_slot"]
            lanes[i]=max(lanes[i],row["finish_hours"])
    original=max(ends.values(),default=None)
    cases={r.get("attempt"):r for r in report["tasks"] if r.get("attempt")}
    transfers=[]
    for candidate in report["cpu_checkpoint_candidates"]:
        if not lanes:
            break
        i=lanes.index(min(lanes))
        wait=lanes[i]
        row=cases[candidate["attempt"]]
        if row["model"] not in ends:
            continue
        # While waiting the original owner still trains at the sampled rate.
        fraction=max(0.,1-wait/candidate["cloud_hours"])
        finish=wait+fraction*candidate["local_hours"]
        if finish<candidate["cloud_hours"]:
            ends[row["model"]]=lanes[i]=finish
            transfers.append(dict(model=row["model"],move_after_hours=round(wait,2),finish_hours=round(finish,2)))
    return dict(priced_subjects=len(ends),current_placement_hours=original,
                projected_latest_hours=round(max(ends.values()),2) if ends else None,transfers=transfers,
                scope="subject formal endpoints only; current sustained speeds, local slots after known assignments, excluding transfer latency")


if __name__=="__main__":
    import json
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control",type=Path,default=REPO/".local/modelarts-r3/control")
    print(json.dumps(refresh(cli.parse_args().control)["summary"],ensure_ascii=False,indent=2))
