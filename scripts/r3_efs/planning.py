"""Enumerate the frozen R3 task graph and price explicit scheduling scenarios."""

from collections import Counter, defaultdict
import csv
import math
from statistics import median

from .assets import read, sha
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL
from tide_portable import require


def reference_rates(release, study):
    """Use matched A3 optimizer time and selection time from the two completed seeds."""
    measurements = defaultdict(list)
    evidence = release / "audit/by-sha"
    for entry in read(release / "campaign/campaign/stage-a-report.json")["evidence"]:
        task = read(evidence / entry["task_sha256"])
        if task["phase"] != "a3":
            continue
        mid = task["model_id"]
        body = read(evidence / entry["result_sha256"])
        train, ev = body["training"], body["validation_final"]
        require(body["task_sha256"] == entry["task_sha256"] and body["status"] == "completed"
                and body["model_id"] == mid and task["batch_size"] == study["models"][mid]["original"]
                and min(train["segment_tokens"], train["seconds"]) >= 0 and min(ev["tokens"], ev["seconds"]) > 0,
                "invalid A3 planning observation " + mid)
        tps = train["segment_tokens"] / train["seconds"] if train["seconds"] and train["segment_tokens"] else None
        measurements[mid].append((body["device"].split(":")[0], tps,
                                  ev["tokens"] / ev["seconds"], entry["result_sha256"]))
    rates = {}
    for mid in study["models"]:
        samples = measurements[mid]
        require(len(samples) == 2 and samples[0][0] == samples[1][0], "missing matching A3 seeds " + mid)
        train_rates = [s[1] for s in samples if s[1] is not None]
        rates[mid] = dict(backend=samples[0][0], train_tps=median(train_rates), train_samples=len(train_rates),
                          eval_tps=median(s[2] for s in samples), results=sorted(s[3] for s in samples))
    return rates


def forecast(study, checkpoints, chips, speedup, formal_choice, follow, destination=None, *, rows_out=None, strategy=None,
             assumed_recipes=None):
    require(
        chips and all(c > 0 for c in chips) and math.isfinite(speedup) and speedup > 0, "芯片数和倍率须为正"
    )
    rate_file = study.release / "planning-rates.json"
    require(sha(rate_file) == study.manifest["files"][rate_file.name]["sha256"], "工期参考速率摘要不符")
    rates = read(rate_file)
    assumed = assumed_recipes or {}
    require(assumed.keys() <= study.models.keys(), "预演里没有这些模型 " + ", ".join(sorted(assumed.keys() - study.models.keys())))
    recipe_scenario = {}
    status = study.status(checkpoints)
    if strategy is not None:
        status["strategy"] = strategy
    admitting = not status["final_published"] and not status["draining"]
    frontier = study.ready(readonly=True, strategy=status["strategy"], **({"all_sites": True} if hasattr(study,"exchange") and study.exchange else {}))
    ready = {w["name"] for w in frontier} if admitting else set()
    current_extensions = {w["model"] for w in frontier if w.get("limit") == FOLLOW}
    seen_names = set(study.seen.values())
    rows, counts = [], defaultdict(Counter)
    reservations = Counter()
    chip_hours = Counter()
    critical = {}
    timing_models = set()
    rolling = getattr(study, "rolling_confirmations", False)
    for mid, model in study.models.items():
        formal = model["binding"]
        dev = model.get("development_binding", formal)
        decision = study.decisions.get(formal, {})
        omissions = (decision.get("capacity_exclusions", []) if decision else
                     getattr(study, "capacity_by_model", {}).get(mid, []))
        omitted = {(r["batch"], r["ranks"]): r for r in omissions}
        rule = study.spec(formal)
        seen_follow = any(f"@{FOLLOW}" in n for n in study.endpoints.get(dev, {}))
        extend = (decision.get("calibration_endpoint") == FOLLOW if decision else
                  follow == "all" or mid in study.representatives or mid in current_extensions or seen_follow)
        stage_limit = FOLLOW if extend else SCREEN
        choices = [(rule["original_batch"], 1), *(tuple(p) for p in rule["candidates"]
                   if p[1] <= status["strategy"].get("max_candidate_ranks", p[1])
                   and (tuple(p) not in omitted or omitted[tuple(p)]["limit"] > stage_limit))]
        planned = (decision["batch"], decision["ranks"]) if decision else (
            (rule["original_batch"], 1) if formal_choice == "original" else max(choices))
        if mid in assumed:
            pair = assumed[mid]
            require(pair == (rule["original_batch"], 1) or list(pair) in rule["candidates"],
                    "模型没有登记该 batch/rank " + mid)
            if not decision:
                require(pair in choices, "容量裁决或当前候选宽度已排除该配方 " + mid)
                planned = pair
            recipe_scenario[mid] = dict(requested=pair, effective=planned, frozen=bool(decision))
        times = {}
        ref = rates[mid]
        for b in sorted({dev, formal}):
            spec = study.spec(b)
            for case, c in sorted(spec["cases"].items()):
                if b != (formal if case.startswith("s2-") else dev):
                    continue
                parent = c.get("prefix_case")
                parent_id = f"seg/{b}/{parent}@{MI}" if parent else (c.get("parent") or {}).get("sha256", "")
                kind = c["kind"]
                limits = [SCREEN, FOLLOW] if kind == "development" else [c["target"]]
                for limit in limits:
                    name = f"seg/{b}/{case}@{limit}"
                    stage = "prefix" if kind == "prefix" else "new_b" if kind == "formal" else (
                        "screen" if limit == SCREEN else "follow")
                    chosen = (stage != "new_b" or (c["batch"], c["ranks"]) == planned)
                    included = chosen and (stage != "follow" or extend and len(choices) > 1)
                    if kind == "development" and not spec["candidates"]:
                        included = False
                    skip = omitted.get((c["batch"], c["ranks"])) if stage in ("screen", "follow") else None
                    if skip and skip["limit"] <= limit:
                        included = False
                    else:
                        skip = None
                    start = SCREEN if stage == "follow" else c["start"]
                    dep = f"seg/{b}/{case}@{SCREEN}" if stage == "follow" else parent_id
                    if stage == "new_b":
                        dep += " + recipe/" + formal
                    if (stage in ("screen", "follow") and case.startswith("s1-g")
                            and (mid, c["batch"], c["ranks"]) in getattr(study, "capacity_watch", ())):
                        dep += f" + seg/{b}/s0{case[2:]}@{limit}"
                    trial = getattr(study,'trial',None)
                    if trial and trial.revised and b == trial.binding:
                        dep = trial.dependency(stage,name,dep)
                    accepted = study.products.get((b, f"{case}@{limit}"))
                    owner = status["claimed"].get(name, {})
                    state = ("accepted" if "attempt" in accepted else "imported") if accepted else (
                        skip["kind"] if skip else "blocked" if name in study.blocked else "review" if mid in study.review else
                        "claimed" if owner else "ready" if name in ready else
                        "not_selected" if decision and not included else "waiting")
                    start = max(start, min(limit, owner.get("observed_tokens", 0)))
                    recovery = None
                    if name in seen_names and not accepted:
                        recovery = (study.ledger.inspect(name)[1] or {}).get("recovery")
                    saved = (recovery or {}).get("record") or study.initial_resume(b, case, limit)
                    if saved and saved["tokens"] <= limit:
                        start = max(start, saved["tokens"])
                    todo = 0 if accepted else max(0, limit - start)
                    # A published measured rate is specific to this arm on this site.
                    tps = None
                    if stage == "new_b":
                        arm = f"g{c['batch']}r{c['ranks']}"
                        measured_at = decision.get("calibration_endpoint") or SCREEN
                        paired = [study.endpoints.get(dev, {}).get(f"s{i}-{arm}@{measured_at}") for i in (0, 1)]
                        if all(point and point.get("efs_timing") for point in paired):
                            tps = min(point["rate"] for point in paired)
                        if chosen and decision.get("projected_suffix_hours"):
                            tps = 11 * MI / (decision["projected_suffix_hours"] * 3600)
                        if tps and chosen:
                            timing_models.add(mid)
                    elif kind == "development":
                        record = study.endpoints.get(b, {}).get(case + "@" + str(SCREEN))
                        if record and record.get("efs_timing"):
                            tps = record["rate"]
                    basis = "site_calibration" if tps else "A3_" + ref["backend"]
                    tps = tps or ref["train_tps"] * (speedup if c["batch"] != spec["original_batch"] else 1)
                    hours = (todo / tps + (0 if accepted else c["eval_tokens"] / ref["eval_tps"])) / 3600
                    scope = {"prefix": "required", "screen": "required", "follow": "conditional",
                             "new_b": "one_formal_per_model"}[stage]
                    rows.append(dict(model=mid, family=model["family"], stage=stage, task=name, scope=scope, state=state,
                                     backend="npu", seed=spec["tasks"][c["task"]]["seed"],
                                     scenario_selected=int(included), dependency=dep, target_tokens=limit,
                                     remaining_train_tokens=todo, eval_tokens=c["eval_tokens"], batch=c["batch"],
                                     ranks=c["ranks"], threads_per_rank=c["threads"], ram_mib_per_rank=c["ram_mib"],
                                     hbm_mib_per_rank=c["hbm_mib"], hours=round(hours, 5), train_tps=round(tps, 3),
                                     eval_tps=round(ref["eval_tps"], 3), rate_basis=basis))
                    counts[stage][state] += 1
                    if included:
                        chip_hours[stage] += hours * c["ranks"]
                        reservations[stage] += int(not accepted)
                        times[case, limit] = hours
        def duration(case, limit):
            return times.get((case, limit), 0.0)

        arms = [(rule["original_batch"], 1), *study.spec(dev)["candidates"]]
        screening = 0.0
        for batch, rank in arms:
            watch = (mid, batch, rank) in getattr(study, "capacity_watch", ())
            first = duration("s0-prefix", MI) + duration(f"s0-g{batch}r{rank}", SCREEN)
            second = max(duration("s1-prefix", MI), first if watch else 0) + duration(f"s1-g{batch}r{rank}", SCREEN)
            first += duration(f"s0-g{batch}r{rank}", FOLLOW)
            second = max(second, first if watch else 0) + duration(f"s1-g{batch}r{rank}", FOLLOW)
            screening = max(screening, first, second)
        formal_case = f"s2-g{planned[0]}r{planned[1]}"
        c = rule["cases"][formal_case]
        formal_task = rule["tasks"][c["task"]]
        held_name = "held/" + mid
        held_state = ("accepted" if mid in study.confirmed else "blocked" if held_name in study.blocked else
                      "claimed" if held_name in status["claimed"] else "ready" if held_name in ready else "waiting")
        held_hours = 0 if mid in study.confirmed else (MI // 8) / ref["eval_tps"] / 3600
        chip_hours["confirmation"] += held_hours
        reservations["confirmation"] += int(mid not in study.confirmed)
        counts["confirmation"][held_state] += 1
        rows.append(dict(model=mid, family=model["family"], stage="confirmation", task=held_name, scope="required", state=held_state,
                         backend="npu", seed=formal_task["seed"],
                         scenario_selected=1, dependency=(f"seg/{formal}/{formal_case}@{FORMAL}" if rolling
                                                          else "cohort/all-formals"), target_tokens=FORMAL,
                         remaining_train_tokens=0, eval_tokens=MI // 8, batch=c["batch"], ranks=1,
                         threads_per_rank=c["threads"], ram_mib_per_rank=c["ram_mib"], hbm_mib_per_rank=c["hbm_mib"],
                         hours=round(held_hours, 5), train_tps="", eval_tps=round(ref["eval_tps"], 3),
                         rate_basis="A3_eval_" + ref["backend"]))
        critical[mid] = (max(screening, duration("s2-prefix", MI)) + duration(formal_case, FORMAL), held_hours)
        old = study.data["native"].get(mid, {})
        policy = study.policy[mid]
        role = policy.get("native_role", "imported")
        name = old.get("task")
        if not name:
            name = read(study.release / "audit/by-sha" / study.data["completed"][mid]["result"])["id"]
        state = ("imported" if role == "imported" else "accepted" if mid in study.native else
                 "blocked" if name in study.blocked else "claimed" if name in status["claimed"] else
                 "ready" if name in ready else "closed" if role == "filler" and status["final_published"]
                 else "paused_by_strategy" if role == "filler" and not status["strategy"]["fillers"]
                 else "waiting" if role == "filler" else "excluded")
        hours = 0 if mid in study.native else policy["remaining_hours"]
        native_tokens = FORMAL if mid in study.native else 0
        if old.get("resume"):
            native_tokens = max(native_tokens, old["resume"]["steps"] * rule["original_batch"]
                                * formal_task["sequence_length"])
        visible_tokens = status["claimed"].get(name, {}).get("checkpoint_tokens", 0)
        if name in seen_names and mid not in study.native:
            recovered = (study.ledger.inspect(name)[1] or {}).get("recovery") or {}
            visible_tokens = max(visible_tokens, recovered.get("observation", {}).get("checkpoint", {}).get("tokens", 0))
        native_todo = max(0, FORMAL - max(native_tokens, visible_tokens))
        if visible_tokens > native_tokens and native_tokens < FORMAL:
            hours *= native_todo / (FORMAL - native_tokens)
        if role == "filler" and mid not in study.native and state != "closed" and (status["strategy"]["fillers"] or state == "claimed"):
            reservations["original_b_filler"] += 1
            chip_hours["original_b_filler"] += hours
        counts["original_b"][state] += 1
        native_backend = old.get("backend") or study.data["completed"][mid]["backend"].split(":")[0]
        rows.append(dict(model=mid, family=model["family"], stage="original_b", task=name, scope=role, state=state, scenario_selected=0,
                         backend=native_backend, seed=formal_task["seed"], dependency="", target_tokens=FORMAL,
                         remaining_train_tokens=native_todo, eval_tokens=16384,
                         batch=rule["original_batch"], ranks=1, threads_per_rank=old.get("threads", ""),
                         ram_mib_per_rank=old.get("ram_mib", ""), hbm_mib_per_rank=old.get("hbm_mib", ""),
                         hours=round(hours, 5), train_tps="", eval_tps="", rate_basis="frozen_original_forecast"))
    required_hours = sum(v for k, v in chip_hours.items() if k != "original_b_filler")
    if rolling:
        longest = max(critical, key=lambda m: sum(critical[m]))
        path_hours = sum(critical[longest])
    else:
        longest = max(critical, key=lambda m: critical[m][0])
        path_hours = critical[longest][0] + max(v[1] for v in critical.values())
    if rows_out is not None:
        rows_out.extend(rows)
    if destination:
        with destination.open("x", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows)
    return dict(models=len(study.models), task_rows=len(rows), initial_or_current_counts=dict(counts),
                still_to_run=dict(reservations), scenario=dict(formal_choice=formal_choice,
                alternative_speedup=speedup, follow=follow, frozen_choices=len(study.decisions),
                onsite_suffix_rates=len(timing_models), assumed_recipes=recipe_scenario),
                a3_reference_backends=Counter(r["backend"] for r in rates.values()),
                chip_hours={k:round(v, 2) for k,v in chip_hours.items()}, required_chip_hours=round(required_hours, 2),
                longest_model=longest, critical_path_hours=round(path_hours, 2),
                optimistic_days={n:round(max(required_hours/n, path_hours)/24, 2) for n in chips},
                strategy=status["strategy"], draining=status["draining"], final_published=status["final_published"],
                deadline=None)


def runq_frontier(rows, slowdown):
    """Project-approved ready recipes, for capacity replay at this instant."""
    from .sites import CPU

    tasks = []
    for row in rows:
        if row["state"] != "ready" or not row["assigned_site"]:
            continue
        cpu = row["assigned_site"] == CPU
        variant = dict(id="recipe", backend="cpu" if cpu else "npu", threads=row["request_threads"],
                       ram_mib=row["request_ram_mib"], labels=dict(site=row["assigned_site"]))
        if row["expected_seconds"] > 0:
            variant["seconds"] = row["expected_seconds"]
        if not cpu:
            variant.update(chips=row["ranks"], hbm_mib=row["request_hbm_mib"], max_workers=1)
            if row["chip_mode"] == "shared":
                variant.update(max_workers=row["share_width"], shared_fraction=1 / slowdown)
            else:
                variant["admission"] = dict(observed_process_table=True)
        scope = {k: row[k] for k in ("model", "stage", "seed", "batch", "target_tokens")}
        tasks.append(dict(id=row["task"], family=row["family"], scope=scope, variants=[variant]))
    return dict(schema="runq.workload.v1", id="tide-ready", simulation_only=True, tasks=tasks)


def hybrid_plan(study, checkpoints, args):
    import json
    from copy import copy
    from .policy import CPU, NPU
    from .sites import LOCAL, assignment
    from .simulation import scenarios

    rows = []
    strategy = dict(study.strategy())
    assumed = dict(getattr(args, "assume_recipe", []))
    tracked = set(getattr(args, "track_model", None) or ()) | assumed.keys()
    require(tracked <= study.models.keys(), "预演里没有这些模型 " + ", ".join(sorted(tracked - study.models.keys())))
    rank_override = getattr(args, "max_candidate_ranks", None)
    if rank_override == "wait":
        strategy.pop("max_candidate_ranks", None)
    elif rank_override is not None:
        strategy["max_candidate_ranks"] = int(rank_override)
    report = forecast(
        study, checkpoints, args.chips, args.candidate_speedup, args.formal_choice, args.follow, rows_out=rows,
        strategy=strategy, assumed_recipes=assumed
    )
    if rank_override is not None:
        report["scenario"]["max_candidate_ranks_override"] = rank_override
    policy = study.execution_policy
    owners = study.exchange.current_owners()
    scope = getattr(study.exchange, "scope", None)
    backlog = Counter(owners.values())
    config = policy.config
    policy.mode = strategy["mode"]
    policy.refresh_evidence(study)
    saved = {}
    for w in study.ready(readonly=True, all_sites=True, strategy=strategy):
        previous = study.ledger.head.get(w["name"], (None, None))[1]
        _, parent = policy.work_context(w, study, (previous or {}).get("recovery"))
        if parent:
            saved[w["name"]] = parent
    for row in rows:
        stage = row["stage"]
        if getattr(study,'trial',None):
            row['k1_probe'] = study.trial.revised and row['task'] == study.trial.probe
        formal = stage in ("new_b", "confirmation") or (stage == "prefix" and "/s2-" in row["task"])
        owner = assignment((owners[row["model"]], 0), formal)[0]
        placement = policy.resolve(row, owner, backlog[owner], saved.get(row["task"]))
        dispatchable = not (stage == "original_b" and row["scope"] != "filler")
        if scope:
            row["progress_source"] = "onsite_ledger" if owner == scope["site"] else "peer_unobserved"
        row.update(
            assigned_site=owner if dispatchable else "",
            request_threads=placement["threads"] if dispatchable else 0,
            thread_source=placement["thread_source"] if dispatchable else "",
            request_ram_mib=placement["ram_mib"] if dispatchable else 0,
            request_hbm_mib=placement["hbm_mib"] if dispatchable else 0,
            chip_mode=placement["chip_mode"] if owner != CPU and dispatchable else "",
            share_width=placement["share_width"] if dispatchable else 0,
            site_rate_basis=placement["timing_source"],
            expected_seconds=placement["estimated_seconds"]
            if dispatchable and row["state"] not in ("imported", "accepted", "capacity_oom", "not_tested")
            else 0,
            policy_revision=policy.revision,
        )
    if getattr(args, "runq_frontier", None):
        snapshot = runq_frontier(rows, config["forecast"]["shared_slowdown"])
        with args.runq_frontier.open("x", encoding="utf-8") as file:
            json.dump(snapshot, file, ensure_ascii=False, allow_nan=False)
    if args.tasks_csv:
        with args.tasks_csv.open("x", encoding="utf-8-sig", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0])
            out.writeheader()
            out.writerows(rows)
    if args.tasks_json:
        with args.tasks_json.open("x", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    report["formal_owners"] = dict(backlog)
    report["execution_policy"] = config
    forecast_policy = policy
    if getattr(args, "instances", None):
        # A read-only layout is exact and constant for this replay. Live admission is instance-local.
        forecast_policy = copy(policy)
        forecast_policy.config = {
            **config,
            "forecast": {**config["forecast"], "instance_chips": args.instances, "capacity_events": []},
        }
        report["instance_layout"] = dict(kind="fixed", chips_per_instance=args.instances, total=sum(args.instances))
        report["workload_days_ignoring_placement"] = report.pop("optimistic_days")
    else:
        sim = config["forecast"]
        report["instance_layout"] = dict(kind="assumed_pattern", repeating_instance_sizes=sim["instance_chips"]
                                         or [sim["chips_per_instance"]], capacity_events=sim["capacity_events"])
    local_models = {m for m, role in owners.items() if role == LOCAL}
    target_rows = [r for r in rows if r["model"] not in local_models] if local_models else rows
    if getattr(study.ledger, "target_memory", None):
        from .hbm import forecast_probes
        forecast_policy = copy(forecast_policy)
        forecast_policy.forecast_probes = forecast_probes(study, target_rows)
        tracked.update(strategy["prefer_models"])
        tracked.update(m for m, _ in policy.critical.most_common(5) if m not in local_models)
        report["target_hbm_forecast"] = dict(
            comparison="Same remaining work and instance layout; 06 serialized vs 07 independent exclusive trials.",
            assumptions="One homogeneous target hardware class. Unambiguous site peaks are used. Missing peaks use the frozen HBM reservation as a proxy; a successful full sample is assumed at the end of real training or evaluation. No new OOM or external contention is predicted.",
            attribution="Probe idle chip-hours are lower bounds from immediately placeable waiting groups; model day deltas include the effects of reordered work.")
    placement = getattr(policy, "placement", None)
    if placement:
        # Keep the explicitly named sharing scenario as a counterfactual.
        forecast_policy = copy(forecast_policy)
        forecast_policy.placement = {**placement, "sharing": "share-short"}
        report["target_placement"] = placement
        report["placement_forecast_note"] = "回放比较独占和合格短任务共享；线上空卡优先等待和实例间争领的秒级开销未建模。"
    report["scenarios"] = scenarios(
        target_rows, owners, forecast_policy, args.chips, strategy["prefer_models"], saved=saved, track_models=tracked
    )
    primary = "cpu+npu+sharing" if CPU in owners.values() else "npu+sharing"
    if placement and placement["sharing"] == "exclusive":
        primary = primary.removesuffix("+sharing")
    report["primary_scenario"] = primary
    report["full_batch_days"] = {n: v["days"] for n, v in report["scenarios"][primary].items()}
    if local_models:
        # Ranks must be allocated on a single instance at a single site.
        local_policy = copy(policy)
        local_policy.config = {**config, "forecast": {**config["forecast"], "instance_chips": [4], "capacity_events": []}}
        local_rows = [r for r in rows if r["model"] in local_models]
        local_runs = scenarios(local_rows, dict.fromkeys(local_models, LOCAL), local_policy, [4],
                               strategy["prefer_models"], saved=saved, track_models=tracked & local_models)
        report["target_execution_days"] = report.pop("full_batch_days")
        report["local_npu"] = dict(models=sorted(local_models), chips=4, scenarios=local_runs)
        if scope:
            report["site_execution"] = dict(site=scope["site"], models=len(scope["models"]), observed="onsite_ledger",
                                            peer_progress="unknown", inter_site_dependencies=0,
                                            days=local_runs[primary]["4"]["days"] if scope["site"] == LOCAL
                                            else report["target_execution_days"])
        else:
            report["local_npu"]["comment"] = "Separate four-chip replay; manual exchange and remote cohort wait are excluded."
        report["full_batch_days"] = None
    if args.compare_candidates:
        from .policy import cpu_candidates

        proposed = dict(owners)
        for mid in cpu_candidates(study, policy.rates):
            proposed[mid] = CPU
        report["candidate_scenario"] = {
            "hypothetical": True,
            "formal_owners": dict(Counter(proposed.values())),
            "assumption": "all eligible CPU-origin single-rank models approved and transferred before start",
            "results": scenarios(
                rows,
                proposed,
                forecast_policy,
                args.chips,
                strategy["prefer_models"],
                only_cpu=True,
                saved=saved,
                track_models=tracked,
            ),
        }
    report["estimates"] = (
        "A3 and available site rates; range varies rates, group placement, co-load and transfers per execution policy"
    )
    return report
