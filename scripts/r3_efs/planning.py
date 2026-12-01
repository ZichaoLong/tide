"""Enumerate the frozen R3 task graph and price explicit scheduling scenarios."""

from collections import Counter, defaultdict
import csv
import math
from statistics import median
import time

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


def forecast(study, checkpoints, chips, speedup, formal_choice, follow, destination=None):
    require(chips and all(c > 0 for c in chips) and math.isfinite(speedup) and speedup > 0, "芯片数和倍率须为正")
    rate_file = study.release / "planning-rates.json"
    require(sha(rate_file) == study.manifest["files"][rate_file.name]["sha256"], "工期参考速率摘要不符")
    rates = read(rate_file)
    status = study.status(checkpoints)
    admitting = not status["final_published"] and not status["draining"] and time.time() < study.data["deadline"]
    frontier = study.ready(readonly=True)
    ready = {w["name"] for w in frontier} if admitting else set()
    current_extensions = {w["model"] for w in frontier if w.get("limit") == FOLLOW}
    seen_names = set(study.seen.values())
    rows, counts = [], defaultdict(Counter)
    reservations = Counter()
    chip_hours = Counter()
    critical = {}
    timing_models = set()
    for mid, model in study.models.items():
        formal = model["binding"]
        dev = model.get("development_binding", formal)
        decision = study.decisions.get(formal, {})
        rule = study.spec(formal)
        planned = (decision["batch"], decision["ranks"]) if decision else (
            (rule["original_batch"], 1) if formal_choice == "original" else max(map(tuple, rule["candidates"])))
        seen_follow = any(f"@{FOLLOW}" in n for n in study.endpoints.get(dev, {}))
        extend = (decision.get("calibration_endpoint") == FOLLOW if decision else
                  follow == "all" or mid in study.representatives or mid in current_extensions or seen_follow)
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
                    included = chosen and (stage != "follow" or extend)
                    start = SCREEN if stage == "follow" else c["start"]
                    dep = f"seg/{b}/{case}@{SCREEN}" if stage == "follow" else parent_id
                    if stage == "new_b":
                        dep += " + recipe/" + formal
                    accepted = study.products.get((b, f"{case}@{limit}"))
                    owner = status["claimed"].get(name, {})
                    state = ("accepted" if "attempt" in accepted else "imported") if accepted else (
                        "blocked" if name in study.blocked else "review" if mid in study.review else
                        "claimed" if owner else "ready" if name in ready else
                        "not_selected" if decision and not included else "waiting")
                    start = max(start, min(limit, owner.get("observed_tokens", 0)))
                    recovery = None
                    if name in seen_names and not accepted:
                        recovery = (study.ledger.inspect(name)[1] or {}).get("recovery")
                    saved = (recovery or {}).get("record") or study.data["paused"].get(b + "/" + case)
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
        screening = max(duration(f"s{i}-prefix", MI) + duration(f"s{i}-g{batch}r{rank}", SCREEN)
                        + duration(f"s{i}-g{batch}r{rank}", FOLLOW) for i in (0, 1) for batch, rank in arms)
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
                         scenario_selected=1, dependency="cohort/all-formals", target_tokens=FORMAL,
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
        if role == "filler" and mid not in study.native and state != "closed":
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
    longest = max(critical, key=lambda m: critical[m][0])
    path_hours = critical[longest][0] + max(v[1] for v in critical.values())
    available_hours = max(0, study.data["deadline"] - time.time()) / 3600
    if destination:
        with destination.open("x", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows)
    return dict(models=len(study.models), task_rows=len(rows), initial_or_current_counts=dict(counts),
                still_to_run=dict(reservations), scenario=dict(formal_choice=formal_choice,
                alternative_speedup=speedup, follow=follow, frozen_choices=len(study.decisions),
                onsite_suffix_rates=len(timing_models)), a3_reference_backends=Counter(r["backend"] for r in rates.values()),
                chip_hours={k:round(v, 2) for k,v in chip_hours.items()}, required_chip_hours=round(required_hours, 2),
                longest_model=longest, critical_path_hours=round(path_hours, 2),
                optimistic_days={n:round(max(required_hours/n, path_hours)/24, 2) for n in chips},
                hours_to_deadline=round(available_hours, 2), critical_path_fits=path_hours <= available_hours,
                average_chips_needed=math.ceil(required_hours / available_hours) if available_hours else None,
                draining=status["draining"], final_published=status["final_published"], deadline=study.data["deadline"])
