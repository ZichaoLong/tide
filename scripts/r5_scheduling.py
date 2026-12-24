"""Decode the small per-attempt receipts without assuming a platform preemption reason."""

from collections import Counter
import json
from statistics import median

FLEET = ("at sessions cards idle hosts_free1 hosts_free2 hosts_free4 hosts_free8 ready claimed running "
         "accepted blocked lost_5m pressure poll_p95 writer_p95 idle_to_grant_p95 grant_to_ack_p95 "
         "claim_to_ready_p95").split()
SESSIONS = "first_sample last_sample cards chip program release_reason release_status".split()


def elapsed(a,b):
    if a is not None and b is not None and b>=a:
        return round(b-a,2)


def scheduling_tables(packet):
    stats = packet.get("scheduling", {})
    storage = stats.get("storage", {})
    attempts, waiting, resumes, resize_waits = [], [], [], []
    for key,m in sorted(packet["members"].items()):
        history = m.get("schedule", [])
        if "case" not in m and not history:
            continue
        common = dict(task=key, model=m["case"]["model_id"], stage=m["stage"], group=m["group"])
        if m["state"] in ("pending","opening","claimed","handover","blocked","deferred"):
            waiting.append(dict(common, state=m["state"], generation=m.get("generation",0), priority=m.get("priority"),
                                eligible_since=m.get("eligible_since"),
                                eligible_wait_s=elapsed(m.get("eligible_since"), packet["sampled_at"]),
                                last_observed_reason=stats.get("waiting", {}).get(key, m.get("reason"))))
        capacity = {e["generation"]:e for e in m.get("capacity_failures", ())}
        previous = 0
        for i,a in enumerate(history):
            if a["g"]<=previous or a["g"]>m["generation"]:
                raise ValueError("调度代次乱序 " + key)
            previous = a["g"]
            row = dict(common, **a)
            for why, (n, duration) in row.pop("resize_waits", {}).items():
                resize_waits.append(dict(common, generation=a["g"], cards=a.get("cards"),
                                         reason=why, samples=n, observed_wait_s=duration))
            if a["g"] in capacity:
                event = capacity[a["g"]]
                row.update(oom=event["kind"], tier=event.get("tier"), capacity_mib=event.get("capacity_mib"))
            if a.get("wait_samples"):
                row["sampled_wait_reason"] = max(a["wait_samples"], key=a["wait_samples"].get)
                row["wait_samples"] = json.dumps(a["wait_samples"],sort_keys=True)
            if "victims" in row:
                row["victims"] = json.dumps(row["victims"],sort_keys=True)
            for x,y,name in (("eligible","claimed","queue"),("claimed","granted","handover"),
                             ("granted","ack","grant_to_observed_ack"),("granted","ready","grant_to_ready"),("ready","started","ready_to_start"),
                             ("granted","started","grant_to_start"),("started","ended","running"),
                             ("first","observed","worker_progress")):
                row[name+"_s"] = elapsed(a.get(x),a.get(y))
            # Worker and mount wall clocks can have an unknown relative offset.
            row["start_to_first_cross_clock_s"] = elapsed(a.get("started"),a.get("first"))
            row["lease_loss"] = a.get("reason")=="lost_participant"
            attempts.append(row)
            if not a.get("ended") or a.get("state") in ("accepted","withdrawn"):
                continue
            resumed = next((b for b in history[i+1:] if b.get("started")), {})
            # A new attempt can restart from its accepted parent even without its own checkpoint.
            first = resumed.get("first_step")
            origin = resumed.get("restore", first-1 if first else None) if resumed else a.get("saved")
            # A progress file is sampled. This is only a lower bound on discarded steps.
            redo = max(0,a["step"]-origin) if a.get("step") and origin is not None else None
            resumes.append(dict(common, generation=a["g"], cause=a.get("yield_kind") or a.get("reason"),
                       source_session=a.get("session"), source_cards=a.get("cards"),
                       source_program=a.get("program"), source_executor=a.get("executor"),
                       next_program=resumed.get("program"), next_executor=resumed.get("executor"),
                       phase="after_start" if "started" in a else "before_start",
                       next_generation=resumed.get("g"), next_session=resumed.get("session"),
                       next_cards=resumed.get("cards"), last_observed_step=a.get("step"),
                       restore_generation=resumed.get("restore_g"), selected_restore_step=origin, observed_redo_steps=redo,
                       until_next_start_s=elapsed(a["ended"],resumed.get("started")),
                       still_waiting_s=elapsed(a["ended"],packet["sampled_at"]) if
                       not resumed and m["control"]=="active" and m["state"] in ("pending","opening","claimed","handover") else None))
    handovers = []
    by_id = {(r["task"],r["g"]):r for r in attempts}
    for r in attempts:
        if not r.get("victims"):
            continue
        victims = [by_id.get((key,g),{}) for key,g in json.loads(r["victims"]).items()]
        yielded = [v for v in victims if v.get("yield_step") is not None and v.get("ended")]
        released = max((v["ended"] for v in yielded), default=None) if len(yielded)==len(victims) else None
        handovers.append(dict(task=r["task"], generation=r["g"], via=r.get("via"), victims=len(victims),
                    yielded=len(yielded), granted=r.get("granted"), started=r.get("started"),
                    first_step=r.get("first_step"), outcome=r.get("reason") or r["state"],
                    after_last_yield_s=elapsed(released,r.get("started")),
                    fully_yielded_without_start=bool(released and not r.get("started"))))
    attempts_by_key = {(a["task"],a["g"]):a for a in attempts}
    delays = {(r["task"],r["generation"]):r for r in resumes}

    def enrich(key, rec):
        g = rec["generation"]
        target = attempts_by_key.get((key,g+1), {})
        source = attempts_by_key.get((key,g), {})
        outcome = dict(rec, task=key)
        assessment = outcome.pop("assessment", {})
        if assessment:
            outcome.update({"assessment_"+k if k in outcome else k:v for k,v in assessment.items()})
        preparation = outcome.pop("preparation", {})
        outcome.update({"prepare_"+k:v for k,v in preparation.items()})
        if (rec.get("action","move") == "move" and target.get("via")=="resize"
                and rec.get("outcome") in ("progress","interrupted","unconfirmed")):
            outcome["target_generation"]=target["g"]
            outcome["restore_step"]=target.get("restore")
            delay = delays.get((key,g), {})
            for field in ("observed_redo_steps","until_next_start_s"):
                outcome[field] = delay.get(field)
            def step_s(item):
                steps = (item.get("step") or 0) - (item.get("first_step") or 0) + 1
                if steps>=3 and item.get("first_step") and item.get("compute"):
                    return item["compute"]/steps
            a,b = step_s(source),step_s(target)
            if a and b:
                outcome["compute_speedup"] = round(a/b,3)
                for name in ("prior", "raw", "ratio"):
                    if outcome.get(name):
                        outcome[name + "_relative_error"] = round(outcome[name] * b/a - 1, 4)
                # A counterfactual full-tail gain is not directly observable.
                if outcome.get("remaining_s"):
                    outcome["extrapolated_compute_saving_s"] = round(outcome["remaining_s"]*(1-b/a))
        return outcome

    outcomes = [enrich(key,r) for key,r in stats.get("outcomes",{}).items()]
    actions = [enrich(r["task"],r) for r in stats.get("actions",())]
    evaluations = [dict(row, task=k, generation=g, at=at)
                   for k,(g,at,rows) in stats.get("evaluations",{}).items() for row in rows]
    return dict(attempts=attempts, resumptions=resumes, pending=waiting, handovers=handovers,
                resize_waits=resize_waits, trials=stats.get("trials",[]), resize_outcomes=outcomes,
                resize_comparisons=stats.get("comparisons",[]), resize_actions=actions,
                resize_evaluations=evaluations,
                storage=[{k:v for k,v in storage.items() if k not in ("groups","series")}] if storage else [],
                storage_groups=[dict(cohort=k, **v) for k,v in sorted(storage.get("groups", {}).items())],
                storage_trend=[dict(zip(("at","total","history","older"), row)) for row in storage.get("series",[])],
                supply=[dict(at=at, setting=mode, ready=ready, matched_tasks=n, complete=bool(ok),
                             compute_ms=ms, chip=chip, mode=strategy, idle=idle, usable=usable,
                             matched_cards=matched, largest=largest, held=held)
                        for at,mode,ready,n,ok,ms,rows in stats.get("supply", [])
                        for chip,strategy,idle,usable,matched,largest,held in rows],
                fleet=[dict(zip(FLEET,r)) for r in stats.get("fleet",[])],
                sessions=[dict(session=k,**dict(zip(SESSIONS,r))) for k,r in sorted(stats.get("sessions",{}).items())],
                resizes=[dict(zip(("at","task","generation","phase","before","after"),r)) for r in stats.get("resize",[])])


def summary(tables):
    rows = tables["attempts"]
    if not rows:
        return "尚无派发记录"
    def times(data,key):
        series = sorted(r[key] for r in data if r.get(key) is not None)
        if not series:
            return "缺测"
        return f"{median(series):.0f}/{series[(95*len(series)-1)//100]:.0f}s（{len(series)}次）"
    resumed = tables["resumptions"]
    lost = [r for r in resumed if r["cause"]=="lost_participant"]
    affected = len({r["source_session"] for r in lost if r.get("source_session")})
    kinds = Counter(r["phase"] for r in tables["resizes"])
    hand = tables["handovers"]
    checks = tables.get("trials", [])
    return "\n".join([
        f"派发 {len(rows)} 代，排队中位/P95 {times(rows,'queue_s')}，派单到许可 {times(rows,'grant_to_start_s')}",
        f"失联涉及 {affected} 个会话、{len(lost)} 代，结束到再次获准 {times(lost,'until_next_start_s')}。失联原因需平台证据",
        f"交接 {len(hand)} 次，全部交还后同代未开工 {sum(v['fully_yielded_without_start'] for v in hand)} 次。含仍在交接和已关闭的代次",
        f"各方案末次试跑 {len(checks)} 条，兼容 {sum(t.get('route')=='bridge' for t in checks)} 条，通过 {sum(t['reason']=='ok' for t in checks)} 条，追加首测 {sum(bool(v.get('capacity_extension')) for v in rows)} 代",
        (f"近期扩卡预约 {kinds['reserve']}，请求交还 {kinds['yield']}，已派 {kinds['claimed']}，已推进 {kinds['progress']}，"
         f"整理预备 {kinds['prepare']}，等宽接续已推进 {kinds['relocate_progress']}"
         if tables["fleet"] or kinds else "未带回全站采样和扩卡统计")])
