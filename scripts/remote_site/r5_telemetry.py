"""Small observations for the field and the offline client. No scheduling authority here."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import time


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def session(owner):
    return hashlib.sha256(owner.encode()).hexdigest()[:12] if owner else None


def when(t):
    return round(t, 2) if t else None


def short_reason(value):
    if not value:
        return None
    if len(value) <= 48 and value.replace("_", "").isalnum():
        return value
    return "other_error"


def short_commit(value):
    return value[:12] if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40,64}", value) else None


def generation_rows(j, key, revision):
    """One bounded record per actual attempt. Read only through the snapshot's head."""
    rows = {}
    for number in range(1, revision + 1):
        row = read(j.file(key, number))
        if row.get("task") != key or row.get("revision") != number:
            raise ValueError(f"缺少调度修订 {key} {number}")
        g = row["generation"]
        if not g:
            continue
        mode = row["state"]
        if g not in rows and mode not in ("claimed", "handover"):
            continue
        if mode in ("claimed", "handover"):
            d = row["decision"]
            parts = row["parts"]
            if g not in rows:
                if rows:
                    previous = rows[max(rows)]
                    if "ended" not in previous:
                        previous.update(ended=when(row["at"]), state="transferred", reason="queued_transfer")
                cp = row.get("checkpoint") or {}
                source = None
                if cp.get("manifest"):
                    source = int(Path(cp["manifest"]).parts[-4])
                    if not 0 < source < g:
                        raise ValueError("检查点来源代次异常 " + key)
                rows[g] = dict(g=g, eligible=when(d.get("eligible_at")), claimed=when(row["claimed_at"]),
                    restore=cp.get("step"), restore_g=source, priority=row.get("priority_at_claim"),
                    capacity_basis=d.get("capacity_basis") if d.get("capacity_basis") != "initial" else None,
                    revision=row.get("plan_at_claim"), prefer=d.get("preferred"), basis=d.get("basis"),
                    predicted=when(d.get("seconds")), via="resize" if d.get("resize") else
                    d.get("recall") or ("transfer" if row.get("from_owner") else
                    "loan" if row.get("loan") else "normal"))
                if d.get("capacity_extension"):
                    rows[g]["capacity_extension"] = True
                if d.get("mature_extension"):
                    rows[g]["mature_extension"] = True
                if d.get("manual_extension"):
                    rows[g]["manual_extension"] = True
                if d.get("resize_trigger"):
                    rows[g]["resize_trigger"] = d["resize_trigger"]
                if d.get("resize_mode"):
                    rows[g]["resize_mode"] = d["resize_mode"]
                if d.get("resize_for"):
                    rows[g]["resize_for"] = d["resize_for"]
            if row.get("victims"):
                rows[g]["victims"] = row["victims"]
            # R5 uses one host per generation. Its queue may outlive an update.
            labels = parts[0].get("labels", {}) if len(parts) == 1 else {}
            version = str(labels.get("program", ""))
            rows[g].update(session=session(row["owner"]), variant=row["variant"],
                           worker_program=int(version) if re.fullmatch("[1-9][0-9]{0,8}", version) else None,
                           executor=short_commit(labels.get("executor")),
                           chip_capacity_mib=labels.get("chip_capacity_mib"),
                           peers=max((p.get("peers") for p in parts if p.get("peers") is not None), default=None),
                           cards=sum(len(p.get("slots", ())) for p in parts), state=mode,
                           chip=parts[0].get("labels", {}).get("chip_model"))
            if mode == "claimed":
                rows[g].setdefault("granted", when(row["at"]))
        elif g in rows and mode == "running":
            rows[g].update(started=when(row["started_at"]), state=mode,
                           ready=when(row.get("ready_seen_at")), ack=when(row.get("grant_seen_at")))
        elif g in rows and "ended" not in rows[g]:
            rows[g].update(ended=when(row["at"]), state=mode,
                           reason=short_reason(row.get("reason")), saved=(row.get("checkpoint") or {}).get("step"))
    for g, item in rows.items():
        area = j.attempt(dict(task=key, generation=g))
        # Only export and explicit task detail read receipts. Never infer the program that
        # actually started from the worker or from the current installation.
        app = read(area / "application-r0.json") if "started" in item else {}
        if app:
            if (app.get("task"), app.get("generation"), app.get("rank"), app.get("variant")) != (
                    key, g, 0, item["variant"]):
                raise ValueError(f"开工回执与代次不同 {key} g{g}")
            revision_id = app.get("revision")
            if type(revision_id) is int and revision_id > 0:
                item["program"] = revision_id
            item["program_runq"] = short_commit(app.get("runq_commit"))
        progress = read(area / "progress-r0.json")
        if progress:
            item.update(first=when(progress.get("first_at")), first_step=progress.get("first_step"),
                        observed=when(progress.get("at")), step=progress.get("step"),
                        compute=when(progress.get("compute_s")))
        if item.get("ended") and item.get("state") != "accepted":
            ack = read(area / "yield-ack.json")
            if ack:
                item["yield_kind"] = ack["request"].get("kind", "loan")
                item["yield_step"] = int(ack["manifest"].split("/")[-2])
        if item.get("ended") and item["state"] == "accepted":
            item.pop("saved", None)  # previous recovery, not this generation's last save
    return [{k:v for k,v in row.items() if v is not None} for row in rows.values()]


def attempt_history(state, attempts, key, revision, generation=None):
    """For explicit task detail only. No Journal constructor or controller writes."""
    token = hashlib.sha256(key.encode()).hexdigest()

    class Files:
        def file(self, name, number):
            return state / "transitions" / f"{token}.{number}"

        def attempt(self, head):
            return attempts / token / str(head["generation"])

    files = Files()
    rows = generation_rows(files, key, revision)
    head = read(files.file(key, revision))
    failures = {e["generation"]: e for e in head.get("capacity_failures", [])}
    scopes = {}
    for item in rows:
        failure = failures.get(item["g"])
        if failure:
            item["oom"] = failure["kind"]
            labels = failure.get("labels")
            if labels:
                item["failure_environment"] = scopes.setdefault(json.dumps(labels, sort_keys=True), len(scopes)+1)
    return [r for r in rows if generation is None or r["g"] == generation]


def display_history(rows):
    if __package__:
        from .panel_table import table
    else:
        from panel_table import table
    reasons = {"lost_participant":"失联", "lost_session":"失联", "queued_transfer":"排队转交",
               "capacity_exhausted":"显存阻塞", "coordinator_start_timeout":"开工超时",
               "oom":"显存不足", "unobserved_oom":"显存缺测", "contended_oom":"同卡争用",
               "running":"运行", "claimed":"已领", "handover":"交接", "accepted":"通过",
               "cooperative_yield":"合作交还"}
    basis = {"same_scope":"同环境", "task_history":"跨环境继承", "reserve_last":"保留末档",
             "larger_device":"较大卡回探", "operator_floor":"重派下限"}
    moves = {"direct":"跨实例扩卡", "local":"原地扩卡", "compact":"整理后扩卡", "relocate":"等宽接续"}
    lines = [("代次", "方案", "卡型/MiB", "实例/训练", "恢复/进度", "结果", "显存环境", "选档依据", "接续方式")]
    for r in rows:
        reason = r.get("oom") or r.get("reason") or r["state"]
        how = moves.get(r.get("resize_mode"), "扩卡" if r.get("via")=="resize" else "-")
        how = {"operator":"指定", "surplus":"空组充裕提前"}.get(r.get("resize_trigger"), "") + how
        admission = ("指定增额" if r.get("manual_extension") else "追加首测" if r.get("capacity_extension")
                     else basis.get(r.get("capacity_basis"),"-"))
        lines.append((f"g{r['g']}", r["variant"], f"{r.get('chip','?')}/{r.get('chip_capacity_mib','?')}",
                      f"{r.get('worker_program','?')}/{r.get('program','?')}",
                      f"{r.get('restore','-')}/{r.get('step','?')}", reasons.get(reason,reason),
                      r.get("failure_environment","-"), admission, how))
    table(lines)
    print("恢复/进度为恢复步和 rank 0 观测步。? 表示缺读数。显存环境按本任务失败时的整组标签编号。")


def display_trials(row):
    if __package__:
        from .panel_table import table
    else:
        from panel_table import table
    lines = [
        ("源代", "试跑", "接收实例版", "卡型", "卡数", "恢复步", "测量步数", "峰值MiB", "折后倍速", "结果")
    ]
    for v in row.get("trials", ()):
        lines.append(
            (
                f"g{v['generation']}",
                "兼容" if v.get("route") == "bridge" else "原生",
                v.get("worker") or "?",
                v["chip"],
                v["after"],
                v.get("step", "-"),
                v.get("updates", "-"),
                v.get("peak_mib", "-"),
                v.get("ratio", "-"),
                "通过" if v["reason"] == "ok" else v["reason"],
            )
        )
    if len(lines) > 1:
        table(lines)
        print("各方案最近一次试跑，最多显示八条。正式进度见训练代次。")
    if row.get("evaluation"):
        if __package__:
            from .research_groups import RESIZE_REASONS
        else:
            from research_groups import RESIZE_REASONS
        reasons = dict(RESIZE_REASONS, worthwhile="收益通过", unmeasured="待试跑",
                       confirmation="待复测")
        source = {"prior":"先验","narrow":"窄组校正","wide":"宽组校正","related":"相近配方",
                  "trial":"试跑","measured":"正式实测","declared":"同型估算"}
        lines = [("卡型", "卡数", "方案", "依据", "先验", "比例修正", "预测", "实测", "折后",
                  "门槛", "成本秒", "净省h", "最低h", "判断")]
        for item in row["evaluation"]:
            def ratio(key):
                return f"{item[key]:.2f}" if key in item else "-"
            hours = f"{item['net_s']/3600:.1f}" if "net_s" in item else "-"
            floor = max(item.get("floor_s",0),item.get("cover",0)*item.get("cost_s",0))
            lines.append((item.get("chip") or "-",item["width"],item.get("variant","-"),
                          source.get(item.get("basis"), "-"),ratio("prior"),ratio("scaled"),
                          ratio("predicted"),ratio("raw"),ratio("adjusted"),ratio("minimum"),
                          item.get("cost_s","-"),hours, f"{floor/3600:.1f}" if floor else "-",
                          reasons.get(item["reason"],item["reason"])))
        table(lines)
        age = row.get("evaluation_at")
        print("本代最近评估", f"距今 {round(time.time()-age)} 秒" if age else "",
              "。倍速相对本代，净省含估计交接成本。预测仅用于安排试跑。")
    v = row.get("last_resize")
    if v:
        result = "已推进" if v["outcome"] == "progress" else v["outcome"]
        print(
            f"最近接续 源代 g{v['generation']}  {v['before']}→{v['after']}卡  {result}  耗时 {v['elapsed_s']} 秒"
        )


def capture(j, members, accepted=None):
    """Export-time parallel scan. Does not use the single writer's decision turn."""
    from results import seal
    from r5_groups import validate_point

    def one(name):
        m = members[name]
        c = m["contract"]["r4"]["case"]
        g = m["generation"]
        if not g:
            return
        history = generation_rows(j, name, m["revision"])
        if history:
            m["schedule"] = history
        head = read(j.file(name, m["revision"]))
        if head.get("inspection") or history and history[-1].get("g") != g:
            return
        # A previous generation contributes only through the checkpoint actually selected.
        seen = {}
        for p in (accepted or {}).get(name, {}).get("fields", {}).get("work", {}).get("quality_curve", ()):
            if p["at"] > c["start_tokens"]:
                validate_point(p, c, g)
                seen[p["at"]] = p
        cutoff = c["target_tokens"] // c["update_tokens"]
        if head["state"] not in ("running", "accepted"):
            cutoff = (head.get("checkpoint") or {}).get("step", 0)
        while g:
            area = j.attempt(dict(task=name, generation=g))
            note = read(area / "metrics/milestones.json")
            if note:
                if (note["task"] != name or note["generation"] != g or note["plan_sha256"] != seal(c)
                        or note["parent"] != c.get("parent_task") or not note["manifest_sha256"]
                        or note["step"] != note["curve"][-1]["step"]):
                    raise ValueError("里程碑身份不同 " + name)
                for p in note["curve"]:
                    if p["step"] > cutoff or p["at"] <= c["start_tokens"]:
                        continue
                    validate_point(p, c, g)
                    if seen.setdefault(p["at"], p) != p:
                        raise ValueError("接续曲线冲突 " + name)
                if note["step"] >= cutoff or seen:
                    break
            # Only follow the grant's recorded restore source, never a directory by recency.
            source = next((r for r in reversed(history) if r["g"] == g), {})
            if not source.get("restore"):
                break
            cutoff = min(cutoff, source["restore"])
            g = source.get("restore_g")
        if seen:
            m["milestones"] = [seen[t] for t in sorted(seen)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, members))
    area = j.path / "authority"
    resizing = read(area / "resizes.json")
    fleet = read(area / "fleet.json")
    for k, m in members.items():
        sampled = fleet.get("wait_samples", {}).get(k, {})
        resize = fleet.get("resize_waits", {}).get(k, {})
        for a in m.get("schedule", ()):
            if str(a["g"]) in sampled:
                a["wait_samples"] = sampled[str(a["g"])]
            if str(a["g"]) in resize:
                a["resize_waits"] = resize[str(a["g"])]
    waiting = read(area / "dispatch.json")
    focus = read(area / "research-progress.json")
    for k, stamp in waiting.get("waiting", {}).items():
        if k in members and members[k]["state"] in ("pending", "opening"):
            members[k]["eligible_since"] = when(stamp)
    # Short-lived sessions can end between fleet samples. The final dispatch mailbox
    # supplies a disposition, never the reason for an external platform decision.
    sessions = fleet.get("sessions", {})
    def disposition(path):
        record = read(path)
        key = session(path.stem)
        if record.get("exit") and key:
            row = sessions.setdefault(key, [None, None, None, None, None])
            row[5:] = [short_reason(record.get("reason")), short_reason(record.get("disposition"))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(disposition, (area / "grants").glob("*.json")))
    return dict(schema=1, resize=resizing.get("history", []), totals=resizing.get("totals", {}),
                trials=[v for v in resizing.get("trials", {}).values() if v["task"] in members],
                outcomes={k:v for k,v in resizing.get("outcomes",{}).items() if k in members},
                comparisons=[v for v in resizing.get("comparisons",()) if v["task"] in members],
                actions=[v for v in resizing.get("actions",()) if v["task"] in members],
                evaluations={k:[r.get("generation"),r.get("reviewed_at"),r["widths"]]
                             for k,r in focus.get("long",{}).items() if k in members and r.get("widths")},
                fleet=fleet.get("series", []), supply=fleet.get("supply", []), sessions=sessions,
                sampled=fleet.get("at"), long=sorted(set(focus.get("long", {})) & members.keys()),
                waiting=focus.get("waiting", {}), coverage=fleet.get("coverage", {}))


class Monitor:
    """Sample active workers every 30 seconds. No scans of rank folders on the writer."""
    def __init__(self, j):
        self.j = j
        self.area = j.path / "authority"
        saved = read(self.area / "fleet.json")
        self.sessions = saved.get("sessions", {})
        self.wait_samples = saved.get("wait_samples", {})
        self.resize_waits = saved.get("resize_waits", {})
        self.last_review = {}
        self.series = saved.get("series", [])
        self.supply = saved.get("supply", [])
        self.coverage = saved.get("coverage", {})
        self.next = 0
        self.last = 0

    def resize_detail(self, manager, k, row, have, want, reason, now):
        """Only report the authority's own observations for this generation."""
        g = row.get("generation", 0)
        active = manager.resize.active.get(k)
        if active and (active["generation"] == g or
                       active["generation"] + 1 == g and row.get("decision", {}).get("resize") == active["token"]):
            self.last_review.pop(k, None)
            phase = active["phase"]
            route = None
            if phase == "trial" and active.get("aux"):
                route = "bridge"
                bridge = getattr(manager, "bridge", None)
                head = getattr(bridge,"head",None) or {}
                if active.get("revoking"):
                    phase = "trial_revoke"
                elif head.get("token")==active["token"]:
                    phase = "trial_running" if head["state"]=="running" else "trial_ready"
            elif phase == "trial":
                route = "native"
                ack = manager.policy.reports.get(active["target"], {}).get("trial_ack", {})
                if ack.get("token") == active["token"] and ack.get("reason") == "running":
                    phase = "trial_running"
            if active.get("gap_pulses") and phase in ("reserve", "yield", "empty"):
                phase = "slot_gap"
            assessments = active.get("widths", [])
            if active.get("assessment") and not assessments:
                assessments = [active["assessment"]]
            return dict(reason=phase, route=route, same=active.get("same"), after=active["after"],
                        trigger=active.get("trigger"),
                        widths=assessments, for_trial=active.get("for_trial"),
                        wait_s=max(0, round(active["expires"]-now)) if phase=="waiting" else None,
                        target_chip=active.get("chip") or active.get("labels", {}).get("chip_model"),
                        mode=active.get("mode", "direct"), helpers=len(active.get("helpers", ())),
                        cleared=len(active.get("cleared", ())), leader=active.get("leader"),
                        groups=active.get("groups"), residents=len(active.get("residents", {})),
                        cross=active.get("cross", bool(active.get("cross_s"))), reviewed_at=active["created"])
        if row.get("state") != "running" or have >= want:
            self.last_review.pop(k, None)
            return dict(reason="adequate" if row.get("state") == "running" else reason)
        review = manager.resize.reviews.get(k, {})
        if (review.get("generation") != g or not 0 <= now - review["at"] <= 90
                or review["reason"] in ("reserve", "prepare")):
            self.last_review.pop(k, None)
            return dict(reason="no_review")
        # Count sampled decisions. Accumulate only intervals bounded by two
        # observations of the same reason, never bridge downtime or a handoff.
        at, why = review["at"], review["reason"]
        previous = self.last_review.get(k)
        if not previous or previous[0] != g or previous[1] < at:
            ticket = self.resize_waits.setdefault(k, {}).setdefault(str(g), {}).setdefault(why, [0, 0])
            ticket[0] += 1
            if previous and previous[0] == g and previous[2] == why and 0 < at - previous[1] <= 60:
                ticket[1] += round(at - previous[1])
            self.last_review[k] = (g, at, why)
        return dict(reviewed_at=at, trigger="surplus" if review.get("surplus") else None, **{key:review[key] for key in
                    ("reason", "same", "groups", "local", "wait_s", "higher", "rejections", "widths") if key in review})

    def sample(self, manager):
        from runqlib import decision, scaling
        from r5_groups import progress_board, with_sampling, panel_models
        from site_metrics import write

        now = time.time()
        if now < self.next or not manager.policy:
            return
        self.next = now + 30
        policy = manager.policy
        j = self.j
        heads = j.cache
        tasks = j.config["tasks"]
        reports = list(policy.reports.values())
        from r4_dispatch import trial_entry
        hardware = {}
        widths, idle = Counter(), Counter()
        for node in reports:
            n = len(node["chips"])
            empty = sum(decision.idle(c) for c in node["chips"])
            widths[n] += 1
            idle[empty] += 1
            labels = node.get("labels", {})
            model = labels.get("chip_model", "?")
            size = labels.get("chip_capacity_mib", "?")
            key = str(model) + "/" + str(size)
            group = hardware.setdefault(key, dict(chip=model, mib=size, hosts=0, idle=0, cards=0,
                                        trial_hosts=0, trial_max=0, adaptive_hosts=0, adaptive_max=0,
                                        compatible=0, warming=0, groups=[0,0,0]))
            group["hosts"] += 1
            group["idle"] += empty
            group["cards"] += n
            for i, count in enumerate((2,4,8)):
                group["groups"][i] += int(empty >= count)
            group["warming"] += int(bool(node.get("bridge_warming")))
            if (node.get("trial_entry") or node.get("bridge_entry")) == trial_entry():
                group["compatible"] += int(bool(node.get("bridge_entry")))
                group["trial_hosts"] += 1
                adaptive = node.get("adaptive_trials") is True and node.get("trial_entry") == trial_entry()
                group["adaptive_hosts"] += int(adaptive)
                if not node.get("drain") and node["id"] not in manager.resize.held:
                    group["trial_max"] = max(group["trial_max"], empty)
                    if adaptive:
                        group["adaptive_max"] = max(group["adaptive_max"], empty)
            row = self.sessions.setdefault(session(node["id"]), [round(now), None, n,
                        labels.get("chip_model"), labels.get("program")])
            row[1] = round(now)
        # One small row per five minutes. Gaps are missing observations, not zero capacity.
        supply = getattr(policy, "supply", {})
        if not self.series or int(now/300) > self.series[-1][0]//300:
            s = read(self.area / "status.json")
            count = Counter(h["state"] for h in heads.values())
            tails = [(s.get(field) or [None])[0] for field in ("poll_s", "read_to_writer_s",
                        "observed_idle_to_grant_s", "grant_to_observed_ack_s", "observed_claim_to_ready_s")]
            self.series.append([round(now), len(reports), sum(k*v for k,v in widths.items()),
                         sum(k*v for k,v in idle.items()), *[idle[n] for n in (1,2,4,8)],
                         len(policy.ready), count["claimed"], count["running"], count["accepted"],
                         count["blocked"], policy.loss_rate, int(policy.pressure), *tails])
            # Bound long-running installations. Per-attempt evidence is never truncated here.
            self.series = self.series[-17856:]
            if supply and -5 <= now - supply.get("at", 0) <= 90:
                self.supply.append([round(now), supply["setting"], supply["ready"], supply["matched"],
                                    int(supply["complete"]), supply["ms"],
                                    [[n, c["mode"], c["idle"], c["usable"], c["matched"], c["largest"], c.get("held",0)]
                                     for n,c in sorted(supply["classes"].items())]])
                self.supply = self.supply[-17856:]

        eligible = {}
        focus, relocations = {}, {}
        trials = {}
        for result in getattr(manager.resize, "trials", {}).values():
            trial_key = (result["task"],result["generation"])
            if result["at"] > trials.get(trial_key, {}).get("at", 0):
                trials[trial_key] = result

        for k, task in tasks.items():
            row = heads.get(k, {})
            info = policy.hints.get(k, {})
            stage = task["metadata"]["r4"]["stage"]
            state = row.get("state", "pending")
            if k in policy.ready:
                last = policy.advice.get(k)
                cause = "waiting_for_wider_group" if last and last[4]=="wait" and now-last[0]<90 else None
                if not cause and k in manager.waits and manager.waits[k][0] == row.get("revision", 0):
                    cause = next(iter(manager.waits[k][1].values()), None)
                match = getattr(policy,"matches",{}).get(k) if supply and now-supply["at"] <= 90 else None
                eligible[k] = short_reason(cause) or match or "not_observed"
                # A sample of the last scheduling advice, not a reconstruction of every turn.
                key = str(row.get("generation", 0) + 1)
                hist = self.wait_samples.setdefault(k, {}).setdefault(key, {})
                hist[eligible[k]] = hist.get(eligible[k], 0) + 1
            active = manager.resize.active.get(k)
            request = getattr(policy, "adjustments", {}).get(k, {})
            directed = (request.get("action") == "widen" and request["generation"] == row.get("generation")
                        and request["expires"] > now and state == "running")
            if (state in ("accepted", "withdrawn") or not active and not directed and
                    (not task.get("scale", {}).get("migrate") and not (state == "running" and info.get("widen"))
                     or info.get("remaining_s", 0) < (1800 if state == "running" else 7200))):
                continue
            current = next((v for v in task["variants"] if v["id"] == row.get("variant")), None)
            level = (current or {}).get("memory_level", 0)
            choices = dict(task, variants=[v for v in task["variants"] if v.get("memory_level",0)==level])
            want = scaling.preferred(choices, info, len(policy.ready) > 2*len(reports))
            if scaling.scarce(len(policy.ready), sum(k*v for k,v in widths.items())):
                want = scaling.efficient(choices, info)
            if info.get("widen") and any(rec["mode"] == "abundant" for rec in supply.get("classes", {}).values()):
                want = max(v["chips"] for v in choices["variants"] if v["chips"] <= task["scale"].get("prefer", 1e9))
            if active and active.get("mode") == "relocate":
                want = active["after"]
            have = current["chips"] if current and state in ("running","claimed","handover") else 0
            detail = self.resize_detail(manager, k, row, have, request["width"] if directed else want,
                                        eligible.get(k) or state, now)
            if directed:
                detail.update(requested=request["width"], expires=request["expires"], force=request.get("force",False))
            outcome = getattr(manager.resize,"outcomes",{}).get(k)
            if outcome:
                detail["last_resize"] = outcome
            if detail["reason"] == "trial_worker" and getattr(manager,"advanced",False):
                detail["reason"] = "no_trial_worker"
            recent = trials.get((k,row.get("generation")))
            if recent:
                detail["last_trial"] = recent
                if detail["reason"] == "trial_backoff":
                    detail["wait_s"] = max(0, round(recent.get("retry_at", 0)-now))
            if have:
                detail["chip"] = (row.get("parts") or [{}])[0].get("labels", {}).get("chip_model")
            # A mover belongs on the display, never in the long research workset.
            target = relocations if detail.get("mode") == "relocate" else focus
            target[k] = dict(model=task["family"], stage=stage, generation=row.get("generation",0),
                            state=state, current=have, prefer=want, priority=task["priority"],
                            remaining_s=round(info.get("remaining_s", 0)), basis=info.get("basis"),
                            sample_at=info.get("sample_at"), **detail)
        self.last_review = {k:v for k,v in self.last_review.items() if k in focus}
        if now-self.last >= 60:
            self.last = now
            self.coverage.update(first_fleet=self.series[0][0], interval_s=300, wait_sample_s=30,
                                 resize_wait_sample_s=30)
            write(self.area / "fleet.json", dict(at=now, sessions=self.sessions, series=self.series,
                                             coverage=self.coverage, wait_samples=self.wait_samples,
                                             resize_waits=self.resize_waits, supply=self.supply))
        coverage = getattr(policy.provider, "coverage_mi", {})
        design = policy.provider.design
        sets = read(j.path / "site-brief.json").get("worksets", {})
        sets = with_sampling(sets, (t["metadata"]["r4"]["case"] for t in tasks.values()),
                             panel_models(design), focus)
        board, detail = progress_board(tasks, heads, j.control.controls, sets, coverage)
        # Persist only durable progress, not the sampled NLL or rank telemetry.
        if __package__:
            from .r5_controls import pilot_board, queue_board
        else:
            from r5_controls import pilot_board, queue_board
        write(self.area / "research-progress.json", dict(at=now, revision=j.revision, long=focus, relocations=relocations,
             pilots=pilot_board(manager, now), supply=supply, queue=queue_board(manager, sets, eligible, now),
             moves=dict(Counter(r["phase"] for r in manager.resize.active.values())),
             reasons=dict(getattr(manager.resize, "reasons", {})),
             hardware=[hardware[k] for k in sorted(hardware)], waiting=eligible, idle=dict(idle),
             widths=dict(widths), board=board, detail=detail))
