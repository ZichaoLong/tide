"""Apply a measured CPU thread setting to new attempts and checkpointed long-running workers."""
import json
from pathlib import Path
import time

from tide_cloud_allocation import PREFIX
from tide_cloud_results import resumed_first_update
from tide_cpu_thread_probe import paired_result
from tide_hybrid_forecast import sample_cloud
from tide_portable import read, require, write


def verified_policy(area, state, east):
    key = PREFIX + "/control/cpu-thread-policy.json"
    if not east.head(key):
        return None
    policy = json.loads(east.get_bytes(key))
    require(policy["schema"] == "tide-r3-cpu-thread-policy/v1" and
            policy["production_sha256"] == state["production_sha256"], "different CPU policy campaign")
    h = policy["evidence_sha256"]
    require(len(h) == 64 and all(c in "0123456789abcdef" for c in h) and
            policy["key"].startswith(PREFIX + "/cpu-thread-probes/"), "invalid CPU policy evidence")
    evidence = json.loads(east.get_bytes(policy["key"], expected=h))
    comparison = paired_result(evidence["arms"])
    source = state["attempts"][evidence["original_attempt"]]
    arm = evidence["arms"]["bounded"]
    folder = PREFIX + "/cpu-thread-probes/" + evidence["probe_sha256"] + ("/quality" if "quality_limits" in arm else "/endpoint")
    require(evidence["production_sha256"] == policy["production_sha256"] and
            policy["key"] == folder + "/result.json" and "original_state_sha256" in arm and
            evidence["arms"]["bounded"]["case"] == source["fingerprint"] and source["backend"] == "cpu" and
            comparison == evidence["comparison"] and comparison["state"] in ("passed","passed_numerical_screen"),
            "CPU thread trial did not qualify")
    request=json.loads(east.get_bytes(folder+"/request.json"))["plan"]
    endpoint=request["native_endpoint"]
    origin=PREFIX+"/attempts/"+evidence["original_attempt"]+"/"
    native=json.loads(east.get_bytes(origin+"result.json",expected=endpoint["result_sha256"]))
    steps=[json.loads(line) for line in east.get_bytes(origin+"steps.jsonl",expected=endpoint["log_sha256"]).splitlines()]
    require(request["probe_sha256"]==evidence["probe_sha256"] and request["attempt"]==evidence["original_attempt"] and
            native["task_sha256"]==source["fingerprint"] and native["checkpoint"]["sha256"]==endpoint["checkpoint_sha256"]
            and arm["original_state_sha256"]==native["checkpoint"]["state_sha256"] and
            steps==evidence["arms"]["inherited"]["steps"],"CPU probe differs from the native production endpoint")
    write(area/"cpu-thread-policy.json", policy)
    return h


def restart_route(row, changes, attempts):
    prior = row.get("prior_results") or []
    if not prior or not row.get("resume"):
        return None
    source = Path(prior[-1]).parent.name
    move = changes.get(source)
    claim = attempts.get(source, {})
    if (move and claim.get("status") == "interrupted" and
            row["fingerprint"] == claim.get("fingerprint") == move["fingerprint"] and claim.get("job") == move["job"]):
        return source, move["job"]


def slow_workers(report, claims, excluded, directed=()):
    eligible = []
    for row in report.get("tasks", []):
        key = row.get("attempt")
        claim = claims.get(key, {})
        window = row.get("last_window") or {}
        if (row["phase"] in ("a1","a2","a3","b","b_repeat") and row["backend"] == "cpu" and row["state"] == "running" and
                claim.get("status") == "dispatched" and claim["row"]["threads"] == 4 and
                not claim["row"].get("cpu_thread_policy") and claim["fingerprint"] not in excluded and
                row["speed_source"] == "live_attempt_wall" and ((row["hours"] or 0) > 72 or
                claim["fingerprint"] in directed) and
                window.get("finite") and window.get("checkpoint_steps", 0) > 0 and
                window.get("cumulative_wall_seconds", 0) >= 120):
            eligible.append(row)
    return sorted(eligible, key=lambda r: (claims[r["attempt"]]["fingerprint"] not in directed, -r["hours"]))


def verify_successor(area, east, region, node, claim, move):
    key = claim["attempt"]
    saved = area/"attempts"/key/"cpu-thread-resume.json"
    if not saved.is_file():
        proof = resumed_first_update(area, region, node["prefix"], claim)
        if not proof:
            return None
        window = sample_cloud(node, {key: claim["task"]}, {}, cpu_environment=True).get(key)
        if not window or window["steps"] < 3:
            return None
        if window["tokens_per_second"] < 1.5 * move["old_rate"] and window["cumulative_wall_seconds"] < 120:
            return None
        env = window["cpu_environment"]
        owner = next(q for q in node["queue"]["tasks"] if q["key"] == key and q["state"] == "running")
        require(window["finite"] and window["step"] >= proof["steps"] and
                env == {"RUNQ_JOB_ID":str(owner["id"]), "OMP_NUM_THREADS":"4", "MKL_NUM_THREADS":"4",
                        "OPENBLAS_NUM_THREADS":"1", "TORCH_DEVICE_BACKEND_AUTOLOAD":"0"},
                "CPU successor process has a different environment or runq owner")
        proof["runq_id"] = owner["id"]
        record = dict(first_update=proof, window=window, policy=claim["row"]["cpu_thread_policy"],
                      parent_attempt=claim["row"]["thread_restart_from"], previous_tokens_per_second=move["old_rate"],
                      observed_speedup=window["tokens_per_second"]/move["old_rate"])
        write(saved, record)
    record = read(saved)
    require(record["first_update"]["attempt"] == key and record["parent_attempt"] == claim["row"]["thread_restart_from"]
            and record["policy"] == claim["row"]["cpu_thread_policy"], "CPU restart observation changed owner")
    first = area/"attempts"/key/"first-update.json"
    east.put_file(PREFIX + "/first-updates/" + key + ".json", first, sha256=record["first_update"]["sha256"])
    east.put_file(PREFIX + "/attempts/" + key + "/cpu-thread-resume.json", saved)
    return record


class CloudCpuRollout:
    def __init__(self):
        self.policy = None
        self.check_after = 0.
        self.pending = {}
        self.after = {}

    def update(self, controller, nodes, report):
        ctl = controller
        now = time.monotonic()
        if not self.policy and now >= self.check_after:
            self.check_after = now + 60
            self.policy = verified_policy(ctl.area, ctl.state, ctl.east)
        if not self.policy:
            return
        changes = ctl.state.setdefault("cloud_cpu_thread_restarts", {})
        claims = ctl.state["attempts"]
        for name, (source, action, future) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[name]
            try:
                value = future.result()
                if action == "verify" and value:
                    changes[source].update(successor=value["first_update"]["attempt"], proof=value["first_update"],
                                           observed_speedup=value["observed_speedup"], verified_at=time.time())
                    write(ctl.area/"state.json", ctl.state)
                elif action == "pin" and value.get("action") == "pinned":
                    changes[source]["pinned_cpu_id"]=value["id"]
                ctl.state["errors"].pop("cpu-threads:"+name, None)
            except Exception as exc:
                ctl.log_error("cpu-threads:"+name, exc)
        excluded = {m["fingerprint"] for m in ctl.state.get("cpu_performance_handoffs", {}).values()}
        excluded.update(c["fingerprint"] for c in (ctl.local_policy or {}).get("attempts", {}).values())
        directed = {}
        directive = ctl.area / "cpu-thread-priorities.json"
        if directive.is_file():
            request = read(directive)
            require(request["production_sha256"] == ctl.state["production_sha256"], "different CPU priority campaign")
            directed = request["fingerprints"]
        candidates = slow_workers(report, claims, excluded, directed)
        for name, node in nodes.items():
            if (not node["ready"] or name in self.pending or now < self.after.get(name, 0) or
                    name in ctl.state["drained"] or name in ctl.state.get("expiring_allocations", {})):
                continue
            active = {q["key"] for q in node["queue"]["tasks"] if q["state"]=="running"}
            moves = [(key, m) for key, m in changes.items() if m["job"] == name]
            slow_shapes=set()
            for key, move in moves:
                if move.get("observed_speedup",2)<1.5:
                    task=read(claims[key]["row"]["path"])
                    slow_shapes.add((task["model_id"],task["batch_size"]))
            # A producer that completed naturally needs no replacement. Once it
            # stopped, only this node's verified successor clears the slot.
            pending = [(key,m) for key,m in moves if "verified_at" not in m and claims[key]["status"]!="accepted"]
            if pending:
                source, move = pending[0]
            else:
                row = next((r for r in candidates if r["attempt"] in active and r["attempt"] not in changes
                            and (r["model"],r["batch"]) not in slow_shapes), None)
                if not row:
                    continue
                source = row["attempt"]
                move = dict(job=name, allocation=node["id"], fingerprint=claims[source]["fingerprint"], policy=self.policy,
                            at=time.time(), old_rate=row["tokens_per_second"], old_hours=row["hours"], forecast_at=report["at"])
                changes[source] = move
            require(move["policy"] == self.policy and move["allocation"] == node["id"], "CPU restart allocation changed")
            c = claims[source]
            if source in active and c["status"] == "dispatched":
                from tide_cpu_handoff import request_exit
                folder = ctl.area/"cpu-thread-restarts"
                folder.mkdir(mode=0o700, exist_ok=True)
                signals = folder/(name+"-signals.json")
                if signals.exists() and source in read(signals):
                    continue
                write(ctl.area/"state.json", ctl.state)
                ctl.east.put_file(PREFIX+"/control/state.json", ctl.area/"state.json", overwrite=True)
                work = ctl.background.submit(request_exit, folder, node, {source:[c["task"],c["fingerprint"],"cpu"]},
                                             {source:True}, closing=False, relocate=True)
                self.pending[name] = source, "signal", work
            elif c["status"] == "interrupted":
                successor = next((claims[k] for k in active if k in claims and
                                  claims[k]["row"].get("thread_restart_from") == source), None)
                if not successor:
                    queued=next((q for q in node["queue"]["tasks"] if q["state"]=="queued" and
                                 claims.get(q["key"],{}).get("row",{}).get("thread_restart_from")==source),None)
                    if queued:
                        from tide_cloud_submit import remote_call
                        child=claims[queued["key"]]
                        item={k:child[k] for k in ("attempt","job","task","fingerprint","digest")}
                        item.update(action="pin_cpu_resume",id=queued["id"],policy=self.policy)
                        work=ctl.background.submit(remote_call,node,[],files=item)
                        self.pending[name]=source,"pin",work
                        self.after[name]=now+30
                        continue
                    ended=next((other for other in claims.values() if other["row"].get("thread_restart_from")==source and
                                other["status"] in {"failed","unconfirmed","accepted","interrupted"}),None)
                    if ended:
                        ctl.log_error("cpu-threads:"+name,ValueError("successor "+ended["attempt"]+" ended before verified process evidence"))
                    continue
                work = ctl.background.submit(verify_successor, ctl.area, ctl.east, ctl.region, node, dict(successor), dict(move))
                self.pending[name] = source, "verify", work
            self.after[name] = now + 30
