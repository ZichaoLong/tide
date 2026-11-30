"""Generate the self-contained R3 Stage A/B inventory from native tasks and receipts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tarfile
import time
from tempfile import NamedTemporaryFile

from tide_portable import read, sha

MI = 2**20
FORMAL = 12 * MI
HELD = 131072
LOCAL = "tide-r3-local-cpu"
HISTORY = "本机早期队列"
STAGES = ("capacity-small", "capacity-large", "capacity-cpu", "dispatch-cpu", "dispatch-npu", "init", "a1", "a2", "a3", "b-capacity", "b", "b_confirmation")


def optional(path):
    return read(path) if Path(path).is_file() else {}


def stage(task):
    if task["phase"] != "preflight":
        return task["phase"]
    if task.get("purpose") == "stage_b_capacity":
        return "b-capacity"
    return next((s for s in STAGES[:5] if task["id"].endswith(s)), "preflight")


def rounded(n):
    return round(n, 3) if isinstance(n, (int, float)) and math.isfinite(n) else None


def rate(tokens, seconds):
    return rounded(tokens/seconds) if tokens and seconds and seconds > 0 else None


class Inventory:
    def __init__(self, groups):
        self.groups = groups
        self.rows = {}
        self.paths = {}
        self.results = set()
        self.notes = Counter()

    def task(self, path, expected=None):
        path = str(path)
        if path not in self.paths:
            file = Path(path)
            if not file.is_file():
                self.notes["missing_task_file"] += 1
                return None
            raw = file.read_bytes()
            fp = hashlib.sha256(raw).hexdigest()
            self.paths[path] = fp
            t = json.loads(raw)
            if t["model_id"] in self.groups and t["phase"] != "b_repeat" and fp not in self.rows:
                evaluation = t["phase"] == "b_confirmation"
                self.rows[fp] = dict(id=t["id"], model=t["model_id"], phase=stage(t),
                    seed=t["seed"], recipe=t.get("recipe_id"), batch=t["batch_size"],
                    threads=t["cpu_threads"], backend=t["device"].split(":")[0],
                    parent=t.get("resume_checkpoint_sha256"),
                    start=0 if evaluation else t.get("evaluation_start_tokens", 0),
                    target=t["confirmation_tokens"] if evaluation else t["target_tokens"],
                    done=0, state="planned", fp=fp, attempts=[], path=path)
        fp = self.paths[path]
        if expected and expected != fp:
            raise ValueError("frozen task identity mismatch: " + path)
        return self.rows.get(fp)

    def result(self, row, path, key=None, site=None, policy=None):
        if row is None or not path:
            return
        path = str(path)
        if path in self.results:
            if key:
                for item in row["attempts"]:
                    if item.get("path")==path:
                        item["key"]=key
                        if policy and row["backend"]=="cpu":
                            item["mode"]="四线程 / BLAS 1"
            return
        if not Path(path).is_file():
            self.notes["missing_result_file"] += 1
            return
        self.results.add(path)
        r = read(path)
        if row["fp"] != r.get("task_sha256") or r["id"] != row["id"]:
            raise ValueError("result belongs to a different task: " + str(path))
        t = r.get("training", {})
        allocation = (r.get("execution_runtime") or {}).get("allocation", {})
        site = allocation.get("name") or site or HISTORY
        cpu = ("四线程 / BLAS 1" if policy or site == LOCAL else
               "环境未记录" if site == HISTORY else "继承环境")
        memory = r.get("device_memory") or {}
        ev = r.get("validation_final") or {}
        item = dict(key=key or Path(path).parent.name, site=site, state=r["status"], mode=cpu if row["backend"]=="cpu" else None,
                    at=r.get("finished_unix"), fromTokens=t.get("from_tokens"), toTokens=t.get("tokens"),
                    wall=rate(t.get("segment_tokens"), r.get("wall_seconds")), train=rounded(t.get("tokens_per_second")),
                    eval=rate(ev.get("tokens"), ev.get("seconds")),
                    peakHbm=memory.get("npu_peak_reserved_bytes"), peakRam=memory.get("cpu_rss_peak_bytes"),
                    chip=allocation.get("chip"), physical=r.get("physical_visibility"), path=str(path))
        if row["phase"] == "b_confirmation":
            ev = r.get("confirmation_final") or {}
            observed = ev.get("tokens", 0)
            item.update(fromTokens=0, toTokens=observed, wall=rate(observed,r.get("wall_seconds")),
                        train=None, eval=rate(observed,ev.get("seconds")))
        else:
            observed = max(0, (t.get("tokens") or 0) - row["start"])
        # Superseded and interrupted attempts keep their own exposure. Only one trajectory counts.
        row["done"] = max(row["done"] or 0, min(observed, row["target"] - row["start"]))
        row["attempts"].append(item)
        if r["status"] == "completed" or row["state"] != "completed":
            row.update(state=r["status"], site=site)


def native_inventory(area, schedule, state, status, groups, inputs, plans, selected):
    inv = Inventory(groups)
    root = area / "campaign/campaign"
    migration = read(plans["primary"]["stage_a_migration"]["path"])
    historic = {tid:(e["task"]["path"],e["result"]["path"]) for tid,e in migration["completed"].items()}
    for g in inputs["groups"].values():
        for tid, rec in read(g["scheduler"]["path"])["tasks"].items():
            for attempt in rec.get("attempts", []):
                command = attempt.get("runq_command", {})
                argv = command.get("argv", [])
                result = Path(attempt["path"]) / "result.json"
                if "--task" in argv and result.is_file():
                    source = argv[argv.index("--task") + 1]
                    env = command.get("env", {})
                    bounded = all(env.get(k) == v for k,v in (
                        ("OMP_NUM_THREADS","4"), ("MKL_NUM_THREADS","4"), ("OPENBLAS_NUM_THREADS","1")))
                    inv.result(inv.task(source),result,"runq "+str(attempt["runq_id"]),HISTORY,bounded)
            if rec["status"] == "superseded" or (tid in historic and tid not in plans["primary"].get("qualified_attempts", {})):
                continue
            task = rec.get("task_path") or str(Path(g["original_output"])/"tasks"/tid/"task.json")
            if Path(task).is_file():
                historic[tid] = (task, rec.get("result_path"))
    for task, result in historic.values():
        row = inv.task(task)
        inv.result(row, result)
    # Include carried recipes, qualifying A waves and measurements reused from other native ledgers.
    resources = {}
    for g in inputs["groups"].values():
        resources.update(read(g["resources"]["path"]))
    resources.update(read(root/"model-resources.json"))
    for choice in selected.values():
        for step in ("diagnostics", "selection_a1", "selection_a2", "confirmation"):
            for e in choice.get(step, []):
                inv.result(inv.task(e["task_path"]), e["result_path"])
    for profile in resources.values():
        for e in [*profile.get("measurements", []), profile.get("cpu_measurement")]:
            if e and e.get("task_path") and e.get("result_path"):
                inv.result(inv.task(e["task_path"]), e["result_path"])
    claims = state["attempts"]
    queues = {q["key"]:q for n in status["nodes"].values() for q in (n.get("queue") or {}).get("tasks",[])}
    queues.update({j["job_key"]:j for j in status.get("local_cpu",{}).get("jobs",[]) if j.get("job_key")})
    queues.update({j["job_key"]:{**j, "chip":{"physical":j["physical_card"]}} for j in
                   status.get("local_npu",status.get("local_stage_a_npu",{})).get("jobs",[]) if j.get("job_key")})
    work = read(area/"work-inventory.json")["rows"]
    for fp, request in work.items():
        inv.task(request["path"], fp)
    forecast = {r["fingerprint"]:r for r in schedule["tasks"] if r.get("fingerprint")}
    for key, c in sorted(claims.items(), key=lambda v:int(v[0].rsplit("-",1)[-1])):
        request = c["row"]
        row = inv.task(request["path"], c["fingerprint"])
        if row is None:
            continue
        for path in request.get("prior_results", []):
            inv.result(row, path)
        result = area/"attempts"/key/"result.json"
        q = queues.get(key, {})
        if result.is_file():
            inv.result(row, result, key, c["job"], request.get("cpu_thread_policy"))
        else:
            row["attempts"].append(dict(key=key, site=c["job"], state=q.get("state",c["status"]),
                mode=("四线程 / BLAS 1" if request.get("cpu_thread_policy") or c["job"]==LOCAL else "继承环境")
                    if row["backend"]=="cpu" else None,
                chip=q.get("chip"), queue=q.get("id"), at=q.get("started") or c.get("submitted")))
        if c["status"] in ("claimed","awaiting_submission","dispatched","unconfirmed"):
            qstate = q.get("state",c["status"])
            row.update(state="checking" if qstate=="completed" else qstate, site=c["job"])
            parent = request.get("resume") or {}
            plan = forecast.get(c["fingerprint"], {})
            w = plan.get("last_window") or {} if plan.get("attempt")==key else {}
            # A queued successor may roll back. Keep the progress of its own confirmed parent.
            observed = max(row["start"],parent.get("tokens") or 0)
            if parent.get("steps"):
                observed = max(observed, parent["steps"]*row["batch"]*read(request["path"])["sequence_length"])
            if row["phase"] != "b_confirmation":
                row["done"] = min(row["target"], max(observed, w.get("total_tokens",0))) - row["start"]
                row["lower_bound"] = qstate in ("running", "checking", "completed") and not w
            if w:
                match = next(a for a in reversed(row["attempts"]) if a["key"]==key)
                match.update(wall=rounded(w.get("cumulative_tokens_per_second")), recent=rounded(w.get("tokens_per_second")),
                             at=w.get("until"), toTokens=w.get("total_tokens"))
            row["hbm"] = request.get("hbm_mib")
    for fp,e in state["accepted"].items():
        row = inv.task(e["task_path"],fp)
        inv.result(row,e["result_path"])
        if row and Path(e["result_path"]).is_file():
            raw = read(e["result_path"])
            row["state"] = raw["status"]
            row.pop("lower_bound", None)
    for row in inv.rows.values():
        if row["state"]=="completed":
            row.update(eta=0, finish=0)
    for r in schedule["tasks"]:
        fp = r.get("fingerprint")
        if fp and fp in inv.rows:
            row = inv.rows[fp]
            if row["state"]!="completed":
                row.update(eta=r.get("scheduled_run_hours",r.get("hours")), finish=r.get("finish_hours"),
                           estimatedSite=r.get("schedule_site"), estimate=r.get("speed_source"))
                if not row.get("site") and r.get("site"):
                    row["site"] = r["site"]
    return inv, resources


def future_tasks(inv, schedule, matched, selected, preview_ids, resources):
    seen = {r["id"] for r in inv.rows.values()}
    stages = defaultdict(set)
    forecast_ids = {r["fingerprint"] for r in schedule["tasks"] if r.get("fingerprint")}
    newly_frozen = defaultdict(list)
    for r in inv.rows.values():
        stages[r["model"]].add(r["phase"])
        if r["fp"] not in forecast_ids:
            newly_frozen[r["model"],r["phase"]].append(r)
    rows = []
    def add(mid, phase, seed, start, target, suffix="", **extra):
        tid = extra.pop("id", f"{mid}/{phase}/{suffix or seed or 'pending'}")
        if tid in seen:
            return
        seen.add(tid)
        rows.append(dict(id=tid, model=mid, phase=phase, seed=seed, start=start, target=target,
                         done=0, state="conditional", attempts=[], **extra))
    for r in schedule["tasks"]:
        if r.get("fingerprint") or r["id"] in seen:
            continue
        phase,mid = r["phase"],r["model"]
        if phase in ("a2","a3") and mid in selected:
            continue
        replacements = newly_frozen[mid,phase]
        if replacements:
            # A controller tick can freeze a wave after the last ten-minute forecast.
            # Each new native trajectory consumes one older conditional row.
            row = replacements.pop()
            if phase in ("b","b_confirmation") and row["state"] != "completed" and "eta" not in row:
                row.update(eta=r.get("scheduled_run_hours",r["hours"]),finish=r.get("finish_hours"),
                           estimatedSite=r.get("schedule_site"),estimate=r["speed_source"])
            continue
        start = 0 if r["phase"] == "b_confirmation" else r["target_tokens"]-r["remaining_tokens"]
        add(r["model"],r["phase"],r.get("seed"),start,r["target_tokens"],id=r["id"],eta=r.get("scheduled_run_hours",r["hours"]),
            estimatedSite=r.get("schedule_site"),
            finish=r.get("finish_hours"),estimate=r["speed_source"],backend=r["backend"])
        stages[r["model"]].add(r["phase"])
    # Control trajectories become concrete when capacity, recipe ranking and matching are known.
    for mid in preview_ids | matched:
        made = stages[mid]
        if mid not in selected:
            if mid not in resources:
                for phase in ("capacity-small","capacity-large"):
                    if phase not in made:
                        add(mid,phase,2026112021,0,1024 if phase=="capacity-small" else None)
            if "init" not in made:
                for seed in (2026112001,2026112002,2026112003):
                    add(mid,"init",seed,0,32768)
            if "a1" not in made:
                for arm in range(6):
                    for seed in (2026112001,2026112002):
                        add(mid,"a1",seed,0,MI//4,f"r{arm}-{seed}",recipe=f"r{arm}")
            for phase, arms, start, target in (("a2",2,MI//4,MI),("a3",1,MI,2*MI)):
                if phase not in made:
                    for arm in range(arms):
                        for seed in (2026112001,2026112002):
                            add(mid,phase,seed,start,target,f"finalist{arm+1}-{seed}")
        for phase,target in (("b",FORMAL),("b_confirmation",HELD)):
            if phase not in made:
                add(mid,phase,2026112011,0,target)
    return rows


def rank_observation(peers):
    """Count one global stream across rank shards and use the slowest rank for timing."""
    lead = peers[0]
    world = lead["world"]
    if {p["rank"] for p in peers} != set(range(world)) or len(peers) != world:
        raise ValueError("incomplete rank records")
    steps = [s["step"] for s in lead["steps"]]
    for p in peers:
        if (any(p[k] != lead[k] for k in ("family","world","global_batch","mode","source","final_parameters"))
                or [s["step"] for s in p["steps"]] != steps):
            raise ValueError("different endpoints in the same rank measurement")
    tokens = sum(s["local_tokens"] for p in peers for s in p["steps"])
    train = max(sum(s["seconds"] for s in p["steps"]) for p in peers)
    timed = max(p.get("timed_seconds") or 0 for p in peers)
    return dict(done=tokens, target=tokens, train=rate(tokens,train),
                recent=rate(lead.get("timed_training_tokens_global"),timed),
                peak_hbm=max(p["memory"].get("npu_peak_reserved_bytes",0) for p in peers) or None)


def experiments(local, native, area):
    """Use recorded plans/rank endpoints; a multi-chip trajectory contributes its tokens once."""
    rows, families = [], {}
    seg = local / "r3-segmented-20261129"
    plan = optional(seg/"plan.json")
    status = optional(seg/"status.json")
    for number,data in plan.get("families",{}).items():
        families[number] = data["model"]
    def add(label, mid, stage_name, seed, batch, chips, start, target, done, state, site, path,
            *, wall=None, train=None, recent=None, at=None, nll=None, delta=None, threads=None, note=None,
            mode=None, peak_hbm=None):
        item = dict(key=label, site=site, state=state, at=at, wall=rounded(wall), train=rounded(train),
                    recent=rounded(recent), mode=mode, peakHbm=peak_hbm,
                    fromTokens=start, toTokens=None if done is None else start+done)
        rows.append(dict(id=label,model=mid,phase=stage_name,seed=seed,batch=batch,chips=chips,threads=threads,
            backend="npu" if chips else "cpu",start=start,target=target,done=done,state=state,site=site,
            path=str(path),attempts=[item],nll=nll,delta=delta,note=note))
    for label,c in plan.get("cases",{}).items():
        folder = seg/"out"/label
        mid = plan["families"][c["family"]]["control" if label.startswith("c") else "model"]
        outcome = status.get("cases",{}).get(label,"conditional")
        progress = optional(folder/"done-0.json") or optional(folder/"progress-0.json")
        timing = optional(folder/"runq-timing.json")
        seconds = timing["last_exit"]-timing["first_start"] if timing else progress.get("elapsed_seconds")
        done = max(0,progress["tokens"]-c["start"]) if progress else 0
        selection = optional(folder/f'selection-{c["target"]}.json').get("selection",{})
        seed = int(c["task"].split("-s")[-1])
        compare = status.get("comparisons",{}).get(label.split("-")[0],{}).get("pairs",{})
        paired = compare.get(f'{seed}/{c["target"]}',{}) if c["kind"]=="candidate" else {}
        add(label,mid,"study-segmented",seed,c["batch"],c["ranks"],c["start"],c["target"],done,outcome,
            "本机 NPU",folder,wall=rate(done,seconds),at=progress.get("at"),nll=selection.get("nll"),
            delta=paired.get("delta_nll"),threads=4,note="多 rank 首开至末退" if timing else "已观测训练段")
    short = local/"r3-72h-20261129"
    for name in ("native-pilots","native-253-1mi"):
        for f in (short/name/"outputs").glob("*/result.json"):
            label = f.parent.name
            t = read(short/name/"frozen/tasks"/(label+".json"))
            number = re.search(r"(?:probe-|backend)(\d+)", label)
            if number:
                families[number[1]] = t["model_id"]
            r = read(f)
            tr = r.get("training",{})
            chips = int(t["device"].startswith("npu"))
            add(label,t["model_id"],"study-backend",t["seed"],t["batch_size"],chips,tr.get("from_tokens",0),
                t["target_tokens"],tr.get("segment_tokens"),r["status"],"本机 NPU" if chips else LOCAL,f,
                wall=rate(tr.get("segment_tokens"),r.get("wall_seconds")),train=tr.get("tokens_per_second"),
                at=r.get("finished_unix"),nll=(r.get("validation_final") or {}).get("nll"),threads=t["cpu_threads"])
    for folder in sorted(short.glob("quality-*/out")):
        for f in sorted(folder.glob("*-rank0.json")):
            r = read(f)
            original = native.get(r.get("parent"))
            if not original or not r.get("tokens"):
                continue
            peers = [optional(folder/(f.name.replace("-rank0.", f"-rank{i}."))) for i in range(r["world"])]
            if not all(p.get("tokens")==r["tokens"] and p.get("parent")==r["parent"] for p in peers):
                continue
            add(f.stem.removesuffix("-rank0"),original["model"],"study-batch",r["seed"],r["global_batch"],
                r["world"],0,r["tokens"],r["tokens"],"completed","本机 NPU",f,
                wall=rate(r["tokens"],max(p["elapsed_seconds"] for p in peers)),
                train=rate(r["tokens"],max(p["training_seconds"] for p in peers)),nll=r["selection"].get("nll"),
                note="同一训练轨迹的测量端点")
    frag = local/"r3-fragment-20261129"
    fs = optional(frag/"status.json")
    conf = optional(frag/"controller-plan.json")
    study = frag/conf.get("plan_directory","native-prepared-v2")
    dispatch = optional(frag/"dispatch-state.json")
    for label,case in optional(study/"study.json").get("native",{}).items():
        task_path = study/"frozen/tasks"/(label+".json")
        t = read(task_path)
        number = str(case["family"])
        families[number] = t["model_id"]
        placement = fs.get("claims",{}).get(label)
        result = dispatch.get("results",{}).get(label,{})
        if result.get("reference") == "existing_B_formal":
            continue  # The same trajectory is already in the production ledger.
        if result and result.get("task_sha256") and result["task_sha256"] != case["sha256"]:
            raise ValueError("batch trial result belongs to another request: " + label)
        state = result.get("status") or ("dispatched" if placement else "study_option")
        site = result.get("name") or fs.get("jobs",{}).get(placement,{}).get("name")
        tr = result.get("training",{})
        start = tr.get("from_tokens", MI if case["kind"]=="follow" else 0)
        done = tr.get("segment_tokens",0 if not placement else None)
        pairs = fs.get("comparisons",{}).get(case["kind"]+"-"+number,{}).get("pairs",[])
        pair = next((p for p in pairs if p["seed"]==t["seed"]),{}) if t["batch_size"]!=2 else {}
        add(label,t["model_id"],"study-batch",t["seed"],t["batch_size"],1,start,t["target_tokens"],done,
            state,site,frag/"dispatch-state.json" if result else task_path,train=tr.get("tokens_per_second"),
            recent=result.get("post_warmup_training_tokens_per_second"),wall=rate(done,result.get("worker_wall_seconds")),
            at=result.get("finished"),nll=(result.get("selection") or {}).get("nll"),peak_hbm=result.get("peak_reserved_bytes"),
            delta=pair.get("delta_nll"),threads=t["cpu_threads"])

    def add_ranks(label, peers, site, path, timing):
        lead = peers[0]
        mid = families[str(lead["family"])]
        request = read(study/"frozen/tasks"/f'screen-{lead["family"]}-g2-s2026112021.json')
        observed = rank_observation(peers)
        seconds = timing["finished"]-timing["started"] if timing.get("finished") else None
        add(label,mid,"study-speed",request["seed"],lead["global_batch"],lead["world"],0,
            state="completed",site=site,path=path,at=timing.get("finished"),threads=request["cpu_threads"],
            wall=rate(observed["done"],seconds),note="逐 rank 更新记录，训练量按全局 token 汇总",**observed)

    gang = dispatch.get("gang", {})
    archive = frag/"cloud-gang-ranks.tgz"
    proof = optional(frag/"gang-ranks-proof.json")
    if proof and archive.is_file():
        if hashlib.sha256(archive.read_bytes()).hexdigest() != proof["sha256"] or proof["job"] != gang["job"]:
            raise ValueError("different multi-chip run or rank archive")
        with tarfile.open(archive,"r:gz") as tf:
            peers = defaultdict(list)
            for entry in tf.getmembers():
                match = re.fullmatch(r"(.+)-rank\d+\.json", entry.name)
                if entry.isfile() and match:
                    peers[match[1]].append(json.load(tf.extractfile(entry)))
        for label,group in peers.items():
            add_ranks(label,group,gang["job"],archive,gang["cases"][label])
    folder = frag/"local-validation/out"
    for first in sorted(folder.glob("*-rank0.json")):
        label = first.name.removesuffix("-rank0.json")
        peers = [read(p) for p in sorted(folder.glob(label+"-rank*.json"))]
        add_ranks(label,peers,"本机 NPU",first,{})
    for probe in ("result", "endpoint-result", "quality-result"):
        path = area/f"cpu-thread-{probe}.json"
        record = optional(path)
        comparison = record.get("comparison", {})
        for arm, a in record.get("arms", {}).items():
            original = native.get(a["case"])
            if not original or not a.get("steps"):
                continue
            # The two 16-step probes reuse the same inherited production trace.
            if arm == "inherited" and probe == "endpoint-result" and (area/"cpu-thread-quality-result.json").is_file():
                continue
            steps = a["steps"]
            frozen = read(original["path"])
            target_steps = 3 if probe=="result" else 16
            status_name = comparison.get("runq_terminal", {}).get(arm, {}).get("state", a["state"])
            scope = (f"固定 {target_steps} 个更新。步速为第 2 至 16 步的窗口" if target_steps==16 else
                     "同场三步试跑，终态来自该作业的 runq")
            add(f"cpu-thread-{probe}-{arm}",original["model"],"study-cpu",a["seed"],original["batch"],0,
                0,target_steps*original["batch"]*frozen["sequence_length"],steps[-1]["tokens"],status_name,
                a["job"],path,recent=comparison.get("tokens_per_second",{}).get(arm),at=record["at"],
                threads=original["threads"],mode="四线程 / BLAS 1" if arm=="bounded" else "继承环境",note=scope)
    return rows, status, plan, families


def build(area):
    rt = area/"campaign/campaign"
    schedule = read(area/"completion-plan.json")
    state, status = read(area/"state.json"), read(area/"status.json")
    if schedule["production_sha256"] != state["production_sha256"]:
        raise ValueError("schedule and attempt ledger belong to different batches")
    inputs = read(rt/"original-inputs.json")
    plans = {g:read(inputs[g+"_plan"]["path"]) for g in ("primary","deferred")}
    review = read(inputs["review"]["path"])
    groups = {m["id"]:{"group":group,"family":m["group"]} for group,p in plans.items() for m in p["subjects"]}
    selected = {}
    for g in inputs["groups"].values():
        selected.update(read(g["selected"]["path"]))
    selected.update(read(rt/"selected.json"))
    old = read(review["original_inputs"]["r07_selected"]["path"])
    selected.update({mid:old[mid] for mid,v in review["subjects"].items() if v["mode"]=="carry_recipe"})
    catalog = optional(rt/"control-catalog.json")
    preview = optional(rt/"early-control-full.json") or optional(rt/"early-control-fill.json")
    supplement = optional(rt/"early-control-k8.json")
    if supplement:
        if (supplement["early_sha256"]!=sha(rt/"early-control-full.json") or
                supplement["production_sha256"]!=state["production_sha256"]):
            raise ValueError("k8 projection belongs to another campaign")
        preview={**preview,"matches":supplement["matches"],"at":supplement["at"],
                 "subjects":sorted({r["subject_id"] for r in supplement["matches"]}),
                 "models":[*preview["models"],*supplement["models"]],
                 "admitted":[*preview["admitted"],*(m["id"] for m in supplement["models"] if not supplement["native_first"])]}
    if preview and preview["production_sha256"] != state["production_sha256"]:
        raise ValueError("candidate control catalog belongs to another production batch")
    matched = {m["id"] for m in catalog.get("models",[])}
    candidates = {m["id"] for m in preview.get("models",[])}
    for m in [*preview.get("models",[]), *catalog.get("models",[])]:
        mid = m["id"]
        groups[mid] = dict(group="control" if mid in matched else "preview", family=m["model"]["family"],
                           admitted=mid in preview.get("admitted",[]))
    for mid,choice in selected.items():
        if mid in groups:
            groups[mid]["recipe"] = choice["recipe_id"]
    inv,resources = native_inventory(area,schedule,state,status,groups,inputs,plans,selected)
    planned = future_tasks(inv,schedule,matched,selected,candidates if not catalog else set(),resources)
    studies,seg,seg_plan,aliases = experiments(area.parents[1],inv.rows,area)
    for row in studies:
        groups.setdefault(row["model"],dict(group="study",family="transformer"))
    for alias, mid in aliases.items():
        if mid in groups:
            groups[mid].setdefault("aliases", []).append(alias)
    projected = {r["id"]:r for r in schedule["tasks"]}
    for row in inv.rows.values():
        if row["state"]=="planned" and row["id"] not in projected and row["model"] in selected:
            row["state"]="archived"
    sites=[]
    for name,node in status["nodes"].items():
        if not node.get("ready"):
            continue
        q=node["queue"]
        active=[j for j in q["tasks"] if j["state"]=="running"]
        boards=[card for w in q["workers"] for card in w.get("cards",{}).values()]
        chips=[chip for card in boards for chip in card["chips"].values()]
        observed=all(card.get("process_table_observed") for card in boards)
        observed=observed and all(isinstance(chip.get("processes"),list) for chip in chips)
        sites.append(dict(name=name,boards=node["physical_boards"],chips=len(chips),
            used=sum(bool(chip["processes"]) for chip in chips) if observed else None,
            emptyBoards=sum(bool(c["chips"]) and all(not v["processes"] for v in c["chips"].values())
                            for c in boards) if observed else None,
            observed=q["at"],
            npu=sum(j.get("backend")=="npu" for j in active),cpu=sum(j.get("backend")=="cpu" for j in active)))
    selected_subjects=sum(g["group"] in ("primary","deferred") and m in selected for m,g in groups.items())
    from tide_calibration_report import rows as calibration_rows
    calibrated, calibration = calibration_rows(area.parents[1]/"r3-calibration-20261130",status)
    original_rows=[*inv.rows.values(),*planned]
    if calibration:
        # Keep the authorized single held-out evaluation visible even for an as-yet unaudited model.
        new_held={r["model"] for r in calibrated if r["phase"]=="b-held"}
        original_rows=[r for r in original_rows if not (r["phase"]=="b_confirmation" and r["model"] in new_held and not r["attempts"])]
        for r in original_rows:
            if r["phase"]=="b_confirmation" and not r["attempts"]:
                r["phase"]="b-held"
    sites.append(dict(name=LOCAL,cpu=status["local_cpu"]["counts"].get("running",0),
                      observed=status["local_cpu"].get("observed_unix")))
    npu = status.get("local_npu", status.get("local_stage_a_npu", {}))
    if npu:
        sites.append(dict(name=npu["site"],observed=npu.get("observed_unix"),
                          npu=npu["counts"].get("running",0)+npu.get("calibration_running",0)))
    return dict(at=time.time(), observation=status["observed_unix"], forecastAt=schedule["at"], executionScope=status.get("execution_scope"),
        owner=state["production_sha256"], models=groups, rows=[*original_rows,*studies,*calibrated],
        calibration=calibration, stageAHandoff=optional(area.parents[1]/"r3-k8-handoff-20261130/status.json"),
        localA3=optional(area.parents[1]/"r3-k8-handoff-20261130/local-full/status.json"),
        sites=sites, localStudy=sum(c=="running" for c in seg.get("cases",{}).values()),
        matched=bool(catalog), projectedK8=bool(supplement), previewAt=preview.get("at"), previewSubjects=len(preview.get("subjects",[])),
        relations=(catalog or preview).get("matches",[]), stages=STAGES, timetable=schedule["summary"],
        selected=selected_subjects,
        budget={k:status["physical_budget"].get(k) for k in ("deadline_unix","remaining_device_seconds","allocated_physical_boards")},
        readNotes=dict(inv.notes), segmented=seg.get("comparisons",{}), segmentedModels=seg_plan.get("families",{}))


def render(area, output):
    data = build(area)
    payload = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False)
    template = (Path(__file__).parent/"templates/r3_schedule.html").read_text()
    page = template.replace("<!--R3_DATA-->",payload.replace("<","\\u003c"))
    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as dest:
        name=dest.name
        try:
            dest.write(page)
            dest.flush()
            os.replace(name,output)
        finally:
            Path(name).unlink(missing_ok=True)
    return len(data["rows"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    repo=Path(os.environ.get("TIDE_CLOUD_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
    parser.add_argument("--control",type=Path,default=repo/".local/modelarts-r3/control")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    output=args.output or args.control.parent/"stage-ab.html"
    print(f"{render(args.control.resolve(),output)} task rows · {output}")
