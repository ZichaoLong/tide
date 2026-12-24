"""Soft scheduling information. Only r4_decisions may choose or publish follow-ups."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import median


def r4(task):
    return task.get("metadata", {}).get("r4", {})


@lru_cache(maxsize=1)
def trial_entry():
    return hashlib.sha256(Path(__file__).with_name("trial_rank.py").read_bytes()).hexdigest()


def groups(tasks, design):
    """Known input sets. Match-dependent controls and winners remain conditional."""
    by_stage = defaultdict(lambda: defaultdict(list))
    for k, task in tasks.items():
        m = r4(task)
        if "stage" in m:
            by_stage[m["stage"]][m["model_id"]].append(k)
    if design.get("questions") and design.get("match"):
        trials = by_stage["exploration24"]
        def case(k):
            return r4(tasks[k])["case"]
        first = {m: min(keys,key=lambda k:case(k)["seed"]) for m,keys in trials.items()}
        for name, models in design["fixed_groups"].items():
            if name.startswith("wild-"):
                yield {k for m in models for k in trials[m] if case(k)["sequence_length"] == 128}
            elif all(m in first for m in models):
                yield {first[m] for m in models}
        for anchor in design["match"].values():
            controls = [anchor, *design["groups"]["A"]]
            if all(m in first for m in controls):
                yield {first[m] for m in controls}
    else:
        for models in [*design["fixed_groups"].values(), *design["development_pools"]]:
            if all(m in by_stage["exploration24"] for m in models):
                yield {k for m in models for k in by_stage["exploration24"][m]}
    for models in design["bins"].values():
        if all(m in by_stage["tune4"] for m in models):
            yield {k for m in models for k in by_stage["tune4"][m]}
    for band in range(len(design["budget_edges"])-1):
        lanes = [design["bins"].get(f"b{band}-{f}", []) for f in ("tide", "transformer", "moe")]
        if all(any(m in by_stage["tune24"] for m in lane) for lane in lanes):
            yield {k for lane in lanes for m in lane for k in by_stage["tune24"][m]}


def read_progress(path):
    try:
        with path.open("rb") as stream:
            value = json.loads(stream.read(65536))
        if (type(value["tokens"]) is int and value["tokens"] >= 0 and type(value["step"]) is int
                and value["step"] > 0 and type(value["at"]) in (int, float) and 0 < value["at"] < 1e12):
            return value["tokens"], value["at"], value.get("saved_tokens", 0), value.get("retained")
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        pass
    return None


def scope(task, width, labels):
    c = r4(task)["case"]
    return tuple(c[k] for k in ("model_id", "corpus", "update_tokens", "sequence_length",
                                "microbatch_rows", "precision", "evaluation_tokens")) + (
                                    c["target_tokens"] - c["start_tokens"], width, labels.get("chip_model"),
                                    labels.get("chip_capacity_mib"), c.get("sampling_arm"))


def costs(tasks, states):
    """Comparable uninterrupted observations only. Do not mix resumed generations."""
    samples = defaultdict(list)
    for k, head in states.items():
        if head["state"] != "accepted" or head.get("checkpoint") or not r4(tasks[k]):
            continue
        for obs in head.get("observations", ()):
            if (obs.get("phase") == "execution" and obs.get("coverage") == "complete"
                    and obs.get("seconds", 0) > 0 and not obs.get("peers")):
                labels = obs.get("labels") or (head.get("parts") or [{}])[0].get("labels", {})
                samples[scope(tasks[k], head["variant"], labels)].append(obs["seconds"])
    return {shape: median(values) for shape, values in samples.items()}


def expandable(task):
    meta = r4(task)
    case = meta.get("case", {})
    return (case.get("study") == "R5" and case.get("mode") == "train"
            and meta.get("stage") not in ("probe", "restore") and "scale" in task
            and "capacity" in task and task.get("allow_yield") and task.get("restart") == "checkpoint"
            and len({v["chips"] for v in task["variants"] if v.get("nodes",1) == v.get("max_workers",1) == 1}) > 1)


def summarize(tasks, states, design, readings):
    successors = Counter(p for k,t in tasks.items() for p in t.get("after", ())
                         if states.get(k, {}).get("state") not in ("withdrawn", "accepted"))
    samples = costs(tasks, states)
    targets = defaultdict(dict)
    for shape, seconds in samples.items():
        # Past complete runs of a sibling seed are useful as a forecast only.
        if shape[-3] and shape[-2]:
            targets[shape[:-4] + (shape[-1],)][(shape[-3], shape[-4])] = seconds
    output = {}
    pending = set()
    for key, task in tasks.items():
        row = states.get(key, {})
        if row.get("state") in {"accepted", "withdrawn"} or not r4(task):
            continue
        pending.add(key)
        case = r4(task)["case"]
        start, end = case["start_tokens"], case["target_tokens"]
        sizes = [(v.get("seconds", 0), v["id"]) for v in task["variants"]]
        seconds, width = min(sizes)
        if row.get("state") in {"running", "claimed", "handover"}:
            width = row["variant"]
            seconds = dict((w, t) for t, w in sizes).get(width, seconds)
        basis = "declared"
        labels = (row.get("parts") or [{}])[0].get("labels", {})
        observed = samples.get(scope(task, width, labels))
        if observed:
            seconds, basis = observed, "same_shape"
        fraction = 0
        reading = None
        if end > start:
            # Progress is a global token position including the parent segment.
            point = (row.get("checkpoint") or {}).get("step", 0)*case.get("update_tokens", 0)
            reading = readings.get((key, row.get("generation")))
            if reading and row["state"] == "running":
                tokens, rate = reading
                if start <= tokens <= end:
                    point = max(tokens, point)
                if rate and start <= tokens <= end:
                    seconds = (end - start) / rate
                    basis = "live"
            fraction = min(1., max(0., (point - start)/(end - start)))
        info = output[key] = dict(remaining_s=max(0, seconds*(1-fraction)), basis=basis, fraction=fraction)
        if "scale" in task:
            if expandable(task):
                info.update(widen=True, measure_first=True, successors=successors[key], trial_entry=trial_entry())
                if successors[key]:
                    info["unlock"] = successors[key]
            # Scale unmeasured alternatives by the same speed correction as the current
            # one. Absolute model error should not by itself create a migration opportunity.
            correction = seconds / dict((w,t) for t,w in sizes)[width]
            info["variant_s"] = {w: samples.get(scope(task, w, labels), t*correction) for t,w in sizes}
            if row.get("state") == "running" and reading:
                info.update(generation=row["generation"], step=reading[0] // case["update_tokens"])
                # Opt ordinary R5 segments into same-variant checkpoint relocation.
                # Growth is authorized independently of relocation.
                if (case.get("study") == "R5" and r4(task)["stage"] not in ("probe", "restore")
                        and not task["scale"].get("migrate") and task.get("allow_yield")
                        and task.get("restart") == "checkpoint"):
                    info["relocatable"] = True
                if basis == "live":
                    info["variant_s"][width] = seconds
                    # Authorize comparison with a measured target only when
                    # this generation has its own rate, never a speed prior.
                    if "capacity" in task and design.get("questions") and design.get("match"):
                        info["cross_source_s"] = seconds
                        if (case.get("study") == "R5" and case.get("mode") == "train"
                                and info.get("widen") and task.get("allow_yield")
                                and r4(task)["stage"] not in ("probe", "restore")):
                            info["trial_entry"] = trial_entry()
                            shape = scope(task, width, labels)
                            for (chip, variant), value in targets.get(shape[:-4]+(shape[-1],), {}).items():
                                info.setdefault("target_s", {}).setdefault(chip, {})[variant] = value
    for group in groups(tasks, design):
        left = group & pending
        for k in left:
            info = output[k]
            if len(left) == 1:
                info["unlock"] = info.get("unlock", 0)+1
            # One potential successor, bounded by the current segment prior.
            # It is never counted as committed work or added to the scientific DAG.
            prior = min((v.get("seconds", 0) for v in tasks[k]["variants"]), default=0)
            info["conditional_s"] = max(info.get("conditional_s", 0), prior / len(left))
    return output


class Hints:
    """Rotate a maximum of 64 files per sample. Never wait for a read on the writer."""
    def __init__(self, journal, root):
        self.journal = journal
        self.pilots = None
        research = json.loads((root / "base/inputs/research.json").read_bytes())
        self.design = research["design"]
        self.shard_bytes = {k: 12 * row["full_parameters"] for k, row in research.get("rows", {}).items()
                            if isinstance(row, dict) and type(row.get("full_parameters")) is int}
        self.retained = {}
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="r4-progress")
        self.last = {}
        self.readings = {}
        self.futures = {}
        self.coverage = {}
        self.cursor = ""
        self.rates = {}
        self.coverage_mi = {}

    def __call__(self, tasks, states, now):
        live = {(key, row["generation"]) for key, row in states.items()
                if row["state"] == "running" and r4(tasks[key])}
        completed = [key for key, f in self.futures.items() if f.done()]
        for key in completed:
            sample = self.futures.pop(key).result()
            if sample and sample[3]:
                self.retained[key] = sample[3]
            if key not in live or sample is None:
                continue
            tokens, stamp, saved, _ = sample
            if type(saved) is int and 0 <= saved <= tokens:
                self.coverage_mi[key[0]] = [key[1], saved]
            old = self.last.get(key)
            if old and stamp <= old[1]:
                continue
            speed = None
            if old and tokens > old[0] and 15 <= stamp-old[1] <= 900:
                speed = (tokens-old[0])/(stamp-old[1])
            self.last[key] = (tokens, stamp, now)
            rates = self.rates.setdefault(key, [])
            if speed:
                rates.append(speed)
                del rates[:-7]
            # Do not infer a live scaling ratio from one checkpoint or evaluation pause.
            self.readings[key] = (tokens, median(rates) if len(rates) >= 3 else None)
        for key in list(self.last):
            if key not in live or now-self.last[key][2] > 300:
                del self.last[key], self.readings[key]
                self.rates.pop(key, None)
        for key in sorted(live-self.futures.keys(), key=lambda k: (k[0] <= self.cursor, k[0])):
            if len(self.futures) >= 64:
                break
            self.cursor = key[0]
            self.futures[key] = self.pool.submit(read_progress,
                    self.journal.attempt(states[key[0]]) / "progress-r0.json")
        for name, head in states.items():
            case = r4(tasks[name]).get("case", {})
            if head["state"] == "accepted":
                self.coverage_mi[name] = [head["generation"], case.get("target_tokens", 0)]
            elif head["state"] != "running" or self.coverage_mi.get(name, [0])[0] != head["generation"]:
                self.coverage_mi[name] = [head["generation"], (head.get("checkpoint") or {}).get("step", 0) * case.get("update_tokens", 0)]
        result = summarize(tasks, states, self.design, self.readings)
        for identity, (_, _, observed) in self.last.items():
            if identity[0] in result:
                info = result[identity[0]]
                info["sample_at"] = observed
                rates = self.rates.get(identity, [])
                info["rate_stable"] = bool(len(rates) >= 5 and now-observed <= 120
                                            and max(rates) <= 1.15 * min(rates))
        if self.pilots:
            self.pilots.sample(tasks, states, result, now)
        self.coverage = dict(running=len(live), sampled=len(self.readings),
                             paired=sum(bool(v[1]) for v in self.readings.values()),
                             basis=dict(Counter(h["basis"] for h in result.values())))
        return result

    def close(self):
        if self.pilots:
            self.pilots.pool.shutdown(wait=True,cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)


def stable_pilot(folder, task, row, application_sha, now, report=None):
    """Additional pilot only. Never emit an accepted/complete observation here."""
    from runqlib.capacity import observed_headroom
    info = report if report is not None else {}
    info.update(at=now, reason="等身份核对")

    def read_small(path):
        with path.open("rb") as f:
            return json.loads(f.read(131072))

    try:
        labels = row["parts"][0]["labels"]
        v = next(v for v in task["variants"] if v["id"] == row["variant"])
        case = r4(task)["case"]
        if (
            case["study"] != "R5"
            or case["mode"] != "train"
            or row.get("inspection")
            or row.get("loan")
            or labels.get("reception_tiles") != "1"
        ):
            return None
        info["reason"] = "缺同代进程采样"
        receipt = read_small(folder / "node-0.json")
        meta = receipt["request"]["metadata"]
        if (meta["task"], meta["generation"], meta["variant"]) != (row["task"], row["generation"], row["variant"]):
            return None
        peaks = [s.get("peak_hbm_bytes") or 0 for s in receipt["rank_observations"]]
        if max(peaks, default=0) > 0:
            info["peak_mib"] = round(max(peaks)/2**20, 1)
        if now - row["started_at"] < 300:
            info["reason"] = "未满5分钟"
            return None
        info["reason"] = "缺近期进度"
        progress = read_small(folder / "progress-r0.json")
        profile = json.loads(v["env"]["TIDE_EXECUTION"])
        saved, remainder = divmod(progress["saved_tokens"], case["update_tokens"])
        if abs(now - progress["at"]) > 120:
            return None
        info["reason"] = "等本代保存6步"
        if remainder or saved < progress["first_step"] + 5 or saved > progress["step"]:
            return None
        info["reason"] = "重试或方案变化"
        if (
            progress.get("retries") != 0
            or progress["micro"] != profile["rows"]
            or any(progress[k] != profile[k] for k in ("tier", "tile", "mode"))
        ):
            return None
        info["reason"] = "未核实整组保存"
        group = read_small(folder / "checkpoints" / str(saved) / "complete.json")
        if (
            group["world"] != v["chips"]
            or group["step"] != saved
            or group["variant"] != row["variant"]
            or group["generation"] != row["generation"]
            or [p["rank"] for p in group["ranks"]] != list(range(group["world"]))
        ):
            return None
        info["reason"] = "未核实训练版"
        rank = read_small(folder / "application-r0.json")
        if (
            rank["implementation"] != labels["implementation"]
            or rank["source_sha256"] != application_sha
            or rank["generation"] != row["generation"]
            or rank["variant"] != row["variant"]
            or rank["task"] != row["task"]
            or rank["diagnostic"]
        ):
            return None
        info["reason"] = "采样不足或有争用"
        peak = observed_headroom(receipt, row, labels, progress["at"])
        if peak:
            info["reason"] = "符合"
            # Count distinct verified saves, never two observations of the same manifest.
            return dict(saved=saved, peak_mib=round(peak, 1), until=now + 120, step=progress["step"],
                        first=progress["first_step"], variant=row["variant"], runtime=now-row["started_at"])
        if info.get("peak_mib", 0) > .85 * int(labels["chip_capacity_mib"]):
            info["reason"] = "峰值超过85%"
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        StopIteration,
        ArithmeticError,
        RecursionError,
    ):
        return None


class Pilots:
    """Rotate a bounded number of exact pilot checks off the writer thread."""

    def __init__(self, journal, application):
        self.j = journal
        self.application = application
        self.pending = {}
        self.live = {}
        self.details = {}
        self.last = {}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="capacity-evidence")

    def sample(self, tasks, states, output, now):
        from runqlib.capacity import group

        # A running task can need a wider placement even with no new
        # siblings waiting. Sample full tiers, including mixed profiles.
        pilots = defaultdict(list)
        proven = set()
        for k, r in states.items():
            task = tasks.get(k, {})
            if (not task.get("capacity") or not r.get("parts")
                    or r["state"] not in ("running", "claimed", "handover", "accepted")):
                continue
            level = next(v["memory_level"] for v in task["variants"] if v["id"] == r["variant"])
            slot = group(task, r["parts"][0]["labels"]), level
            if r["state"] == "accepted":
                proven.add(slot)
            else:
                pilots[slot].append((k, r["generation"]))
        keep = {key for slot, cohort in pilots.items() if slot not in proven and len(cohort) >= 2
                for key in cohort if states[key[0]]["state"] == "running" and key[0] in output}
        for key in list(self.pending):
            f = self.pending[key]
            if f.done():
                self.pending.pop(key)
                rec, self.details[key] = f.result()
                if rec:
                    previous = self.live.get(key, {})
                    if (previous.get("until", 0) > now and previous.get("variant") == rec["variant"]
                            and previous.get("first") == rec["first"]
                            and previous["saved"] <= rec["saved"] and previous["step"] <= rec["step"]):
                        rec["initial"] = previous.get("initial", previous["saved"])
                    rec["mature"] = (rec["runtime"] >= 1800 and rec["saved"] >= rec["first"] + 23
                                     and rec.get("initial", rec["saved"]) < rec["saved"])
                    if rec["mature"]:
                        self.details[key]["reason"] = "长期稳定"
                    elif rec["runtime"] >= 1800:
                        self.details[key]["reason"] = "短稳，等24步与两次保存"
                    self.live[key] = rec
                else:
                    self.live.pop(key, None)
        self.live = {k: v for k, v in self.live.items() if k in keep and v["until"] > now}
        self.last = {k: v for k, v in self.last.items() if k in keep}
        self.details = {k:v for k,v in self.details.items() if k in keep and now-v["at"] < 180}
        for key in sorted(keep, key=lambda k: (self.last.get(k, 0), k)):
            if len(self.pending) >= 4:
                break
            if key not in self.pending and now - self.last.get(key, 0) >= 45:
                k, g = key
                self.last[key] = now
                self.pending[key] = self.pool.submit(
                    pilot_sample, self.j.attempt(states[k]), tasks[k], states[k], self.application, now
                )
        for (k, g), sample in self.live.items():
            if output[k].get("generation") == g:
                if sample.get("mature"):
                    output[k]["mature_until"] = sample["until"]
                output[k].update(stable_until=sample["until"], sampled_peak_mib=sample["peak_mib"])


def pilot_sample(*args):
    report = {}
    return stable_pilot(*args, report=report), report
