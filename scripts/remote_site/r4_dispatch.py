"""Soft scheduling information. Only r4_decisions may choose or publish follow-ups."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import median


def r4(task):
    return task.get("metadata", {}).get("r4", {})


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
            return value["tokens"], value["at"]
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        pass
    return None


def scope(task, width):
    c = r4(task)["case"]
    return tuple(c[k] for k in ("model_id", "corpus", "update_tokens", "sequence_length",
                                "microbatch_rows", "precision", "evaluation_tokens")) + (
                                    c["target_tokens"] - c["start_tokens"], width)


def costs(tasks, states):
    """Comparable uninterrupted observations only. Do not mix resumed generations."""
    samples = defaultdict(list)
    for k, head in states.items():
        if head["state"] != "accepted" or head.get("checkpoint") or not r4(tasks[k]):
            continue
        for obs in head.get("observations", ()):
            if (obs.get("phase") == "execution" and obs.get("coverage") == "complete"
                    and obs.get("seconds", 0) > 0 and not obs.get("peers")):
                samples[scope(tasks[k], head["variant"])].append(obs["seconds"])
    return {shape: median(values) for shape, values in samples.items()}


def summarize(tasks, states, design, readings):
    samples = costs(tasks, states)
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
        observed = samples.get(scope(task, width))
        if observed:
            seconds, basis = observed, "same_shape"
        fraction = 0
        if end > start:
            # Progress is a global token position including the parent segment.
            point = (row.get("checkpoint") or {}).get("step", 0)*case["update_tokens"]
            reading = readings.get((key, row.get("generation")))
            if reading and row["state"] == "running":
                tokens, rate = reading
                if start <= tokens <= end:
                    point = max(tokens, point)
                if rate and start <= tokens <= end:
                    seconds = (end - start) / rate
                    basis = "live"
            fraction = min(1., max(0., (point - start)/(end - start)))
        output[key] = dict(remaining_s=max(0, seconds*(1-fraction)), basis=basis, fraction=fraction)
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
        self.design = json.loads((root / "base/inputs/research.json").read_bytes())["design"]
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="r4-progress")
        self.last = {}
        self.readings = {}
        self.futures = {}
        self.coverage = {}
        self.cursor = ""

    def __call__(self, tasks, states, now):
        live = {(key, row["generation"]) for key, row in states.items()
                if row["state"] == "running" and r4(tasks[key])}
        completed = [key for key, f in self.futures.items() if f.done()]
        for key in completed:
            sample = self.futures.pop(key).result()
            if key not in live or sample is None:
                continue
            tokens, stamp = sample
            old = self.last.get(key)
            if old and stamp <= old[1]:
                continue
            speed = None
            if old and tokens > old[0] and 15 <= stamp-old[1] <= 900:
                speed = (tokens-old[0])/(stamp-old[1])
            self.last[key] = (tokens, stamp, now)
            self.readings[key] = (tokens, speed)
        for key in list(self.last):
            if key not in live or now-self.last[key][2] > 300:
                del self.last[key], self.readings[key]
        for key in sorted(live-self.futures.keys(), key=lambda k: (k[0] <= self.cursor, k[0])):
            if len(self.futures) >= 64:
                break
            self.cursor = key[0]
            self.futures[key] = self.pool.submit(read_progress,
                    self.journal.attempt(states[key[0]]) / "progress-r0.json")
        result = summarize(tasks, states, self.design, self.readings)
        self.coverage = dict(running=len(live), sampled=len(self.readings),
                             paired=sum(bool(v[1]) for v in self.readings.values()),
                             basis=dict(Counter(h["basis"] for h in result.values())))
        return result

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
