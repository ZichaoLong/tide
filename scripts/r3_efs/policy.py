"""Resolve a site's execution settings separately from immutable scientific inputs."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from .assets import read
from .ledger import bind, key, publish
from . import target_placement
from tide_worker_profile import qualified_thread_change

from .sites import CPU, LOCAL, MODEL, TARGET as NPU, assignment
DEFAULT = {
    "sites": {
        CPU: {"thread_budget": 160, "default_threads": "auto", "ram_mib": None, "worker_limit": None},
        NPU: {"default_threads": 4, "ram_mib": None, "worker_limit": None},
    },
    "short_hours": 2.0,
    "workers_per_chip": 2,
    "forecast": {
        "chips_per_instance": 8,
        "hbm_mib_per_chip": 65536,
        "ram_mib_per_instance": 1048576,
        "threads_per_instance": 128,
        "cpu_ram_mib": 1048576,
        "shared_slowdown": 1.55,
        "exchange_hours": 0.0,
        "rate_range": [0.8, 1.2],
        "capacity_events": [],
        "instance_chips": [],
    },
}


def positive(value):
    return type(value) is int and value > 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(config, models, tasks):
    if set(config) != set(DEFAULT) or set(config["sites"]) != {CPU, NPU}:
        raise ValueError("execution policy requires sites, short_hours, workers_per_chip and forecast")
    for role, site in config["sites"].items():
        allowed = {
            "threads_by_task",
            "threads_by_model",
            "threads_by_stage",
            "default_threads",
            "thread_budget",
            "ram_mib",
            "worker_limit",
            "allow_thread_change",
            "ram_mib_by_task",
            "ram_mib_by_model",
            "hbm_mib_by_task",
            "hbm_mib_by_model",
        }
        if set(site) - allowed:
            raise ValueError(f"{role}: unknown execution setting {set(site) - allowed}")
        if any(
            v is not None and not positive(v)
            for v in (site.get(k) for k in ("thread_budget", "ram_mib", "worker_limit"))
        ):
            raise ValueError("site limits must be positive integers or null")
        if type(site.get("allow_thread_change", False)) is not bool:
            raise ValueError("allow_thread_change must be boolean")
        if "default_threads" not in site:
            raise ValueError("site requires default_threads")
        widths = [site["default_threads"]]
        for field, names in (
            ("threads_by_task", tasks),
            ("threads_by_model", models),
            ("threads_by_stage", {"prefix", "new_b", "confirmation", "screen", "follow", "original_b"}),
        ):
            overrides = site.get(field, {})
            if not isinstance(overrides, dict) or set(overrides) - names:
                raise ValueError(f"{role}: unknown {field} entry")
            widths.extend(overrides.values())
        for field in ("ram_mib_by_task", "ram_mib_by_model", "hbm_mib_by_task", "hbm_mib_by_model"):
            values = site.get(field, {})
            names = tasks if field.endswith("_task") else models
            if (
                not isinstance(values, dict)
                or set(values) - names
                or not all(positive(v) for v in values.values())
                or role == CPU
                and field.startswith("hbm")
                and values
            ):
                raise ValueError(f"{role}: invalid {field}")
        if any(w != "auto" and not positive(w) for w in widths):
            raise ValueError("thread count must be auto or a positive integer")
    if (
        not number(config["short_hours"])
        or config["short_hours"] < 0
        or not positive(config["workers_per_chip"])
    ):
        raise ValueError("invalid short task window or sharing width")
    sim = config["forecast"]
    if set(sim) != set(DEFAULT["forecast"]) or not all(
        positive(sim[k])
        for k in (
            "chips_per_instance",
            "hbm_mib_per_chip",
            "ram_mib_per_instance",
            "threads_per_instance",
            "cpu_ram_mib",
        )
    ):
        raise ValueError("invalid forecast instance shape")
    if not isinstance(sim["instance_chips"], list) or not all(positive(n) for n in sim["instance_chips"]):
        raise ValueError("instance_chips must be a list of positive instance sizes")
    bounds = sim["rate_range"]
    if not (
        number(sim["shared_slowdown"])
        and sim["shared_slowdown"] >= 1
        and number(sim["exchange_hours"])
        and sim["exchange_hours"] >= 0
        and isinstance(bounds, list)
        and len(bounds) == 2
        and all(number(v) and v > 0 for v in bounds)
        and bounds[0] <= 1 <= bounds[1]
    ):
        raise ValueError("invalid slowdown, speed range or exchange time")
    last = -1
    for event in sim["capacity_events"]:
        if (
            set(event) != {"hour", "chips"}
            or not number(event["hour"])
            or not event["hour"] > last
            or event["hour"] < 0
            or type(event["chips"]) is not int
            or event["chips"] < 0
        ):
            raise ValueError("capacity_events must have increasing hour and nonnegative chip counts")
        last = event["hour"]
    return config


def cpu_candidates(study, rates):
    candidates = []
    for mid, row in study.models.items():
        spec = study.spec(row["binding"])
        prefix = spec["cases"].get("s2-prefix")
        if (
            rates[mid]["backend"] == "cpu"
            and rates[mid]["train_samples"]
            and prefix
            and not prefix.get("parent")
            and all(r == 1 for _, r in row["candidates"])
            and not any(k.startswith(row["binding"] + "/s2-") for k in study.data["paused"])
        ):
            candidates.append(mid)
    return sorted(candidates)


def initial_owners(study, rates, profiles):
    """Fully measured, CPU-origin, single-rank chains form the default local cohort."""
    owners = dict.fromkeys(study.models, NPU)
    for mid in cpu_candidates(study, rates):
        profile = profiles.get("models", {}).get(mid, {})
        if (
            profile.get("binding") == study.models[mid]["binding"]
            and profile.get("batch") == study.spec(study.models[mid]["binding"])["original_batch"]
            and any(v.get("qualified") for v in profile.get("threads", {}).values())
        ):
            owners[mid] = CPU
    return owners


class Policy:
    placement = None

    def __init__(self, release, state, *, manage_target_placement=False):
        self.release, self.state = Path(release), Path(state)
        if manage_target_placement:
            self.placement = target_placement.DEFAULT.copy()
        with (self.release / "baseline-tasks.csv").open(newline="", encoding="utf-8-sig") as f:
            self.rows = {r["task"]: r for r in csv.DictReader(f)}
        self.models = {r["model"] for r in self.rows.values()}
        self.rates = read(self.release / "planning-rates.json")
        self.profiles = read(self.release / "cpu-profiles.json")
        window = self.release / "window-measurements.json"
        evidence = read(window) if window.is_file() else {}
        self.window_rates = evidence.get("profiles", {})
        self.window_floors = evidence.get("reservation_floors", {})
        self.critical = Counter()
        for row in self.rows.values():
            if row["stage"] == "new_b":
                self.critical[row["model"]] = max(self.critical[row["model"]], float(row["hours"]))
        self.matched = defaultdict(set)
        for match in read(self.release / "campaign/campaign/control-catalog.json")["matches"]:
            self.matched[match["control_id"]].add(match["subject_id"])
        self.mode = "finish"
        self.site_rates = {}
        self.config = self.reload()

    def reload(self):
        if self.placement is not None:
            self.placement = target_placement.settings(self.state)
        path = self.state / "execution-policy.json"
        value = read(path) if path.exists() else read(self.release / "execution-policy.json")
        if value != getattr(self, "config", None):
            self.config = validate(value, self.models, self.rows.keys())
            self.revision = hashlib.sha256(
                json.dumps(value, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
        return self.config

    def replace(self, path):
        value = validate(read(path), self.models, self.rows.keys())
        # A concurrent reader can claim work as soon as the current pointer changes.
        # Writers racing on a digest publish identical bytes, including on fixed-shard mounts.
        revision = key(json.dumps(value, sort_keys=True, allow_nan=False))
        bind(self.state / "execution-policies" / (revision + ".json"), value, exclusive=False)
        publish(self.state / "execution-policy.json", value, replace=True)
        return self.reload()

    def site_config(self, role):
        return self.config["sites"][NPU if role == LOCAL else role]

    def threads(self, row, role, backlog, saved=None):
        if row["stage"] == "original_b":
            return int(row["threads_per_rank"] or 4), "frozen_native_worker"
        requested, basis = self.requested_threads(row, role, backlog)
        if saved is None or saved["threads"] == requested:
            return requested, basis if saved is None else "checkpoint"
        old = saved["threads"]
        if not self.site_config(role).get("allow_thread_change", False):
            return old, "checkpoint (thread change disabled)"
        if (
            role != CPU
            or saved["backend"] != "cpu"
            or not qualified_thread_change(
                self.profiles,
                row["model"],
                saved["binding"],
                saved["batch"],
                int(row["batch"]),
                saved["runtime"],
                old,
                requested,
            )
        ):
            return old, f"checkpoint (unqualified change {old} -> {requested})"
        return requested, basis + " (qualified checkpoint change)"

    def requested_threads(self, row, role, backlog):
        site = self.site_config(role)
        for field, identifier in (
            ("threads_by_task", row["task"]),
            ("threads_by_model", row["model"]),
            ("threads_by_stage", row["stage"]),
        ):
            if identifier in site.get(field, {}):
                choice, source = site[field][identifier], field
                break
        else:
            choice, source = site["default_threads"], "default_threads"
        if choice != "auto":
            return choice, source
        if role != CPU:
            return int(row["threads_per_rank"] or 4), "frozen_rank"
        profile = self.profiles.get("models", {}).get(row["model"], {})
        measured = (
            profile.get("threads", {}) if int(profile.get("batch", -1)) == int(row["batch"] or 0) else {}
        )
        budget = site.get("thread_budget") or 160
        candidates = [
            (int(k), v)
            for k, v in measured.items()
            if int(k) <= budget
            and v.get("qualified")
            and v.get("train_tps", 0) > 0
            and v.get("eval_tps", 0) > 0
        ]
        if not candidates:
            return min(4, budget), "A3_4_threads" if budget >= 4 else "unmeasured_narrow_budget"

        def score(item):
            n, stats = item
            sec = (
                int(row["remaining_train_tokens"] or 0) / stats["train_tps"]
                + int(row["eval_tokens"] or 0) / stats["eval_tps"]
            )
            return sec * max(1.0, min(backlog, budget) * n / budget), n

        return min(candidates, key=score)[0], "measured_completion_time"

    def refresh_evidence(self, study):
        """Use only the accepted matching recipe, backend, and measured sharing condition."""
        rates = {}
        for product in study.products.values():
            rec = product["endpoint"]
            if not product.get("attempt") or not rec.get("rate") or rec["rate"] <= 0:
                continue
            observed = product.get("execution", {})
            placement = observed.get("runq", {})
            observations = placement.get("rank_observations", [])
            role = observed.get("site")
            if role != CPU:
                if not observations or any(
                    r["external_seen"] or r["missing_process_samples"] >= r["samples"] for r in observations
                ):
                    continue
                peers = max(r["max_queue_peers"] for r in observations)
            elif role == CPU:
                peers = 0
            else:
                continue
            k = (role, rec["model"], rec["batch"], rec["world"], observed["threads"], peers + 1)
            rates.setdefault(k, []).append(rec["rate"])
        self.site_rates = {k: min(samples) for k, samples in rates.items()}

    def resolve(self, row, role, backlog=1, saved=None):
        threads, basis = self.threads(row, role, backlog, saved)
        profile = self.profiles.get("models", {}).get(row["model"], {})
        point = (
            profile.get("threads", {}).get(str(threads), {})
            if int(profile.get("batch", -1)) == int(row["batch"] or 0)
            else {}
        )
        hours = float(row["hours"])
        ram = int(row["ram_mib_per_rank"] or 4096)
        timing = row["rate_basis"]
        warm = None
        floor = {}
        if role != CPU and row["stage"] != "original_b":
            floor = getattr(self, "window_floors", {}).get(f"{row['model']}/{row['batch']}/{row['ranks']}", {})
            ram = max(ram, floor.get("ram_mib", 0))
            group = "prefix" if row["stage"] == "prefix" else "arm"
            warm = getattr(self, "window_rates", {}).get(
                f"{row['model']}/{row['batch']}/{row['ranks']}/{threads}/{group}"
            )
            if warm:
                ram = max(ram, warm["ram_mib"])
                if warm["train_tps"] and timing != "site_calibration" and int(row["remaining_train_tokens"] or 0) > 0:
                    hours = (int(row["remaining_train_tokens"]) / warm["train_tps"]
                             + int(row["eval_tokens"]) / self.rates[row["model"]]["eval_tps"]) / 3600
                    timing = "local_window_engineering_estimate"
        if role == CPU and row["state"] not in ("imported", "accepted"):
            ref = self.rates[row["model"]]
            if point.get("qualified") and point.get("train_tps", 0) > 0 and point.get("eval_tps", 0) > 0:
                train, ev = point["train_tps"], point["eval_tps"]
                ram = max(ram, math.ceil(point.get("ram_mib", 0)))
                timing = "CPU_development_window"
            else:
                train, ev = ref["train_tps"], ref["eval_tps"]
                timing = "A3_" + ref["backend"] + "_4thread_proxy"
            hours = (
                int(row["remaining_train_tokens"] or 0) / train + int(row["eval_tokens"] or 0) / ev
            ) / 3600
        live = getattr(self, "site_rates", {}).get(
            (role, row["model"], int(row["batch"] or 0), int(row["ranks"]), threads, 1)
        )
        if live and int(row["remaining_train_tokens"] or 0) > 0:
            hours = (
                int(row["remaining_train_tokens"]) / live
                + int(row["eval_tokens"]) / self.rates[row["model"]]["eval_tps"]
            ) / 3600
            timing = "accepted_matching_site_rate"
        placement = self.placement if role == NPU else None
        shared = (
            role != CPU
            and (placement is None or placement["sharing"] != "exclusive")
            and int(row["ranks"] or 1) == 1
            and row["stage"] in ("prefix", "new_b", "original_b")
            and 0 < hours <= self.config["short_hours"]
            and self.config["workers_per_chip"] > 1
        )
        site = self.site_config(role)

        def reservation(field, default):
            return site.get(field + "_by_task", {}).get(
                row["task"], site.get(field + "_by_model", {}).get(row["model"], default)
            )

        ram = reservation("ram_mib", ram)
        hbm = max(int(row["hbm_mib_per_rank"] or 0), floor.get("hbm_mib", 0), (warm or {}).get("hbm_mib", 0))
        if role == LOCAL and row["model"] == MODEL and (int(row["batch"] or 0), int(row["ranks"])) == (64, 4):
            hbm = 61440  # The measured exclusive reservation, with local physical rank order.
        hbm = reservation("hbm_mib", hbm) if role != CPU else 0
        seconds = max(1, math.ceil(hours * 3600))
        width = self.config["workers_per_chip"] if shared else 1
        slowdown = 1 + (width - 1) * (self.config["forecast"]["shared_slowdown"] - 1)
        return dict(
            threads=threads,
            thread_source=basis,
            ram_mib=ram,
            hbm_mib=hbm,
            site=role,
            chip_mode="shared" if shared else "exclusive",
            **({"claim_mode": placement["claim"], "sharing_mode": placement["sharing"]} if placement else {}),
            share_width=width,
            estimated_seconds=seconds,
            reservation_seconds=math.ceil(seconds * slowdown),
            timing_source=timing,
            policy_revision=self.revision,
            allow_thread_change=self.site_config(role).get("allow_thread_change", False),
        )

    def priority(self, row, preferred, mode):
        mid = row["model"]
        dev = row["stage"] in ("screen", "follow") or (row["stage"] == "prefix" and "/s2-" not in row["task"])
        needed = {mid, *self.matched.get(mid, ())} if dev else {mid}
        rank = min((preferred.get(m, len(preferred)) for m in needed), default=len(preferred))
        if row.get('k1_probe'):
            rank = -1
        weight = (
            min(self.critical[m] for m in needed)
            if mode == "first-results"
            else -max(self.critical[m] for m in needed)
        )
        # At equal user and critical-path priority, give a capable instance the wider work first.
        width = -int(row["ranks"]) if mode == "finish" else 0
        return (row["stage"] == "original_b", rank, row["stage"] != "confirmation", weight, width)

    def work_context(self, w, study, recovery=None):
        """Read the actual parent and remaining exposure before reserving this generation."""
        row = dict(self.rows[w["name"]])
        case = None
        checkpoint = None
        tokens = 0
        if w["kind"] == "segment":
            spec = study.spec(w["binding"])
            case = spec["cases"][w["case"]]
            task = spec["tasks"][case["task"]]
            resume = (recovery or {}).get("record") or study.initial_resume(w["binding"], w["case"], w["limit"])
            if resume is None and row["stage"] == "follow":
                resume = study.products[w["binding"], w["case"] + "@1179648"]["records"]["resume.json"]
            if resume:
                tokens = resume["tokens"]
                source = resume["ranks"][0]
                batch = case["batch"]
            elif case.get("prefix_case"):
                product = study.products[w["binding"], case["prefix_case"] + "@1048576"]
                source = product["records"]["resume.json"]["ranks"][0]
                batch = task["batch_size"]
            else:
                source = case.get("parent")
                batch = task["batch_size"]
            if source:
                producing = source.get("execution_profile") or {}
                checkpoint = dict(
                    threads=producing.get("threads", task.get("cpu_threads", 4)),
                    backend=producing.get("backend", case.get("parent_backend") or "npu"),
                    runtime=producing.get("runtime"),
                    binding=w["binding"],
                    batch=batch,
                )
        elif w["kind"] == "native":
            tokens = (recovery or {}).get("observation", {}).get("checkpoint", {}).get("tokens", 0)
        before = int(row["remaining_train_tokens"] or 0)
        after = min(before, max(0, int(row["target_tokens"]) - tokens))
        if after != before:
            evaluation = int(row["eval_tokens"] or 0) / self.rates[row["model"]]["eval_tps"] / 3600
            row["hours"] = max(0, float(row["hours"]) - evaluation) * after / before + evaluation
            row["remaining_train_tokens"] = after
        return row, checkpoint

    def work_settings(self, w, role, backlog, study, recovery=None):
        row, checkpoint = self.work_context(w, study, recovery)
        settings = self.resolve(row, role, backlog, checkpoint)
        if role == NPU and w["kind"] in ("held", "segment") and getattr(study.ledger, "target_memory", None):
            site = self.site_config(role)
            settings.update(hbm_batch=study.spec(w["binding"])["cases"][w["case"]]["batch"],
                            hbm_stage=row["stage"],
                            manual_hbm_mib=site.get("hbm_mib_by_task", {}).get(w["name"],
                                           site.get("hbm_mib_by_model", {}).get(w["model"], 0)))
        return {
            **settings,
            "remaining_train_tokens": row["remaining_train_tokens"],
            "target_tokens": int(row["target_tokens"]),
        }

    def work(self, items, role, strategy, study=None):
        self.reload()
        result = []
        for w in items:
            r = self.rows[w["name"]]
            if study is None:
                resolved = self.resolve(r, role, len(items))
            else:
                prev = study.ledger.inspect(w["name"])[1] if key(w["name"]) in study.seen else None
                resolved = self.work_settings(w, role, len(items), study, (prev or {}).get("recovery"))
            result.append({**w, **resolved, "backend": "cpu" if role == CPU else "npu"})
        preferred = {m: i for i, m in enumerate(strategy["prefer_models"])}
        self.mode = strategy["mode"]
        for w in result:
            if "hbm_batch" in w:
                w["hbm_preferred"] = self.priority(self.rows[w["name"]], preferred, self.mode)[1] < len(preferred)

        def order(w):
            r = self.rows[w["name"]]
            return (not w.get("k1_probe"), *self.priority(r, preferred, self.mode), w["order"], -w["world"], w["name"])

        return sorted(result, key=order)

    def inputs(self, study, owners, role):
        from .dispatch import native_objects

        catalog = read(self.release / "objects.json")
        hashes = {k for k, v in catalog.items() if "data" in v["roles"]}
        for mid, model in study.models.items():
            formal = model["binding"]
            dev = model.get("development_binding", formal)
            for b in {formal, dev}:
                for name, c in study.spec(b)["cases"].items():
                    if b != (formal if name.startswith("s2-") else dev):
                        continue
                    if assignment((owners[mid], 0), name.startswith("s2-"))[0] != role:
                        continue
                    if c.get("parent"):
                        h = c["parent"]["sha256"]
                        # A verified onsite s2 handoff belongs to checkpoint storage.
                        if not (getattr(study, 'trial', None) and b == study.trial.binding and name.startswith('s2-')
                                and h not in catalog):
                            hashes.add(h)
                    point = study.data["paused"].get(b + "/" + name, {})
                    hashes.update(r["sha256"] for r in point.get("ranks", []))
                    anchor = study.data.get("warm_starts", {}).get(b + "/" + name, {})
                    hashes.update(r["sha256"] for r in anchor.get("resume", {}).get("ranks", []))
                    for key, v in study.data["endpoints"].get(b, {}).items():
                        if key.split("@")[0] == name and name.endswith("-prefix"):
                            hashes.update(r["sha256"] for r in v["endpoint"]["checkpoints"])
            native = study.data["native"].get(mid, {})
            if role == NPU and mid in study.fillers:
                if native.get("resume"):
                    hashes.add(native["resume"]["sha256"])
                hashes.update(native_objects(study.release, native["fingerprint"]))
        return {k: catalog[k] for k in sorted(hashes)}
