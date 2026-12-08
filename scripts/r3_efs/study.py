"""Derive the ready R3 work from sealed inputs and the accepted generation of each task."""

from collections import Counter
import time

from .sites import LOCAL, SITE_FINAL, assignment, model_seal
from .assets import read, sha
from .dispatch import hardware_class
from .ledger import Claim, bind, key, publish
from tide_calibration_plan import M388, M475, MI, SCREEN, FOLLOW, FORMAL, digest, pairs
from tide_calibration_rules import control_order, formal_entry, frontier, persistent_reversals, seal_cohort
from tide_portable import require

DEFAULT_STRATEGY = dict(mode="finish", fillers=True, prefer_models=[])


def covered_capacity(chips, ranks, hbm_mib, proofs):
    """True if this instance cannot offer an untried group of this size."""
    chips = [p for p in chips if p is None or p["total_mib"] >= hbm_mib]
    if len(chips) < ranks:
        return True
    for rec in proofs:
        previous = rec["capacity_oom"]["profile"]
        population = hardware_class(previous)
        if all(p is not None and hardware_class(p) == population for p in chips):
            # The best group has the largest possible minimum per-chip capacity.
            best = sorted((p["available_mib"] for p in chips), reverse=True)[ranks - 1]
            if best <= previous["available_mib"]:
                return True
    return False


def exclusion_summary(row):
    base = {k: row[k] for k in ("batch", "ranks", "limit", "kind")}
    proof = row["proof"]
    if row["kind"] == "capacity_oom":
        return {**base, "evidence_task": proof["task"], "generation": proof["generation"],
                "profile": proof["capacity_oom"]["profile"]}
    return {**base, "max_candidate_ranks": proof["max_candidate_ranks"], "strategy_sha256": digest(proof)}


class Study:
    def __init__(self, release, state, results, ledger, *, object_dirs=()):
        self.release, self.control, self.results, self.ledger = release, release, results, ledger
        self.directory = state
        self.object_dirs = object_dirs
        self.manifest = read(release / "release.json")
        self.data = read(release / "study.json")
        self.models = self.data["models"]
        self.capacity_watch = {(r["model"], r["batch"], r["ranks"]) for r in self.data.get("capacity_watch", [])}
        self.capacity_by_model = {}
        self.capacity_sessions = []
        self.oom_reviews = None
        self.frontier_strategy = DEFAULT_STRATEGY
        self.policy = read(release / "policy.json")["models"]
        require(self.policy.keys() == self.models.keys(), "dispatch policy has a different cohort")
        self.fillers = {m for m, r in self.policy.items() if r.get("native_role") == "filler"}
        self.specs = {}
        for mid, batch, ranks in self.capacity_watch:
            require(mid in self.models and (batch, ranks) in map(tuple, self.models[mid]["candidates"]),
                    "capacity review arm is missing from the frozen candidates")
        self.native = dict(self.data["completed"])
        self.endpoints = {}
        self.products = {}
        self.confirmed = {}
        self.blocked = {}
        self.decisions = {}
        self.seen = {}
        self.terminal = set()
        self.accepted = {}
        self.review = {}
        self.state = dict(endpoints=self.endpoints, decisions=self.decisions, model_review=self.review)
        self.seal = None
        self.finished = False
        self.exchange = None
        self.names = {r["task"]: m for m, r in self.data["native"].items()}
        for b, points in self.data["endpoints"].items():
            for n, p in points.items():
                # Prefix weights are portable; calibration rates used for selection belong to this execution site.
                if p["endpoint"]["case"].endswith("-prefix"):
                    self.add_segment(b, n, p)
        reps = {}
        for m, r in sorted(
            self.models.items(),
            key=lambda item: (
                not item[1]["parents"].get("2026112001"),
                -(item[1]["legacy_hours"] or 0),
                item[0],
            ),
        ):
            group = (
                m
                if m in (M388, M475)
                else r["family"]
                if r["family"] != "tide"
                else "low"
                if m.startswith("low-activity-")
                else "exchange"
                if m.startswith("exchange-")
                else "fast"
                if 0 < (r["legacy_hours"] or 0) < 72 and "timed" not in m
                else None
            )
            if group:
                reps.setdefault(group, m)
        self.representatives = set(reps.values())
        for m in read(release / "campaign/campaign/control-catalog.json")["matches"]:
            if m["subject_id"] in (M388, M475):
                self.representatives.add(m["control_id"])

    def attach_sites(self, role, owners, *, initialize=False):
        from .exchange import Exchange

        self.exchange = Exchange(self, role, owners, initialize=initialize)
        return self.exchange

    trial = None
    rolling_confirmations = False

    def decision_file(self, binding):
        if self.trial:
            return self.trial.decision_file(binding)
        return self.directory / "decisions" / (binding + ".json")

    def final_dir(self):
        return self.trial.final_dir() if self.trial else self.results

    def accepted_dir(self, name):
        return self.trial.accepted_dir(name) if self.trial else self.results

    def spec(self, b):
        if b not in self.specs:
            p = self.release / "specs" / (b + ".json")
            require(sha(p) == b, "model specification changed")
            self.specs[b] = read(p)
        return self.specs[b]

    def is_published(self, b, n):
        return (b, n) in self.products

    def initial_resume(self, binding, case, limit):
        """A transport checkpoint can skip work only after the target accepts its own screening trajectory."""
        name = binding + "/" + case
        anchor = self.data.get("warm_starts", {}).get(name)
        if anchor and limit == FOLLOW:
            target = self.products.get((binding, f"{case}@{SCREEN}"))
            first = anchor["screen_ancestry"]
            rejected = self.directory / "discarded-anchors" / (key(name) + ".json")
            if target and target.get("attempt") and not rejected.is_file():
                ep = target["endpoint"]
                observed = [r.get("state_sha256") for r in ep["checkpoints"]]
                if (ep.get("efs_timing") and first["plan"] == ep["plan"] and first["case"] == case
                        and first["tokens"] == ep["tokens"] == SCREEN and first["coverage"] == ep["coverage"]
                        and first["states"] == observed and all(observed)):
                    point = anchor["resume"]
                    if not self.object_dirs or all(any((d / rank["sha256"]).is_file() for d in self.object_dirs)
                                                   for rank in point["ranks"]):
                        return point
        paused = self.data["paused"].get(name)
        return paused if paused and paused["tokens"] <= limit else None

    def strategy(self):
        try:
            return read(self.directory / "strategy.json")
        except FileNotFoundError:
            return dict(self.data.get("initial_strategy", {**DEFAULT_STRATEGY, "prefer_models": []}))

    def set_strategy(self, mode, fillers, models, max_candidate_ranks=None):
        require(mode in ("finish", "first-results") and type(fillers) is bool, "未知派发策略")
        unknown = set(models) - self.models.keys()
        require(not unknown, "模型不在本批清单中 " + ", ".join(sorted(unknown)))
        value = dict(mode=mode, fillers=fillers, prefer_models=list(dict.fromkeys(models)))
        if max_candidate_ranks is not None:
            require(type(max_candidate_ranks) is int and max_candidate_ranks > 0, "候选 rank 上限须为正整数")
            value["max_candidate_ranks"] = max_candidate_ranks
        bind(self.directory / "strategies" / (digest(value) + ".json"), value, not self.ledger.static)
        publish(self.directory / "strategy.json", value, replace=True)
        return value

    def capacity_proofs(self, mid, batch, ranks, limit):
        row = self.models[mid]
        binding = row.get("development_binding", row["binding"])
        return [r for r in self.ledger.capacity_failures.values()
                if (r["capacity_oom"]["binding"], r["capacity_oom"]["model"], r["capacity_oom"]["batch"], r["capacity_oom"]["ranks"])
                == (binding, mid, batch, ranks) and r["capacity_oom"]["limit"] <= limit]

    def capacity_placement(self, work, chips, *, after_claim=False):
        """Return the prospective request and a wait reason for this instance."""
        if work["kind"] != "segment" or "-g" not in work["case"]:
            return work, None
        if work["case"].startswith(("s0-", "s1-")):
            formal = self.models[work["model"]]["binding"]
            frozen = formal in self.decisions or (
                after_claim and self.decision_file(formal).is_file())
            if frozen:
                return work, "formal_recipe_frozen"
            policy = self.strategy() if after_claim else self.frontier_strategy
            if not work.get("k1_probe") and work["world"] > policy.get("max_candidate_ranks", work["world"]):
                return work, "candidate_deferred_by_policy"
        if not self.ledger.capacity_failures:
            return work, None
        c = self.spec(work["binding"])["cases"][work["case"]]
        proofs = self.capacity_proofs(work["model"], c["batch"], c["ranks"], work["limit"])
        eligible = [p for p in chips.values() if p["total_mib"] >= work["hbm_mib"]]
        if not proofs or len(eligible) < c["ranks"]:
            return work, None  # The normal placement path reports an instance width or HBM shortage.
        if covered_capacity(eligible, c["ranks"], work["hbm_mib"], proofs):
            return work, "capacity_exhausted_on_instance"
        reviewed = [p for p in proofs if p.get("status") == "reviewed" and p["task"] == work["name"]]
        if reviewed:
            g, previous, _ = self.ledger.inspect(work["name"])
            if previous and previous["status"] == "blocked" and any(p["generation"] == g for p in reviewed):
                work = {**work, "reviewed_generation": g}
        floor = work["hbm_mib"]
        for rec in proofs:
            previous = rec["capacity_oom"]["profile"]
            hardware = hardware_class(previous)
            if sum(hardware_class(p) == hardware for p in eligible) >= c["ranks"]:
                # The private runq chooses the actual chips. Bind its request to the next untried
                # GiB class, so a group on the old small chips cannot win this larger-capacity trial.
                floor = max(floor, previous["available_mib"] + 1024)
        if floor > work["hbm_mib"]:
            if sum(p["available_mib"] >= floor for p in eligible) < c["ranks"]:
                return work, "waiting_for_untried_chip_group"
            return {**work, "capacity_hbm_floor_mib": floor, "hbm_mib": floor}, None
        return work, None

    def refresh_capacity(self):
        # A new owner advertises its best observed idle chip sizes before deriving ready work.
        now = time.time()
        self.capacity_sessions = []
        if not self.ledger.capacity_failures:
            return
        for path in (self.results / "sessions").glob("*/status.json"):
            record = read(path)
            if (record.get("state") == "running" and abs(now - record["at"]) <= self.ledger.lease
                    and not path.with_name("drain.json").exists()):
                self.capacity_sessions.append(record.get("chip_profiles", [None] * record.get("healthy_chips", 0)))

    def capacity_exclusions(self, mid, strategy):
        if getattr(self, "exchange", None) and self.exchange.assignments[mid][0] == LOCAL:
            return []
        if not self.ledger.capacity_failures and not strategy.get("max_candidate_ranks"):
            return []
        row = self.models[mid]
        binding = row.get("development_binding", row["binding"])
        spec = self.spec(binding)
        end = self.endpoints.get(binding, {})
        exclusions = []
        for batch, ranks in spec["candidates"]:
            for limit in (SCREEN, FOLLOW):
                points = [f"s{s}-g{batch}r{ranks}@{limit}" for s in (0, 1)]
                if all(n in end for n in points):
                    continue
                proofs = [r for r in self.capacity_proofs(mid, batch, ranks, limit) if r["capacity_oom"]["limit"] == limit]
                capped = ranks > strategy.get("max_candidate_ranks", ranks)
                if not capped and not proofs:
                    continue
                names = [f"seg/{binding}/{n}" for n in points]
                in_flight = [self.ledger.inspect(name)[2] for name in names if key(name) in self.seen]
                if any(c and (c["owner"] == self.ledger.owner or not self.ledger.expired(c["owner"])) for c in in_flight):
                    break
                c = spec["cases"][points[0].split("@")[0]]
                hbm = c["hbm_mib"]
                if proofs and getattr(self, "execution_policy", None):
                    remaining = (f"seg/{binding}/{n}" for n in points if n not in end)
                    policy = self.execution_policy
                    # The target can probe another hardware class independently of a foreign reservation.
                    site = policy.site_config("target-npu") if getattr(self.ledger, "target_memory", None) else None
                    requests = [(site.get("hbm_mib_by_task", {}).get(task, site.get("hbm_mib_by_model", {}).get(mid, 1))
                                 if site is not None else policy.resolve(policy.rows[task], "target-npu")["hbm_mib"])
                                for task in remaining if task in policy.rows]
                    if requests:
                        hbm = min(requests)
                observed = self.capacity_sessions or any(p.get("status") != "reviewed" for p in proofs)
                if proofs and observed and all(covered_capacity(chips, ranks, hbm, proofs) for chips in self.capacity_sessions):
                    # Preserve a deterministic, directly auditable generation (including its original limit).
                    evidence = min(proofs, key=lambda p: (p["capacity_oom"]["limit"],
                                                           -p["capacity_oom"]["profile"]["available_mib"],
                                                           p["task"], p["generation"]))
                    exclusions.append(dict(batch=batch, ranks=ranks, limit=evidence["capacity_oom"]["limit"],
                                           kind="capacity_oom", proof=evidence))
                    break
                if capped:
                    exclusions.append(dict(batch=batch, ranks=ranks, limit=limit, kind="not_tested", proof=strategy))
                    break
        return exclusions

    def capacity_status(self, sessions, strategy):
        reviewed = self.capacity_watch | {(p["capacity_oom"]["model"], p["capacity_oom"]["batch"],
                                        p["capacity_oom"]["ranks"]) for p in self.ledger.capacity_failures.values()}
        for name in self.ledger.capacity_reviews:
            if name in self.blocked:
                mid = self.task_model(name)
                _, binding, point = name.split("/")
                case = self.spec(binding)["cases"][point.split("@")[0]]
                reviewed.add((mid, case["batch"], case["ranks"]))
        observed_widths = [s.get("healthy_chips", 0) for s in sessions.values() if s.get("state") == "running"
                           and abs(time.time() - s.get("at", 0)) <= self.ledger.lease and not s.get("drain_requested")]
        out = {}
        for mid, batch, ranks in sorted(reviewed):
            row = self.models[mid]
            exchange = getattr(self, "exchange", None)
            owner = assignment(exchange.assignments[mid], False)[0] if exchange else "target-npu"
            binding = row.get("development_binding", row["binding"])
            decision = self.decisions.get(row["binding"], {})
            exclusions = decision.get("capacity_exclusions", []) if decision else self.capacity_exclusions(mid, strategy)
            omitted = next((r for r in exclusions if (batch, ranks) == (r["batch"], r["ranks"])), None)
            stages = {}
            for label, limit in (("screen", SCREEN), ("follow", FOLLOW)):
                stage = []
                for seed in range(2):
                    case = f"s{seed}-g{batch}r{ranks}"
                    n = f"{case}@{limit}"
                    name = f"seg/{binding}/{n}"
                    _, last, claim = self.ledger.inspect(name)
                    if (binding, n) in self.products:
                        state = "accepted"
                    elif claim:
                        state = "claimed"
                    elif name in self.blocked:
                        state = "needs_capacity_review" if (last or {}).get("capacity_review_count") else "requires_diagnosis"
                    elif omitted and limit >= omitted["limit"]:
                        state = omitted["kind"]
                    elif decision:
                        state = "not_selected"
                    elif exchange and owner != exchange.site:
                        state = "assigned_to_peer"
                    elif limit == FOLLOW and (binding, f"{case}@{SCREEN}") not in self.products:
                        state = "awaiting_screen"
                    elif seed and (mid, batch, ranks) in self.capacity_watch and stage[0]["state"] != "accepted":
                        state = "waiting_for_first_seed"
                    elif observed_widths and max(observed_widths) < ranks:
                        state = "waiting_for_wider_instance"
                    else:
                        state = "awaiting_admission" if limit == SCREEN else "conditional_follow"
                    stage.append(dict(task=name, state=state, generation=(claim or last or {}).get("generation")))
                stages[label] = stage
            proofs = self.capacity_proofs(mid, batch, ranks, FOLLOW)
            out[f"{mid}/{batch}/{ranks}"] = dict(
                **stages, assigned_site=owner, exclusions=[exclusion_summary(x) for x in exclusions
                                         if (x["batch"], x["ranks"]) == (batch, ranks)],
                target_failures=[dict(task=p["task"], generation=p["generation"], profile=p["capacity_oom"]["profile"])
                                 for p in proofs],
                formal_recipe={k: decision[k] for k in ("batch", "ranks", "basis")} if decision else None)
        return out

    def selection_exclusions(self):
        chosen = {d["model"]: d.get("capacity_exclusions", []) for d in self.decisions.values()}
        return {mid: [exclusion_summary(r) for r in rows] for mid, rows in {**self.capacity_by_model, **chosen}.items()
                if rows}

    def task_model(self, name):
        if name in self.names:
            return self.names[name]
        if name.startswith("held/") and name[5:] in self.models:
            return name[5:]
        parts = name.split("/")
        if self.trial and len(parts) == 3 and parts[0] == 'seg' and any(key(name) in h for h in self.trial.keys.values()):
            return self.trial.spec['model']
        if len(parts) == 3 and parts[0] == "seg":
            binding, point = parts[1:]
            case, _, limit = point.rpartition("@")
            for mid, row in self.models.items():
                active = row["binding"] if case.startswith("s2-") else row.get("development_binding", row["binding"])
                if active == binding:
                    c = self.spec(binding)["cases"].get(case)
                    if c and limit in map(str, c["milestones"]):
                        return mid
        raise ValueError("unknown task in the frozen EFS campaign: " + name)

    def save(self):
        # frontier() proposes a decision. ready() publishes the single shared choice.
        pass

    def retire_frozen_calibrations(self, assigned):
        """Release abandoned development claims; the live owner drains its own exact queue key."""
        choices = {}
        for formal, decision in self.decisions.items():
            model = decision["model"]
            row = self.models[model]
            dev = row.get("development_binding") or row["binding"]
            if (formal == row["binding"] == decision.get("model_binding") and dev == decision.get("development_binding")
                    and (assigned is None or model in assigned)
                    and assignment(self.exchange.assignments[model], False)[0] == self.exchange.site):
                choices[dev] = decision
        own, observing, verified = set(), {}, set()
        for folder, name in self.seen.items():
            if folder in self.terminal or not name.startswith("seg/"):
                continue
            _, dev, point = name.split("/")
            decision = choices.get(dev)
            if not decision or not point.startswith(("s0-g", "s1-g")):
                continue
            _, previous, owner = self.ledger.inspect(name)
            if not owner:
                continue
            if dev not in verified:
                try:
                    frozen = read(self.decision_file(decision["model_binding"]))
                except FileNotFoundError:
                    continue
                if frozen != decision:
                    continue
                verified.add(dev)
            claim = Claim(**owner)
            if claim.owner == self.ledger.owner:
                own.add(claim.token)
                continue
            if self.ledger.static:
                # Only a restarted writer for its explicit, single-writer shard can close a predecessor.
                if assigned is None:
                    continue
            else:
                if claim.owner in observing:
                    continue
                report = self.results / "sessions" / claim.owner / "status.json"
                try:
                    stopped = read(report).get("state") == "stopped"
                except FileNotFoundError:
                    stopped = False
                if not stopped and not self.ledger.expired(claim.owner):
                    observing[claim.owner] = self.ledger.observed[claim.owner][0]
                    continue
            prior = previous or {}
            self.ledger.decide(claim, "released", reason="formal_recipe_frozen",
                               recovery=prior.get("recovery"), failures=prior.get("failures", 0))
        return own, observing

    def add_segment(self, b, n, p):
        self.endpoints.setdefault(b, {})[n] = p["endpoint"]
        self.products[b, n] = p
        rec = p["endpoint"]
        if rec["tokens"] in (SCREEN, FOLLOW) and "efs_timing" in rec:
            spec = self.spec(b)
            seed = spec["seed_order"].index(rec["seed"])
            try:
                pairs(spec, self.endpoints[b], rec["tokens"], seed)
            except ValueError as exc:
                self.review[rec["model"]] = str(exc)

    def refresh(self, *, review_oom=False):
        trial = self.trial
        if trial:
            trial.read_fallback()
            trial.apply(self)
            if trial.private and review_oom and self.oom_reviews and not getattr(trial, 'enrolled_review', False):
                self.oom_reviews.enroll_legacy(trial)
                trial.enrolled_review = True
        if self.oom_reviews is not None:
            self.oom_reviews.scan(write=review_oom)
        memory = getattr(self.ledger, "target_memory", None)
        if memory:
            memory.refresh_live(self.directory)
        directory = self.directory / "tasks"
        for folder in (trial.folders() if trial else directory.glob("*")):
            if folder.name in self.terminal:
                continue
            if folder.name not in self.seen:
                try:
                    self.seen[folder.name] = read(folder / "1/owner.json")["task"]
                except FileNotFoundError:
                    continue
            name = self.seen[folder.name]
            require(key(name) == folder.name, "task directory and owner differ")
            _, d, _ = self.ledger.inspect(name)
            self.blocked.pop(name, None)
            if not d or d["status"] not in ("completed", "blocked"):
                continue
            p = d["product"]
            if d["status"] == "blocked":
                if self.ledger.capacity_failures.get((name, d["generation"]), {}).get("status") != "reviewed":
                    self.blocked[name] = d["reason"]
                continue
            self.terminal.add(folder.name)
            self.accepted[name] = dict(task=name, generation=d["generation"], product=p)
            if name in self.names:
                self.native[self.names[name]] = p
            elif name.startswith("held/"):
                self.confirmed[p["model"]] = p
            else:
                _, b, n = name.split("/")
                self.add_segment(b, n, p)
        for file in (trial.decisions() if trial else (self.directory / "decisions").glob("*.json")):
            if file.stem not in self.decisions:
                self.decisions[file.stem] = read(file)
        if not self.exchange and self.seal is None and (self.results / "cohort.json").is_file():
            self.seal = read(self.results / "cohort.json")
        if self.exchange:
            self.exchange.refresh()
        self.refresh_capacity()
        if trial and review_oom and trial.revised:
            trial.consider_fallback(self)
            if trial.fallback:
                self.refresh(review_oom=True)

    def build_seal(self):
        scope = getattr(self.exchange, "scope", None)
        members = scope["models"] if scope else self.models
        if any(self.models[mid]["binding"] not in self.decisions for mid in members):
            return None
        root = self.release / "campaign/campaign"
        seal = seal_cohort(root, self.models, self.decisions, self.endpoints,
                           sha(root / "model-manifest.json"), sha(root / "stage-a-report.json"),
                           **({"scope": scope} if scope else {}))
        if seal:
            if self.exchange:
                for entry in seal["models"].values():
                    b = entry["binding"]
                    group = self.endpoints[b]
                    if not self.exchange.proof.parent_ready(b, group[entry["case"] + "@" + str(FORMAL)], group):
                        return None
            seal["confirmation_worker_sha256"] = sha(self.release / "worker/tide_calibration_products.py")
        return seal

    def ready(self, assigned=None, *, readonly=False, strategy=None, all_sites=False, include_capacity_waits=False):
        self.refresh(review_oom=not readonly)
        scope = getattr(self.exchange, "scope", None)
        authority = bool(scope) or not self.exchange or self.exchange.site == "target-npu"
        if self.seal and self.exchange and not authority and not readonly:
            bind(self.results / "cohort.json", self.seal, not self.ledger.static)
        if strategy is None:
            strategy = self.strategy()
        self.frontier_strategy = strategy
        if not readonly:
            for name, accepted in self.accepted.items():
                dest = self.accepted_dir(name) / "accepted" / (key(name) + ".json")
                if not dest.exists():
                    bind(dest, accepted, not self.ledger.static)
            self.accepted.clear()
        population = {m: self.models[m] for m in scope["models"]} if scope else self.models
        assigned = set(population) if assigned is None else assigned & population.keys()
        work = []
        for m, r in self.data["native"].items():
            n = r["task"]
            if not strategy["fillers"] or m not in assigned or m not in self.fillers or m in self.native or n in self.blocked:
                continue
            uses = self.data["priority"].get(m, 0)
            require(r["backend"] == "npu", "non-NPU original B in filler set")
            work.append(
                dict(
                    kind="native",
                    model=m,
                    name=n,
                    order=-uses,
                    world=1,
                    **{k: r[k] for k in ("backend", "ram_mib", "hbm_mib", "threads")},
                )
            )
        ranking = persistent_reversals(control_order(self, population)["rows"])
        for m in sorted(assigned):
            if m in self.review:
                continue
            row = self.models[m]
            f = row["binding"]
            probe_only = (self.trial and self.trial.revised and m == self.trial.spec['model']
                          and (f, self.trial.probe.rsplit('/',1)[1]) not in self.products)
            choices = dict(self.decisions)
            omissions = self.decisions.get(f, {}).get("capacity_exclusions")
            if omissions is None:
                omissions = self.capacity_exclusions(m, strategy) if f not in self.decisions else []
            waiting_screens = (self.trial and self.trial.revised and f == self.trial.binding and
                               not self.trial.screens.issubset(self.endpoints.get(f, {})))
            if waiting_screens:
                omissions = []
            elif self.trial and self.trial.fallback and m == self.trial.spec['model'] and f not in self.decisions:
                # Explicit model-scoped deferral when the old 32/4 cannot be certified retrospectively.
                # The optional target-wide cap never changes for other models.
                omissions = self.trial.small_recipe_exclusions(omissions, strategy, readonly)
            self.capacity_by_model[m] = omissions
            needed = frontier(self, m, row, self.endpoints, choices, m in self.representatives, ranking=ranking,
                              capacity_exclusions=omissions)
            if probe_only:
                needed = {(0, 's0-g32r4', SCREEN)}
                choices.pop(f, None)
            elif waiting_screens:
                needed = {entry for entry in needed if entry[2] == SCREEN}
                choices.pop(f, None)
            if f in choices and f not in self.decisions:
                path = self.decision_file(f)
                if not authority or (readonly and not path.is_file()):
                    needed = {entry for entry in needed if entry[2] != FORMAL}
                else:
                    if not readonly:
                        publish(path, choices[f], exclusive=not self.ledger.static)
                    self.decisions[f] = read(path)
                    needed = frontier(self, m, row, self.endpoints, self.decisions,
                                      m in self.representatives, ranking=ranking, capacity_exclusions=omissions)
            for order, case, limit in needed:
                b = f if case.startswith("s2-") else row.get("development_binding", f)
                c = self.spec(b)["cases"][case]
                watched = (m, c["batch"], c["ranks"]) in self.capacity_watch
                first_seed = None
                if watched and case.startswith("s1-g"):
                    prior = "s0" + case[2:] + "@" + str(limit)
                    if (b, prior) not in self.products:
                        first_seed = f"seg/{b}/{prior}"
                    if first_seed and not include_capacity_waits:
                        continue
                n = f"seg/{b}/{case}@{limit}"
                if n in self.blocked:
                    continue
                work.append(
                    dict(
                        kind="segment",
                        model=m,
                        name=n,
                        binding=b,
                        case=case,
                        limit=limit,
                        world=c["ranks"],
                        order=order,
                        backend="npu",
                        **({"k1_probe": True} if probe_only else {}),
                        capacity_watch=watched,
                        capacity_predecessor=first_seed,
                        **{k: c[k] for k in ("ram_mib", "hbm_mib", "threads")},
                    )
                )
        if not readonly and authority and not self.seal:
            seal = self.build_seal()
            if seal:
                self.seal = bind(self.final_dir() / ("site-cohort.json" if scope else "cohort.json"), seal, not self.ledger.static)
        if self.seal or self.rolling_confirmations:
            for m in assigned - self.confirmed.keys():
                name = "held/" + m
                if name in self.blocked:
                    continue
                early = None
                if self.seal:
                    entry = self.seal["models"][m]
                else:
                    row = self.models[m]
                    b = row["binding"]
                    decision = self.decisions.get(b)
                    if not decision or not row["formal"] or m in self.review:
                        continue
                    case = f"s2-g{decision['batch']}r{decision['ranks']}"
                    group = self.endpoints.get(b, {})
                    ep = group.get(case + "@" + str(FORMAL))
                    if not ep or not self.exchange.proof.parent_ready(b, ep, group):
                        continue
                    entry = formal_entry(m, b, decision, ep)
                    early = model_seal(scope, self.exchange.proof.seal_hashes, m, entry)
                c = self.spec(entry["binding"])["cases"][entry["case"]]
                work.append(
                    dict(
                        kind="held",
                        model=m,
                        binding=entry["binding"],
                        case=entry["case"],
                        limit=FORMAL,
                        name=name,
                        order=-300,
                        world=1,
                        backend="npu",
                        **({"model_seal": early} if early else {}),
                        **{k: c[k] for k in ("ram_mib", "hbm_mib", "threads")},
                    )
                )
        preferred = {mid: i for i, mid in enumerate(strategy["prefer_models"])}
        def priority(w):
            estimate = self.policy[w["model"]]
            if w["kind"] == "native":
                return (1, w["order"], estimate["remaining_hours"], w["name"])
            phase = 0 if w["kind"] == "held" else 1 if w["limit"] == FORMAL else 2
            hours = estimate["full_hours"]
            if phase == 1:
                hours = self.decisions[w["binding"]].get("projected_suffix_hours", hours)
            hours_key = -hours if strategy["mode"] == "finish" else hours
            return (0, preferred.get(w["model"], len(preferred)), phase, hours_key, w["order"], -w["world"], w["name"])

        if strategy != DEFAULT_STRATEGY:
            revision = digest(strategy)
            for w in work:
                w["strategy_sha256"] = revision
        if self.exchange:
            for w in work:
                w["site_role"], w["ownership_epoch"] = assignment(self.exchange.assignments[w["model"]], self.exchange.formal(w))
                w["backend"] = "cpu" if w["site_role"] == "local-cpu" else "npu"
            if not all_sites:
                work = [w for w in work if self.exchange.permits(w)]
        return sorted(work, key=lambda w: (not w.get("k1_probe"), priority(w)))

    def status(self, checkpoints=None):
        self.refresh()
        owners = {}
        for directory, name in self.seen.items():
            if directory in self.terminal:
                continue
            g, _, claim = self.ledger.inspect(name)
            if claim:
                marker = self.directory / "sessions" / (claim["owner"] + ".json")
                beat = read(marker) if marker.exists() else {}
                owners[name] = dict(owner=claim["owner"], generation=g, last_heartbeat=beat.get("at"))
                if checkpoints is not None:
                    path = checkpoints / "attempts" / f"{directory}-g{g}-{claim['owner']}"
                    if name.startswith("seg/"):
                        _, binding, point = name.split("/")
                        case, limit = point.split("@")
                        area = path / "models" / binding / "out" / case
                        owners[name]["target_tokens"] = int(limit)
                        latest = [read(p).get("tokens", 0) for p in (area / "training-0.json",
                                  area / "progress-0.json", area / "resume.json") if p.is_file()]
                        if latest:
                            owners[name]["observed_tokens"] = max(latest)
                    elif name in self.names:
                        obs = path / "output/resume-observation.json"
                        if obs.is_file():
                            owners[name]["checkpoint_tokens"] = read(obs)["checkpoint"]["tokens"]
                    owners[name]["attempt_prepared"] = (path / "task.json").is_file()
                    if owners[name]["attempt_prepared"] and getattr(self.ledger, "target_memory", None):
                        work = read(path / "task.json")
                        if work.get("target_memory"):
                            owners[name]["hbm"] = dict(request_mib=work["hbm_mib"], chip_mode=work["chip_mode"],
                                                       source=work["target_memory"]["source"])
        classified = Counter(v.get("native_role", "imported") for v in self.policy.values())
        milestones = {MI: "prefix_1mi", SCREEN: "screen", FOLLOW: "follow", FORMAL: "formal_12mi"}
        remote = Counter()
        onsite = Counter()
        for (binding, point), product in self.products.items():
            if "attempt" in product:
                imported = self.exchange and key("seg/" + binding + "/" + point) in self.exchange.events
                (remote if imported else onsite)[milestones[product["endpoint"]["tokens"]]] += 1
        sessions = {}
        for path in sorted((self.results / "sessions").glob("*/allocation.json")):
            owner = path.parent.name
            sample = path.with_name("status.json")
            beat = self.directory / "sessions" / (owner + ".json")
            allocation = read(path)
            sessions[owner] = dict(allocation=allocation["name"], backend=allocation.get("backend"),
                                   program_revision=(allocation.get("device_runtime") or {}).get("program_revision"),
                                   last_heartbeat=read(beat)["at"] if beat.is_file() else None,
                                   drain_requested=path.with_name("drain.json").is_file(),
                                   **(read(sample) if sample.is_file() else {}))
        return dict(
            claimed=owners,
            **({"exchange": self.exchange.status()} if self.exchange else {}),
            sessions=sessions,
            capacity_reviews=self.capacity_status(sessions, self.strategy()),
            models=len(self.exchange.scope["models"]) if getattr(self.exchange, "scope", None) else len(self.models),
            batch_models=len(self.models),
            native_completed=len(self.native),
            original_b_scope=dict(classified),
            native_filler_remaining=len(self.fillers - self.native.keys()),
            imported_endpoints=sum(map(len, self.data["endpoints"].values())),
            onsite_endpoints={stage: onsite[stage] for stage in milestones.values()},
            **({"peer_endpoints": {stage: remote[stage] for stage in milestones.values()}} if self.exchange else {}),
            decisions=len(self.decisions),
            new_formals=sum(p["endpoint"]["tokens"] == FORMAL for p in self.products.values()),
            confirmations=len(self.confirmed),
            draining=(self.directory / "drain").is_file(),
            strategy=self.strategy(),
            final_published=(self.final_dir() / ("site-final.json" if getattr(self.exchange, "scope", None) else "final.json")).is_file(),
            blocked=self.blocked,
            models_requiring_review=self.review,
            deadline=self.data["deadline"],
        )

    def finish(self):
        if self.finished:
            return True
        scope = getattr(getattr(self, "exchange", None), "scope", None)
        members = set(scope["models"]) if scope else self.models.keys()
        if not self.seal or self.confirmed.keys() != members:
            if getattr(self, "exchange", None):
                return False
            path = self.results / "final.json"
            if not path.is_file():
                return False
            final = read(path)
            seal = self.seal or read(self.results / "cohort.json")
            require(final["schema"] in ("tide-r3-efs-final/v4", "tide-r3-efs-final/v5", "tide-r3-efs-final/v6") and final["cohort"] == digest(seal)
                    and final["models"].keys() == self.models.keys(), "shared final belongs to another cohort")
            self.finished = True
            return True
        endpoints = {}
        for m in members:
            entry = self.seal["models"][m]
            endpoints[m] = dict(
                selected_nll=entry["selection_nll"],
                decision=entry["decision_sha256"],
                confirmation=self.confirmed[m]["confirmation"]["nll"],
            )
        bind(
            self.final_dir() / ("site-final.json" if scope else "final.json"),
            dict(
                schema=SITE_FINAL if scope else self.manifest["schema"].replace("efs/", "efs-final/") if getattr(self, "exchange", None) else "tide-r3-efs-final/v4",
                cohort=digest(self.seal),
                seed=2026112011,
                formal_tokens=FORMAL,
                confirmation_tokens=131072,
                models=endpoints,
            ),
            not self.ledger.static,
        )
        self.finished = True
        return True
