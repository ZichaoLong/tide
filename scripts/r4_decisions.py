"""Site-local R4 decisions. Each group advances when its own accepted evidence exists."""

from collections import defaultdict
import json
from functools import cached_property
from pathlib import Path
from statistics import mean

from pilotlab.r4_campaign import STAGES, digest, following, task


def load(path):
    return json.loads(Path(path).read_bytes())


def decision_names(plan):
    if plan.get("schema") == "tide.r5.research.v1":
        from pilotlab.r5_campaign import decision_names as names

        return names(plan)
    design = plan["design"]
    return {
        **{"tune-" + k: "tune24" for k in design["bins"]},
        **{k: "long96" for k in design["fixed_groups"]},
        **{f"development-{i + 1}": "long96" for i in range(len(design["development_pools"]))},
        **{f"best-b{i}": "long96" for i in range(len(design["budget_edges"]) - 1)},
    }


def stage_pending(state, stage=None):
    # Strict stage exports include decisions that can add members to that stage.
    if stage is not None and stage not in STAGES:
        return []
    stages = {"long96", "continue128", "formal96", "formal128", "confirmation"}
    if stage and stage not in stages | {"tune24"}:
        return []
    state = Path(state)
    index = state / "r4-decision-index.json"
    if not index.is_file():
        return ["等待本站注册科研清单"]
    ix = load(index)
    required = ix["decisions"]
    promotions = {}
    if (state / "site-policy").is_dir():
        if __package__:
            from .remote_site.policy import definitions, applied_policies
        else:
            from policy import definitions, applied_policies
        _, promotions = definitions(applied_policies(state))
        required.update(dict.fromkeys(promotions, "long96"))
    if stage == "tune24":
        required = {k: v for k, v in required.items() if v == "tune24"}
    elif stage in stages:
        if stage == "continue128" and promotions:
            required = {
                k: v for k, v in required.items() if k not in promotions or promotions[k]["continue128"]
            }
        core_only = stage.startswith("formal") or (
            stage == "confirmation" and "formal96" in required.values()
        )
        required = {k: v for k, v in required.items() if (k in ix["core"] if core_only else v == "long96")}
    return sorted(k for k in required if not (state / "r4-decisions" / (k + ".json")).is_file())


class Evidence:
    def __init__(self, journal, plan):
        self.journal = journal
        self.plan = plan
        self.states = journal.refresh()
        self.controls = journal.plan()["controls"]
        self.by_stage = defaultdict(list)
        self.by_model = {}
        self.by_id = journal.config["tasks"]
        self.cache = {}
        for desc in self.by_id.values():
            r = desc["metadata"].get("r4", {})
            stage = r.get("stage")
            model = r.get("model_id")
            self.by_stage[stage].append(desc)
            if stage == "exploration24":
                self.by_model[model] = desc

    def terminal(self, desc):
        key = desc["id"]
        return (
            self.controls[key]["status"] == "withdrawn" or self.states.get(key, {}).get("state") == "accepted"
        )

    def get(self, desc):
        key = desc["id"]
        if key in self.cache:
            return self.cache[key]
        state = self.states.get(key, {})
        if state.get("state") != "accepted" or self.controls[key]["status"] == "withdrawn":
            return None
        from result_contract import read_fields
        from runqlib.shared_io import atomic_json
        from pilotlab.r4_resources import observations

        cached = self.journal.path / "r4-evidence" / f"{key}-g{state['generation']}.json"
        if cached.exists():
            record = load(cached)
            self.cache[key] = record
            return record
        result = read_fields(desc["metadata"], self.journal.attempt(state) / "result-r0.json")
        ev = result["evaluation"]
        activity = result["activity"]
        case = desc["metadata"]["r4"]["case"]
        if ev["split"] != "selection" or not activity["qualified"]:
            raise ValueError("decision input is not qualified selection evidence " + key)
        record = dict(
            task=key,
            generation=state["generation"],
            model=case["model_id"],
            seed=case["seed"],
            lr=case["lr"],
            nll=ev["nll"],
            coverage=ev["coverage_sha256"],
            p=activity["backbone_parameters"],
            a=activity["active_backbone_parameters"],
            ratio=activity["active_ratio"],
        )
        record["resource_sample"] = observations(desc, state, result)
        atomic_json(cached, record, replace=False)
        self.cache[key] = record
        return record

    def resources(self, model):
        samples = []
        for desc in self.models[model]:
            c = desc["metadata"]["r4"]["case"]
            if c["evaluation_split"] == "selection" and c["start_tokens"] == 0:
                v = self.get(desc)
                if v and v["resource_sample"]:
                    samples.append(v["resource_sample"])
        return samples

    @cached_property
    def models(self):
        result = defaultdict(list)
        for d in self.by_id.values():
            if "r4" in d["metadata"]:
                result[d["metadata"]["r4"]["model_id"]].append(d)
        return result


def match_score(tide, other, role, limits):
    if role == "dense_P":
        errors = [abs(other["p"] / tide["p"] - 1) / limits["parameter_relative"]]
    elif role == "dense_A":
        errors = [abs(other["a"] / tide["a"] - 1) / limits["parameter_relative"]]
    else:
        errors = [abs(other[k] / tide[k] - 1) / limits["parameter_relative"] for k in ("p", "a")]
        errors.append(abs(other["ratio"] - tide["ratio"]) / limits["ratio_absolute"])
    return (max(errors), sum(errors)) if max(errors) <= 1 + 1e-10 else None


def match_controls(plan, ev, primary):
    """P and Dense A=P permit exact pruning before dynamic A is known."""
    rows = plan["rows"]
    members = [dict(model=primary["model"], role="tide", lr=plan["default_lr"])]
    evidence = [primary]
    missing = []
    limits = plan["matching"]
    for role in ("dense_P", "dense_A", "moe_joint"):
        family = "moe" if role == "moe_joint" else "transformer"
        size = primary["a"] if role == "dense_A" else primary["p"]
        eligible = [
            ev.by_model[k]
            for k, r in rows.items()
            if r["family"] == family
            and abs(r["backbone"] / size - 1) <= limits["parameter_relative"] + 1e-10
            and not r.get("legacy_top1")
        ]
        if any(not ev.terminal(t) for t in eligible):
            return None
        ranked = []
        for t in eligible:
            other = ev.get(t)
            if other and other["coverage"] == primary["coverage"]:
                score = match_score(primary, other, role, limits)
                if score is not None:
                    ranked.append((score, other["model"], other))
        if ranked:
            best = min(ranked)[2]
            evidence.append(best)
            members.append(dict(model=best["model"], role=role, lr=plan["default_lr"]))
        else:
            missing.append(role)
    return members, evidence, missing


def ranked_recipes(ev, inputs, required_seeds):
    if any(not ev.terminal(d) for d in inputs):
        return None
    sets = defaultdict(dict)
    evidence = []
    for desc in inputs:
        v = ev.get(desc)
        if v:
            sets[v["model"], v["lr"]][v["seed"]] = v
            evidence.append(v)
    if len({r["coverage"] for r in evidence}) > 1:
        raise ValueError("unequal selection token coverage")
    rank = sorted(
        (mean(x["nll"] for x in group.values()), model, lr, group)
        for (model, lr), group in sets.items()
        if set(group) == set(required_seeds)
    )
    return rank, evidence


def decide_tuning(plan, ev, bin_id):
    models = set(plan["design"]["bins"][bin_id])
    parents = [d for d in ev.by_stage["tune4"] if d["metadata"]["r4"]["model_id"] in models]
    ranking = ranked_recipes(ev, parents, plan["dev_seeds"])
    if ranking is None:
        return None
    order, evidence = ranking
    members = []
    tasks = []
    for score, model, lr, seeds in order[:2]:
        members.append(dict(model=model, role="development", lr=lr, mean_nll=score))
        tasks.extend(following(plan, ev.by_id[r["task"]], "tune24") for r in seeds.values())
    return "tuning", members, evidence, tasks, dict(budget_bin=bin_id, complete_pairs=len(order))


def tracks(plan, ev, key, members):
    work = {}
    for member in members:
        model = member["model"]
        lr = member["lr"]
        common = ev.by_model[model]
        for seed in [
            plan["exploration_seed"],
            *(plan["formal_seeds"] if key in plan["design"]["core"] else []),
        ]:
            formal = seed in plan["formal_seeds"]
            parent = None
            if not formal and lr == plan["default_lr"] and ev.controls[common["id"]]["status"] != "withdrawn":
                parent = common
            first = task(plan, "formal96" if formal else "long96", model, lr=lr, seed=seed, parent=parent)
            more = following(plan, first, "formal128" if formal else "continue128")
            for item in (first, more):
                work[item["id"]] = item
                check = following(
                    plan,
                    item,
                    "confirmation",
                    target=item["metadata"]["r4"]["case"]["target_tokens"],
                    confirm=True,
                )
                work[check["id"]] = check
    return list(work.values())


def decide_group(plan, ev, done, key):
    design = plan["design"]
    missing = []
    details = {}
    if key.startswith("best-b"):
        band = key[5:]
        members = []
        evidence = []
        for family in ("tide", "transformer", "moe"):
            tuning = done.get("tune-" + band + "-" + family)
            if tuning is None:
                return None
            tasks = [ev.by_id[t] for t in tuning["tasks"] if t in ev.by_id]
            ranking = ranked_recipes(ev, tasks, plan["dev_seeds"])
            if ranking is None:
                return None
            order, records = ranking
            evidence.extend(records)
            if order:
                score, model, lr, _ = order[0]
                members.append(dict(model=model, role=family, lr=lr, mean_nll=score))
            else:
                missing.append(family)
        details["capacity_band"] = band
        kind = "budget_best"
    elif key.startswith("scale-"):
        keys = design["fixed_groups"][key]
        eligible = [ev.by_model[m] for m in keys]
        if not all(ev.terminal(t) for t in eligible):
            return None
        evidence = [r for t in eligible if (r := ev.get(t))]
        members = []
        kind = "scale"
        for m in keys:
            role = "scale_n" + str(plan["rows"][m]["n"])
            if any(r["model"] == m for r in evidence):
                members.append(dict(model=m, role=role, lr=plan["default_lr"]))
            else:
                missing.append(role)
        details.update(
            locality=plan["rows"][keys[0]]["locality"], budget_mode=plan["rows"][keys[0]]["budget_mode"]
        )
    else:
        keys = (
            design["development_pools"][int(key.split("-")[-1]) - 1]
            if key.startswith("development-")
            else design["fixed_groups"][key]
        )
        inputs = [ev.by_model[k] for k in keys]
        if any(not ev.terminal(d) for d in inputs):
            return None
        evidence = [r for d in inputs if (r := ev.get(d))]
        members = []
        kind = "strict_pair"
        if evidence:
            primary = min(evidence, key=lambda v: (v["nll"], v["model"]))
            matched = match_controls(plan, ev, primary)
            if matched is None:
                return None
            members, extra, missing = matched
            evidence.extend(extra)
        else:
            missing = ["tide", "dense_P", "dense_A", "moe_joint"]
    details["missing_roles"] = missing
    return kind, members, evidence, tracks(plan, ev, key, members), details


def decision_record(key, stage, decision):
    kind, members, evidence, tasks, details = decision
    return dict(
        schema="tide.r4.decision.v1",
        key=key,
        kind=kind,
        stage=stage,
        status=(
            "qualified"
            if members and not details.get("missing_roles") and (kind != "tuning" or len(members) == 2)
            else "incomplete"
        ),
        members=members,
        evidence={r["task"]: r for r in evidence},
        tasks=sorted({d["id"] for d in tasks}),
        details=details,
    )


def replay_intent(j, path, directory):
    from runqlib.shared_io import atomic_json

    intent = load(path)
    plan = j.plan()
    changes = intent["changes"]
    known = changes is not None and any(r["id"] == changes["id"] for r in plan["changes"])
    if not known and intent["base"] != plan["revision"]:
        path.unlink()
        return 0
    if changes:
        j.revise(changes)
    for rec in intent["outputs"]:
        dest = directory / (rec["key"] + ".json")
        if not atomic_json(dest, rec, replace=False) and load(dest) != rec:
            raise ValueError("conflicting scientific decision " + rec["key"])
    path.unlink()
    return len(intent["outputs"]) or int(bool(intent.get("cascade")))


def promote(plan, rule, by_id, evidence):
    """Compare only complete development seed sets inside this immutable appendix."""
    samples = defaultdict(list)
    for k in rule["inputs"]:
        samples[by_id[k]["metadata"]["r4"]["model_id"]].append(k)
    if len({v["coverage"] for v in evidence.values()}) > 1:
        raise ValueError("appendix selection requires identical selection coverage")
    ranks = []
    for model, keys in samples.items():
        if all(k in evidence for k in keys):
            nll = mean(evidence[k]["nll"] for k in keys)
            active = mean(evidence[k]["a"] for k in keys)
            ranks.append((nll if rule["criterion"] == "mean_nll" else active, nll, model, active))
    members, tasks = [], []
    plan = dict(plan, rows={**plan["rows"], **rule["rows"]})
    for i, (_, nll, model, active) in enumerate(sorted(ranks)[: rule["top"]], 1):
        parent = min(samples[model], key=lambda k: evidence[k]["seed"])
        members.append(
            dict(
                model=model,
                role=f"rank-{i}",
                lr=evidence[parent]["lr"],
                mean_nll=nll,
                mean_activity=active,
                parent=parent,
            )
        )
        training = following(plan, by_id[parent], "long96")
        tasks.append(training)
        if rule["continue128"]:
            tasks.append(following(plan, training, "continue128"))
    missing = [f"rank-{j + 1}" for j in range(len(members), rule["top"])]
    return (
        "appendix",
        members,
        list(evidence.values()),
        tasks,
        dict(missing_roles=missing, criterion=rule["criterion"], group=rule["group"]),
    )


def prepare_advance(root, state, program_dir):
    """Read immutable accepted results outside the writer turn. Only derived caches are populated."""
    from policy import (
        withdrawal_rules,
        matches_withdrawal,
        priority_rules,
        future_priority,
        applied_policies,
        definitions,
    )
    from pilotlab.r4_resources import calibrate
    from site_workload import project
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal

    plan = load(root / "base/inputs/research.json")
    index = decision_names(plan)
    directory = state / "r4-decisions"
    atomic_json(state / "r4-decision-index.json", decision_index(plan), replace=False)
    done = {p.stem: load(p) for p in directory.glob("*.json")}
    j = Journal(state)
    head = j.plan()
    intent_path = state / "r4-publishing/intent.json"
    if intent_path.exists():
        return dict(replay=True)
    if head["sealed"]:
        return 0
    _, promotions = definitions(applied_policies(state, head))
    index.update(dict.fromkeys(promotions, "long96"))
    rules = withdrawal_rules(state, head)
    priorities = priority_rules(state, head)
    site = load(state / "site.json")
    ev = Evidence(j, plan)
    # Withdraw impossibly orphaned descendants. Already accepted measurements remain addressable.
    terminal = {k for k, c in head["controls"].items() if c["status"] == "withdrawn"}
    orphans = set()
    for _ in range(len(j.config["tasks"])):
        new = {
            k
            for k, d in j.config["tasks"].items()
            if k not in terminal | orphans
            and ev.states.get(k, {}).get("state") != "accepted"
            and (terminal | orphans).intersection(d["after"])
        }
        if not new:
            break
        orphans.update(new)
    if orphans:
        changes = dict(
            id="r4-cascade-" + digest(sorted(orphans))[:24], base=head["revision"], withdraw=sorted(orphans)
        )
        return dict(base=head["revision"], changes=changes, outputs=[], cascade=True)
    outputs = []
    additions = {}
    omitted = set()
    for key, stage in index.items():
        if key in done:
            continue
        if key in promotions:
            rule = promotions[key]
            if not all(ev.terminal(ev.by_id[k]) for k in rule["inputs"]):
                continue
            evidence = {k: v for k in rule["inputs"] if (v := ev.get(ev.by_id[k]))}
            outcome = promote(plan, rule, ev.by_id, evidence)
        elif plan.get("schema") == "tide.r5.research.v1":
            from pilotlab.r5_campaign import decide

            outcome = decide(plan, ev, key, ranked_recipes, match_score)
        else:
            outcome = (
                decide_tuning(plan, ev, key[5:]) if stage == "tune24" else decide_group(plan, ev, done, key)
            )
        if outcome is None:
            continue
        rec = decision_record(key, stage, outcome)
        skip = {}
        for d in outcome[3]:
            k = d["id"]
            if matches_withdrawal(d, rules) or k in terminal or set(d["after"]) & (terminal | omitted):
                omitted.add(k)
                skip[k] = "withdrawn by policy or dependency"
            elif k not in ev.by_id:
                additions[k] = d
        if skip:
            rec["details"]["withdrawn"] = skip
            rec["tasks"] = [t for t in rec["tasks"] if t not in skip]
            rec["status"] = "incomplete"
        outputs.append(rec)
    if not outputs:
        return 0
    changes = None
    if additions:
        for k, d in additions.items():
            d = calibrate(d, ev.resources(d["metadata"]["r4"]["model_id"]))
            d["priority"] = future_priority(d, priorities)
            additions[k] = d
        from task_codes import short_code

        keys = [*ev.by_id, *additions]
        if len(set(map(short_code, keys))) != len(keys):
            raise ValueError("scientific task short-code collision")
        owners = {k: site["site"] for k in additions}
        selected = project(
            dict(tasks=list(additions.values()), rolling=True), owners, site["site"], site["implementation"]
        )
        changes = dict(
            id="r4-add-" + digest(selected["tasks"])[:28], base=head["revision"], add=selected["tasks"]
        )
    return dict(base=head["revision"], changes=changes, outputs=outputs)


def commit_advance(root, state, program_dir, proposal):
    """Revalidate the plan and the output set under the site's single writer before publication."""
    from runqlib.shared_io import atomic_json
    from runqlib.work_ledger import Journal

    j = Journal(state)
    path, directory = state / "r4-publishing/intent.json", state / "r4-decisions"
    if path.exists():
        return replay_intent(j, path, directory)
    if not proposal or proposal.get("replay"):
        return 0
    if proposal["base"] != j.plan()["revision"] or j.control.sealed:
        return 0
    # Another operator may have published an evidence-only decision at this same plan revision.
    if any((directory / (rec["key"] + ".json")).exists() for rec in proposal["outputs"]):
        return 1  # re-evaluate the remaining frontier
    atomic_json(path, proposal)
    return replay_intent(j, path, directory)


def advance(root, state, program_dir):
    proposal = prepare_advance(root, state, program_dir)
    return commit_advance(root, state, program_dir, proposal) if proposal else 0


def decision_index(plan):
    return dict(decisions=decision_names(plan), core=plan["design"]["core"])


def validate_return(plan, snapshot):
    """Verify scientific selection provenance using the accepted rows contained in a return."""
    if __package__:
        from .r4_report import verify_sources
    else:
        from r4_report import verify_sources

    if __package__:
        from .remote_site.r5_groups import definitions, validate_promotion
    else:
        from r5_groups import definitions, validate_promotion
    for step in snapshot.get("policies", []):
        if "promotion" in step:
            validate_promotion(step["promotion"], step["add"])
    _, promotions = definitions(snapshot.get("policies", []))
    expected = decision_names(plan)
    expected.update(dict.fromkeys(promotions, "long96"))
    seen = set()
    members = snapshot["members"]
    if plan["batch"] != snapshot["batch"]:
        raise ValueError("returned research batch differs")
    if plan.get("schema") == "tide.r5.research.v1":
        from pilotlab.r5_campaign import validate_facts

        validate_facts(plan, snapshot)
    elif snapshot["tasks"]:
        verify_sources(
            snapshot, {snapshot["site"]: snapshot}, dict.fromkeys(snapshot["tasks"], snapshot["site"])
        )
    for filename, rec in snapshot["decisions"].items():
        key = rec["key"]
        seen.add(key)
        if (
            filename != key + ".json"
            or key not in expected
            or rec["stage"] != expected[key]
            or rec["schema"] != "tide.r4.decision.v1"
            or rec["status"] not in ("incomplete", "qualified")
        ):
            raise ValueError("unknown scientific decision or stage " + key)
        if any(t not in members for t in rec["tasks"]):
            raise ValueError("decision references undeclared work " + key)
        for task_id, reference in rec["evidence"].items():
            accepted = snapshot["tasks"].get(task_id)
            meta = members.get(task_id, {}).get("contract", {}).get("r4", {})
            if not accepted or meta.get("stage") not in ("exploration24", "tune4", "tune24"):
                raise ValueError("decision used an unaccepted or ineligible endpoint " + task_id)
            result = accepted["fields"]
            evaluation = result["evaluation"]
            activity = result["activity"]
            c = meta["case"]
            facts = dict(
                task=task_id,
                generation=accepted["generation"],
                model=c["model_id"],
                seed=c["seed"],
                lr=c["lr"],
                nll=evaluation["nll"],
                coverage=evaluation["coverage_sha256"],
                p=activity["backbone_parameters"],
                a=activity["active_backbone_parameters"],
                ratio=activity["active_ratio"],
            )
            if (
                evaluation["split"] != "selection"
                or not activity["qualified"]
                or any(reference.get(k) != v for k, v in facts.items())
            ):
                raise ValueError("selection evidence differs from its accepted generation " + task_id)
        if key in promotions:
            rule = promotions[key]
            if not set(rec["evidence"]) <= set(rule["inputs"]):
                raise ValueError("unregistered appendix evidence " + key)
            if any(k not in rec["evidence"] and members[k]["control"] != "withdrawn" for k in rule["inputs"]):
                raise ValueError("missing appendix evidence " + key)
            by_id = {k: dict(id=k, metadata=dict(r4=members[k]["contract"]["r4"])) for k in rule["inputs"]}
            decision = promote(plan, rule, by_id, rec["evidence"])
            expected_record = decision_record(key, "long96", decision)
            skip = rec["details"].get("withdrawn", {})
            if skip:
                if not set(skip) <= set(expected_record["tasks"]):
                    raise ValueError("invalid omitted appendix task")
                expected_record["details"]["withdrawn"] = skip
                expected_record["tasks"] = [t for t in expected_record["tasks"] if t not in skip]
                expected_record["status"] = "incomplete"
            if expected_record != rec:
                raise ValueError("appendix selection differs from registered policy " + key)
            continue
        if (
            len(rec["members"]) > 4
            or len({m["role"] for m in rec["members"]}) != len(rec["members"])
            and rec["kind"] != "tuning"
        ):
            raise ValueError("invalid comparison roles " + key)
        if any(m["model"] not in plan["rows"] for m in rec["members"]):
            raise ValueError("unknown model in " + key)
    stage = snapshot.get("complete_stage")
    if snapshot.get("final"):
        required = set(expected)
    elif stage == "tune24":
        required = {k for k, s in expected.items() if s == "tune24"}
    elif stage == "confirmation" and "formal96" in expected.values():
        required = set(plan["design"]["core"])
    elif stage in ("long96", "continue128", "confirmation"):
        required = {k for k, s in expected.items() if s == "long96"}
    elif stage in ("formal96", "formal128"):
        required = set(plan["design"]["core"])
    else:
        required = set()
    if stage == "continue128" and not snapshot.get("final"):
        required -= {k for k, r in promotions.items() if not r["continue128"]}
    if required - seen:
        raise ValueError(
            "declared complete with pending scientific decisions: " + str(sorted(required - seen))
        )
