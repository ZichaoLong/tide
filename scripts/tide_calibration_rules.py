"""Shared R3 admission, paired ranking and held-out cohort rules."""

import math
import time

from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL, M388, M475, digest, pairs, freeze_rule
from tide_portable import read, require, sha


def trial_order(mid, row):
    if mid == M475:
        return 0
    if mid == M388:
        return 1
    if row["family"] in ("transformer", "moe"):
        return 2
    if mid.startswith("low-activity-") and (row["legacy_hours"] or 0) > 72:
        return 3
    if mid.startswith("exchange-"):
        return 4
    if (row["legacy_hours"] or 0) > 72:
        return 5
    return 6


def short_formal_resume(case, request):
    return (
        case == "s2-prefix" and request.get("parent") is not None and 0 < MI - request["start"] <= SCREEN - MI
    )


def frontier(self, mid, row, end, decisions, representative=False, exhausted=(), ranking=(), capacity_exclusions=()):
    dev = row.get("development_binding", row["binding"])
    spec = self.spec(dev)
    results = end.get(dev, {})
    formal = self.spec(row["binding"])
    small = spec["original_batch"]
    baseline = f"g{small}r1"
    options = {f"g{b}r{w}": (b, w) for b, w in spec["candidates"]}
    jobs = {}
    omitted = {(r["batch"], r["ranks"], r["limit"]) for r in capacity_exclusions}

    def omitted_at(limit):
        return {(b, w) for b, w, stage in omitted if stage <= limit}

    def failed(case, limit):
        parent = spec["cases"][case].get("prefix_case")
        return (
            (dev, case, limit) in exhausted
            or (dev, parent, MI) in exhausted
            or (limit == FOLLOW and (dev, case, SCREEN) in exhausted)
        )

    def add(case, until, order):
        table, accepted = (formal, end.get(row["binding"], {})) if case.startswith("s2-") else (spec, results)
        if case not in table["cases"] or f"{case}@{until}" in accepted:
            return
        parent = table["cases"][case].get("prefix_case")
        if parent and f"{parent}@{MI}" not in accepted:
            case, until = parent, MI
        # Several candidate recipes can depend on the same prefix.
        previous = jobs.get((case, until))
        if previous is None or order < previous[0]:
            jobs[case, until] = (order, case, until)

    base_order = trial_order(mid, row)
    if row["formal"]:
        order = 35 + base_order if representative else 145 + base_order
        if short_formal_resume("s2-prefix", formal["cases"].get("s2-prefix", {})):
            order = -180
        add("s2-prefix", MI, order)
        if row["binding"] in decisions:
            d = decisions[row["binding"]]
            add(f"s2-g{d['batch']}r{d['ranks']}", FORMAL, -250)
            return set(jobs.values())
    viable = [arm for arm, pair in options.items()
              if pair not in omitted_at(SCREEN) and not any(failed(f"s{i}-{arm}", SCREEN) for i in (0, 1))]
    baseline_failed = any(failed(f"s{i}-{baseline}", SCREEN) for i in (0, 1))
    # Finish both sides of a representative comparison before starting unrelated slow prefixes.
    for seed in (0, 1):
        for j, arm in enumerate([baseline, *viable] if (viable or omitted) and not baseline_failed else []):
            order = 10 * base_order + seed * 3 + j
            if spec["cases"][f"s{seed}-{arm}"].get("prefix_case") and not representative:
                order += 78
            add(f"s{seed}-{arm}", SCREEN, order)

    def paired_all(arms, limit):
        return all(f"s{i}-{arm}@{limit}" in results for i in (0, 1) for arm in [baseline, *arms])

    def disputed(limit):
        return {(b, w) for b, w in spec["candidates"] if (mid, limit, b, w) in ranking and (b, w) not in omitted_at(limit)}

    groups = [pairs(spec, results, SCREEN, i) for i in (0, 1)]
    complete = paired_all(viable, SCREEN)
    short = freeze_rule(spec, results, SCREEN, disputed(SCREEN) | omitted_at(SCREEN)) if complete else None
    extend = (
        representative
        or bool(disputed(SCREEN))
        or (complete and (not short or any(p["delta_nll"] > 0 for p in short["pairs"])))
    )
    longer = [arm for arm in viable if options[arm] not in omitted_at(FOLLOW)
              and not any(failed(f"s{i}-{arm}", FOLLOW) for i in (0, 1))]
    if extend and not baseline_failed and not any(failed(f"s{i}-{baseline}", FOLLOW) for i in (0, 1)):
        for i in (0, 1):
            for arm in [baseline, *longer] if longer else []:
                case = f"s{i}-{arm}"
                name = case + "@" + str(SCREEN)
                if name in results and self.is_published(dev, name):
                    add(case, FOLLOW, 25 + base_order)
    if row["formal"]:
        stage = FOLLOW if extend else SCREEN
        rule = None
        unavailable = (
            baseline_failed
            or not viable
            or (extend and (not longer or any(failed(f"s{i}-{baseline}", FOLLOW) for i in (0, 1))))
        )
        if unavailable and (not omitted or paired_all([], SCREEN)):
            rule = dict(
                batch=small,
                ranks=1,
                pairs=[p for group in groups for p in group if (p["batch"], p["ranks"]) not in omitted_at(SCREEN)],
                basis="audited_original_no_feasible_paired_alternative",
                calibration_endpoint=None,
            )
        elif not unavailable and complete and (not extend or paired_all(longer, FOLLOW)):
            rule = freeze_rule(spec, results, stage, disputed(stage) | omitted_at(stage))
            if not rule:
                observed = [p for i in (0, 1) for p in pairs(spec, results, stage, i)
                            if (p["batch"], p["ranks"]) not in omitted_at(stage)]
                rule = dict(
                    batch=small,
                    ranks=1,
                    pairs=observed,
                    basis="native_batch_after_paired_review",
                    calibration_endpoint=stage,
                )
        if rule:
            applicable = [r for r in capacity_exclusions if not rule["calibration_endpoint"]
                          or r["limit"] <= rule["calibration_endpoint"]]
            if applicable:
                rule["capacity_exclusions"] = applicable
            decisions[row["binding"]] = {
                **rule,
                "model": mid,
                "old_formal_sha256": formal["formal_sha256"],
                "development_binding": dev,
                "model_binding": row["binding"],
                "at": time.time(),
            }
            self.save()
            add(f"s2-g{rule['batch']}r{rule['ranks']}", FORMAL, -250)
    return set(jobs.values())


def formal_entry(mid, binding, decision, rec):
    """Canonical identity of one accepted formal endpoint, also used in the final roster."""
    case = f"s2-g{decision['batch']}r{decision['ranks']}"
    require(rec["model"] == mid and rec.get("case", case) == case and rec["seed"] == 2026112011
            and rec["tokens"] == FORMAL and rec["selection_tokens"] == 16384
            and math.isfinite(rec["nll"]) and rec["nll"] >= 0
            and rec["batch"] == decision["batch"] and rec["world"] == decision["ranks"]
            and len(rec["checkpoints"]) == decision["ranks"] and decision["model_binding"] == binding,
            "wrong frozen formal result")
    return dict(binding=binding, plan=rec["plan"], case=case, seed=rec["seed"], tokens=rec["tokens"],
                checkpoint_sha256=[r["sha256"] for r in rec["checkpoints"]], selection_nll=rec["nll"],
                old_formal_sha256=decision["old_formal_sha256"], decision_sha256=digest(decision))


def seal_cohort(root, index, decisions, endpoints, manifest_sha, audit_sha, *, scope=None):
    manifest = read(root / "model-manifest.json")
    report = read(root / "stage-a-report.json")
    catalog = read(root / "control-catalog.json")
    subjects = {m["id"] for m in manifest["subjects"]}
    controls = {m["id"] for m in catalog["models"]}
    all_models = subjects | controls
    roles = {(m["subject_id"], m["kind"]) for m in catalog["matches"]}
    require(
        report["status"] == "passed"
        and len(subjects) == 344
        and len(catalog["matches"]) == 1032
        and roles == {(s, k) for s in subjects for k in ("dense_total", "dense_active", "moe_joint")}
        and {m["control_id"] for m in catalog["matches"]} == controls
        and {m["id"] for m in manifest["models"]} == all_models
        and not subjects & controls,
        "incomplete final catalog",
    )
    entries = {}
    members = scope["models"] if scope else sorted(all_models)
    if scope:
        from r3_efs.sites import independent_scope
        require(scope == independent_scope(scope["release"], scope["site"], all_models), "wrong site cohort")
    for mid in members:
        row = index.get(mid, {})
        if not row.get("formal"):
            return None
        h = row["binding"]
        d = decisions.get(h)
        if not d:
            return None
        name = f"s2-g{d['batch']}r{d['ranks']}"
        rec = endpoints.get(h, {}).get(name + "@" + str(FORMAL))
        if not rec:
            return None
        entries[mid] = formal_entry(mid, h, d, rec)
    seal = dict(
        schema="tide-segmented-confirmation-list/v1",
        stage_a_status="passed",
        stage_a_report_sha256=audit_sha,
        model_manifest_sha256=manifest_sha,
        control_catalog_sha256=sha(root / "control-catalog.json"),
        relation_count=1032,
        matched_controls=len(controls),
        repeat_status="cancelled",
        models=entries,
    )
    if scope:
        from r3_efs.sites import SITE_SEAL
        seal.update(schema=SITE_SEAL, scope=scope)
    return seal


def control_order(ctl, rows):
    root = ctl.control / "campaign/campaign"
    path = root / "control-catalog.json"
    final = path.is_file()
    near = read(path if final else root / "early-control-full.json")
    e = ctl.state["endpoints"]
    d = ctl.state["decisions"]
    values = {}
    for mid, row in rows.items():
        if mid in ctl.state.get("model_review", {}):
            continue
        dev = row.get("development_binding", row["binding"])
        ends = e.get(dev)
        if not ends:
            continue
        spec = ctl.spec(dev)
        rule = d.get(row["binding"], {})
        for limit in (SCREEN, FOLLOW):
            for i in (0, 1):
                group = pairs(spec, ends, limit, i)
                if group:
                    picked = next(
                        (
                            v
                            for v in group
                            if v["batch"] == rule.get("batch") and v["ranks"] == rule.get("ranks")
                        ),
                        None,
                    )
                    value = picked or max(group, key=lambda v: v["candidate_rate"])
                    if rule.get("batch") == spec["original_batch"]:
                        value = {
                            **value,
                            "batch": rule["batch"],
                            "ranks": 1,
                            "candidate_nll": value["baseline_nll"],
                        }
                    values[mid, limit, i] = value
    comparisons = []
    for m in near["matches"]:
        mid, ctrl = m["subject_id"], m["control_id"]
        for limit in (SCREEN, FOLLOW):
            for i in (0, 1):
                a, b = values.get((mid, limit, i)), values.get((ctrl, limit, i))
                if not a or not b:
                    continue
                before = a["baseline_nll"] - b["baseline_nll"]
                after = a["candidate_nll"] - b["candidate_nll"]
                comparisons.append(
                    dict(
                        subject=mid,
                        control=ctrl,
                        kind=m["kind"],
                        seed=a["seed"],
                        tokens=limit,
                        subject_batch=a["batch"],
                        subject_ranks=a["ranks"],
                        control_batch=b["batch"],
                        control_ranks=b["ranks"],
                        original_gap=before,
                        switched_gap=after,
                        reversal=before * after < 0,
                    )
                )
    return dict(final_matching=final, rows=comparisons)


def persistent_reversals(records):
    """Attribute a rank reversal only when both seeds compare exactly the same configurations."""
    votes = {}
    for r in records:
        if not r["reversal"] or "subject_batch" not in r:
            continue
        subject = (r["subject"], r["tokens"], r["subject_batch"], r["subject_ranks"])
        control = (r["control"], r["tokens"], r["control_batch"], r["control_ranks"])
        votes.setdefault((subject, control, r["original_gap"] > 0), set()).add(r["seed"])
    return {
        option for (s, c, _), seeds in votes.items() if seeds == {2026112001, 2026112002} for option in (s, c)
    }
