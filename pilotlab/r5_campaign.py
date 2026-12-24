"""R5 research identity and finite, independently advancing cohorts."""

from .r4_campaign import MI, digest, task, following
from .r5_sampling import ARMS, BLOCK, audit

SCHEMA = "tide.r5.research.v1"


def prepare(datasets, corpus):
    from .r5_models import registry, GROUPS

    rows, models, groups = registry()
    # Six development nominations per cohort. Freeze complete mechanism comparisons
    # before the first receipt. Wild cards compete within their own cohort only.
    anchors = {
        "A": ["A-d128-l6-f2-e0-k0", "A-d128-l6-f2-e8-k2", "A-d256-l6-f2-e0-k0", "A-d256-l6-f2-e8-k2"],
        "B": ["B-d128-l6-" + m for m in ("home", "exchange", "lanes", "memory")],
        "C": ["C-d128-" + a + "-" + r + "-private" for a in ("adjacent", "xor") for r in ("none", "local")],
        "D": ["D-d128-exchange-" + r for r in ("none", "local", "weighted", "narrow")],
        "E": ["E-d128-n32-" + h + "-" + t for h in ("two", "binary") for t in ("settle", "timed")],
        "F": ["F-lattice-" + q for q in ("regional", "private", "ffn", "receive")],
        "G": ["G-moe-s" + str(j) + "-fixed" for j in range(4)],
        "H": ["H-d128-n16-" + q for q in ("fc", "repeat", "short", "cover")],
    }
    # Two strict role searches and six complete mechanistic panels.
    fixed = {"panel-" + key: members for key, members in anchors.items()}
    for key, ids in groups.items():
        fixed["wild-" + key] = [i for i in ids if i not in anchors[key]]
    bins = {k: [a[0], a[1]] for k, a in anchors.items()}
    # Include both tuned dense and MoE.
    assert all(name in rows for v in fixed.values() for name in v)
    design = dict(
        groups=groups,
        questions=GROUPS,
        bins=bins,
        fixed_groups=fixed,
        development_pools=[],
        budget_edges=[0, 3_000_000, 8_000_000, 20_000_000, 10**12],
        core=["panel-" + g if g not in "EH" else "match-" + g for g in groups],
        match={"panel-H": anchors["H"][-1], "panel-E": anchors["E"][0]},
        crossover=[anchors["A"][0], anchors["A"][1], anchors["C"][0], anchors["C"][-1]],
        bridge=[x[0] for x in anchors.values()],
    )
    plan = dict(
        schema=SCHEMA,
        rows=rows,
        design=design,
        datasets=datasets,
        model_table_sha256=digest(models),
        stages=dict(
            probe=6144,
            restore=8192,
            **{
                s: int(n * MI)
                for s, n in [
                    ("exploration24", 24),
                    ("tune4", 4),
                    ("tune24", 24),
                    ("batch96", 96),
                    ("bridge12", 12),
                    ("long96", 96),
                    ("continue128", 128),
                    ("formal96", 96),
                    ("extend192", 192),
                    ("extend384", 384),
                ]
            },
        ),
        default_update_tokens=2048,
        sequence_length=128,
        training_backend="npu",
        eval_tokens=16384,
        confirmation_tokens=131072,
        rates=[0.00015, 0.0003, 0.0006],
        default_lr=0.0003,
        dev_seeds=[5021, 5022],
        exploration_seed=5011,
        replicate_seed=5012,
        formal_seeds=[5101, 5102, 5103],
        data_seed=62001,
        matching=dict(parameter_relative=0.1, ratio_absolute=0.02, nll_margin=0.02),
        limits=dict(
            development_tracks=384,
            maximum_training_mi=33376,
            formal_panels=8,
            extension_trajectories=dict(batch96=8, formal96=12),
            probe_restore_tokens=16 * 8192,
        ),
        criteria=dict(
            panel="primary_seed_fixed",
            wild="all_registered_seeds_mean_nll_then_other_min_mean_A_window128",
            tuning="per_model_min_mean_nll_both_seeds_then_lr",
            match="min_normalized_max_then_sum_then_id",
            formal="common_default_lr_three_new_seeds",
            evaluation="confirmation_only_after_own_formal96",
        ),
        milestones_mi=[1, 4, 12, 24, 48, 96, 128, 192, 384],
    )
    from .r5_execution import VERSION
    plan["execution"] = VERSION
    update = plan["default_update_tokens"]
    if corpus.id != datasets["fineweb"]:
        raise ValueError("sampling audit must use the frozen FineWeb data")
    design["sampling"] = dict(
        arms=ARMS,
        seeds=[s + 20 for s in plan["dev_seeds"]],
        block=BLOCK,
        update_tokens=update,
        expected=audit(corpus, plan["data_seed"], plan["sequence_length"], update, plan["stages"]["batch96"]),
    )
    plan["batch"] = "tide-r5-" + digest(plan)[:12]
    return plan, models


def initial(plan):
    tasks = []
    gates = {}
    for group, cohort in sorted(plan["design"]["groups"].items()):
        ordered = sorted(cohort, key=lambda k: (plan["rows"][k]["backbone"], k))
        for model in dict.fromkeys((ordered[len(ordered) // 2], ordered[-1])):
            a = task(plan, "probe", model)
            b = following(plan, a, "restore")
            tasks.extend([a, b])
            gates.setdefault(group, b["id"])
            gates[model] = b["id"]

    def add(stage, model, **opts):
        row = plan["rows"][model]
        t = task(plan, stage, model, after=[gates.get(model, gates[row["cohort"]])], **opts)
        tasks.append(t)

    for k, row in sorted(plan["rows"].items()):
        for seed in [plan["exploration_seed"], plan["replicate_seed"]][: row["seeds"]]:
            add("exploration24", k, seed=seed)
    for _, lane in sorted(plan["design"]["bins"].items()):
        for k in lane:
            for lr in plan["rates"]:
                for s in plan["dev_seeds"]:
                    add("tune4", k, seed=s, lr=lr)
    sampling = plan["design"]["sampling"]
    for k in plan["design"]["crossover"]:
        for s in sampling["seeds"]:
            for arm in ARMS:
                add("batch96", k, seed=s, update=sampling["update_tokens"], sampling_arm=arm)
            add("batch96", k, seed=s, update=8192)
    for k in plan["design"]["bridge"]:
        add("bridge12", k, corpus="wikitext")
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate training task")
    return tasks


def task_options(plan, row, case, stage):
    case["sequence_length"] = row["window"]
    if stage in ("long96", "formal96", "continue128", "extend192", "extend384", "batch96"):
        case["evaluation_tokens"] = plan["confirmation_tokens"]
    if plan["training_backend"] == "npu":
        if row["family"] != "tide":
            micro = 4
        elif (
            row["timing"] == "timed" or row["window"] > 128 or row["n"] >= 32 or row["graph"]["nodes"] > 180
        ):
            micro = 1
        else:
            micro = 2 if row["width"] <= 128 else 1
        case["microbatch_rows"] = micro
    case["study"] = "R5"
    case["observe_mi"] = plan["milestones_mi"]
    if "embedded_spec" in row:
        case["model"] = row["embedded_spec"]


def dispatch(plan, desc, row):
    meta = desc["metadata"]["r4"]
    cohort = row["cohort"]
    meta["cohort"] = cohort
    case = meta["case"]
    if "sampling_arm" in case:
        equal = desc["metadata"]["result_equals"]
        equal["resources.training_stream"] = case["training_stream"]
        if meta["stage"] in ("batch96", "long96"):
            expected = plan["design"]["sampling"]["expected"][case["sampling_arm"]]
            equal.update({"work.document_batches." + k: v for k, v in expected.items()})
    if meta["stage"] == "exploration24":
        design = plan["design"]
        model = meta["model_id"]
        fixed = model in design["fixed_groups"].get("panel-" + cohort, [])
        # Stagger the inputs to long conditional branches. Keeping every wild
        # pool open until the last ordinary exploration creates a long serial tail.
        cohort_order = {"E": 21, "G": 20, "C": 19, "F": 18, "D": 17, "H": 16}
        desc["priority"] = 35 if fixed else cohort_order.get(cohort, 15)
        if fixed and case["seed"] == plan["exploration_seed"]:
            desc["priority"] = 38
        if cohort == "A" or model in design.get("match", {}).values() or model in design.get("crossover", ()):
            desc["priority"] = 39
        if cohort == "E" and fixed:
            desc["priority"] = 41
    if meta["stage"] == "batch96":
        desc["priority"] = 37 if case["seed"] == plan["design"]["sampling"]["seeds"][0] else 36
    if plan["training_backend"] == "npu":
        # Conservative duration prior. This is a soft scheduling input, not a deadline.
        baseline = (
            3
            if row["family"] == "transformer"
            else 10
            if row["family"] == "moe"
            else (190 if row["timing"] == "timed" else 137)
        )
        desc["variants"] = [
            v for v in desc["variants"] if v["chips"] * row["window"] <= case["update_tokens"]
        ]
        for v in desc["variants"]:
            v["restore_from"] = [r["id"] for r in desc["variants"]]
            v["seconds"] = max(
                50,
                baseline
                * 3600
                * (case["target_tokens"] - case["start_tokens"] + case["evaluation_tokens"])
                / (24 * MI)
                / v["chips"] ** 0.75,
            )
        from .r5_execution import VERSION, apply_profiles
        if plan.get("execution") == VERSION:
            apply_profiles(desc, row)
            hours = desc["variants"][0]["seconds"] / 3600
            extreme = cohort == "E" and row["width"] == 256 and row["n"] == 64 and row["timing"] == "timed"
            if meta["stage"] == "exploration24" and hours > 72:
                desc["priority"] = 50 if extreme else 45 if hours >= 96 else 41
            if meta["stage"] not in ("probe", "restore") and case["mode"] == "train":
                desc["scale"] = dict(migrate=hours >= 36, wait_s=1800 if hours >= 96 else 600 if hours >= 36 else 0)
                if cohort == "E" and row["n"] >= 16:
                    desc["scale"]["prefer"] = 8 if extreme or row["n"] >= 32 and hours >= 96 else 4
            return desc
    return desc


def decision_names(plan):
    design = plan["design"]
    return {
        **{"tune-" + k: "tune24" for k in design["bins"]},
        **dict.fromkeys(design["fixed_groups"], "long96"),
        **{"match-" + k[-1]: "formal96" for k in design["match"]},
    }


def decide(plan, ev, key, rank_recipes, match_score):
    """Use only the preregistered tracks. Independent appendices cannot change the denominator."""
    d = plan["design"]
    if key.startswith("tune-"):
        ids = d["bins"][key[-1]]
        inputs = [
            task(plan, "tune4", m, seed=s, lr=lr)
            for m in ids
            for s in plan["dev_seeds"]
            for lr in plan["rates"]
        ]
        ranking = rank_recipes(ev, inputs, plan["dev_seeds"])
        if ranking is None:
            return None
        order, evidence = ranking
        members, tasks = [], []
        for m in ids:
            chosen = next((x for x in order if x[1] == m), None)
            if chosen:
                score, _, lr, seeds = chosen
                members.append(dict(model=m, role="development", lr=lr, mean_nll=score))
                tasks.extend(following(plan, ev.by_id[r["task"]], "tune24") for r in seeds.values())
        return "tuning", members, evidence, tasks, dict(complete_pairs=len(order))
    matching = key.startswith("match-")
    wild = key.startswith("wild-")
    if matching:
        anchor = d["match"]["panel-" + key[-1]]
        ids = [anchor, *d["groups"]["A"]]
    else:
        ids = d["fixed_groups"][key]
    if wild:
        ids = [m for m in ids if plan["rows"][m]["window"] == plan["sequence_length"]]
    primary = plan["exploration_seed"]
    sources = {
        m: [
            task(plan, "exploration24", m, seed=s)
            for s in [primary, plan["replicate_seed"]][: (plan["rows"][m]["seeds"] if wild else 1)]
        ]
        for m in ids
    }
    if any(not ev.terminal(t) for items in sources.values() for t in items):
        return None
    samples = {m: [ev.get(t) for t in inputs] for m, inputs in sources.items()}
    evidence = [v for items in samples.values() for v in items if v]
    if len({v["coverage"] for v in evidence}) > 1 and (matching or wild):
        raise ValueError("inconsistent coverage for matched role")
    ready = {m: vals[0] for m, vals in samples.items() if all(vals)}
    members, tasks, missing = [], [], []
    if matching:
        for role in ("tide", "dense_P", "dense_A", "moe_joint"):
            if role == "tide":
                selected = anchor if anchor in ready else None
            else:
                family = "moe" if role == "moe_joint" else "transformer"
                scored = []
                for m, r in ready.items():
                    if anchor in ready and plan["rows"][m]["family"] == family:
                        score = match_score(ready[anchor], r, role, plan["matching"])
                        if score is not None:
                            scored.append((score, m))
                selected = min(scored)[1] if scored else None
            if selected:
                members.append(dict(model=selected, role=role, lr=plan["default_lr"]))
            else:
                missing.append(role)
    else:
        if wild:
            scores = {m: sum(v["nll"] for v in samples[m]) / len(samples[m]) for m in ready}
            best = sorted(scores, key=lambda m: (scores[m], m))
            # A separate capacity slot keeps a low-activity candidate regardless of its early NLL.
            second = min(
                best[1:],
                key=lambda m: (sum(v["a"] for v in samples[m]) / len(samples[m]), scores[m], m),
                default=None,
            )
            chosen = best[:1] + ([second] if second else [])
            missing = ["slot-" + str(i) for i in range(len(chosen), 2)]
        else:
            chosen = [m for m in ids if m in ready]
            missing = [m for m in ids if m not in ready]
        for j, m in enumerate(chosen):
            role = ("best_nll", "low_activity")[j] if wild else "fixed-" + str(j)
            members.append(dict(model=m, role=role, lr=plan["default_lr"]))
            long = following(plan, ev.by_id[ready[m]["task"]], "long96")
            tasks.extend([long, following(plan, long, "continue128")])
    if key in d["core"]:
        for m in dict.fromkeys(x["model"] for x in members):
            for seed in plan["formal_seeds"]:
                formal = task(plan, "formal96", m, seed=seed)
                tasks.extend(
                    [
                        formal,
                        following(
                            plan, formal, "confirmation", target=plan["stages"]["formal96"], confirm=True
                        ),
                    ]
                )
    return (
        ("match" if matching else "wild" if wild else "panel"),
        members,
        evidence,
        tasks,
        dict(missing_roles=missing),
    )


def validate_facts(plan, snapshot):
    """Check scientific values against the declared model, recipe, input and trajectory."""
    import math

    for key, entry in snapshot["tasks"].items():
        fields = entry["fields"]
        c = snapshot["members"][key]["contract"]["r4"]["case"]
        row = plan["rows"].get(c["model_id"])
        model_hash = row["model_sha256"] if row else digest(c["model"])
        ev = fields["evaluation"]
        parent = c["parent_task"]
        a = fields["activity"]
        arm = c.get("sampling_arm")
        if arm is not None:
            stats = fields["work"].get("document_batches", {})
            if (
                arm not in ARMS or ARMS[arm] != c["training_stream"]
                or fields["resources"].get("training_stream") != c["training_stream"]
                or stats.get("tokens") != c["target_tokens"]
                or stats.get("updates") != fields["optimizer_steps"]
                or (snapshot["members"][key]["contract"]["r4"]["stage"] in ("batch96", "long96")
                    and stats != plan["design"]["sampling"]["expected"][arm])
            ):
                raise ValueError("unverified sampling order " + key)
        if (
            key != c["id"]
            or digest(c) != fields["plan_sha256"]
            or fields["dataset_id"] != plan["datasets"][c["corpus"]]
            or fields["resources"]["model_sha256"] != model_hash
            or fields["tokens"] != c["target_tokens"]
            or fields["seed"] != c["seed"]
            or fields["model_id"] != c["model_id"]
            or ev["split"] != c["evaluation_split"]
            or ev["tokens"] != c["evaluation_tokens"]
            or not math.isfinite(ev["nll"])
            or not math.isclose(ev["nll_sum"], ev["tokens"] * ev["nll"], rel_tol=1e-10)
            or sum(g["tokens"] for g in ev["groups"]) != ev["tokens"]
            or not math.isclose(math.fsum(g["nll_sum"] for g in ev["groups"]), ev["nll_sum"], rel_tol=1e-10)
            or not a["qualified"]
            or not 0 <= a["active_ratio"] <= 1
            or parent
            and (
                parent not in snapshot["tasks"]
                or snapshot["tasks"][parent]["fields"]["tokens"] != c["start_tokens"]
                or snapshot["members"][parent]["contract"]["r4"]["case"].get("sampling_arm") != arm
            )
        ):
            raise ValueError("unverified R5 endpoint " + key)
