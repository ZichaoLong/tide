"""Frozen R4 research task definitions. This module is also shipped to the mount host."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MI = 1 << 20
STAGES = (
    "probe",
    "restore",
    "exploration24",
    "tune4",
    "tune24",
    "batch12",
    "batch48",
    "batch96",
    "bridge12",
    "long96",
    "continue128",
    "formal96",
    "formal128",
    "confirmation",
)
PRIORITY = dict(
    probe=100,
    restore=100,
    exploration24=10,
    tune4=40,
    tune24=40,
    batch12=15,
    batch48=15,
    batch96=18,
    bridge12=15,
    long96=40,
    formal96=40,
    continue128=-10,
    formal128=-10,
    confirmation=40,
    extend192=-15,
    extend384=-20,
)


def digest(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def seeded(salt, key):
    return digest([salt, key])


def variants(plan, model, stage, length, update):
    row = plan["rows"][model]
    # Scheduling priors only. Scientific identity is independent of observed speed and granted ranks.
    work_scale = (max(row["backbone"], 200000) / 3000000) ** 0.45
    if row["family"] == "tide":
        work_scale *= 8
    serial = max(15, length * work_scale / 1500)
    application = ["python3", "-u", "-m", "pilotlab.r4_train", "--case", "@task"]
    if plan["training_backend"] == "cpu":
        return [
            dict(id="cpu", argv=application, backend="cpu", chips=0, threads=1, ram_mib=2048, seconds=serial)
        ]
    # At least one full causal window per rank in an update. Rank count may change at complete groups.
    widths = [n for n in (1, 2, 4, 8) if n <= max(1, update // plan["sequence_length"])]
    ids = [f"npu{n}" for n in widths]
    return [
        dict(
            id=vid,
            argv=application,
            backend="npu",
            chips=n,
            threads=2,
            ram_mib=6144,
            hbm_mib="whole",
            seconds=max(20, serial / n**0.76 + 4 * (n - 1)),
            restore_from=ids,
            startup_seconds=12,
            save_seconds=5,
            restore_seconds=5,
        )
        for n, vid in zip(widths, ids)
    ]


def task(
    plan,
    stage,
    model,
    *,
    seed=None,
    lr=None,
    update=None,
    corpus="fineweb",
    parent=None,
    after=(),
    target=None,
    confirm=False,
    sampling_arm=None,
):
    seed = plan["exploration_seed"] if seed is None else seed
    update = plan["default_update_tokens"] if update is None else update
    lr = plan["default_lr"] if lr is None else lr
    target = plan["stages"].get(stage) if target is None else target
    parent_case = parent["metadata"]["r4"]["case"] if parent else None
    if parent_case is not None:
        if sampling_arm is not None and sampling_arm != parent_case.get("sampling_arm"):
            raise ValueError("cannot change sampling on a continuing trajectory")
        sampling_arm = parent_case.get("sampling_arm")
    start = parent_case["target_tokens"] if parent else 0
    if target is None or start > target or (start == target and not confirm):
        raise ValueError(f"invalid {stage} transition {start} -> {target}")
    if parent and (model, corpus, seed, lr, update) != tuple(
        parent_case[k] for k in ("model_id", "corpus", "seed", "lr", "update_tokens")
    ):
        raise ValueError("parent has a different training trajectory")
    row = plan["rows"][model]
    case = dict(
        model_id=model,
        corpus=corpus,
        seed=seed,
        data_seed=plan["data_seed"],
        eval_seed=62002,
        lr=lr,
        update_tokens=update,
        target_tokens=target,
        start_tokens=start,
        warmup_tokens=min(MI, plan.get("warmup_tokens", MI)),
        sequence_length=plan["sequence_length"],
        evaluation_split="confirmation" if confirm else "selection",
        evaluation_tokens=plan["confirmation_tokens"] if confirm else plan["eval_tokens"],
        activity_tokens=min(1024, plan["eval_tokens"]),
        microbatch_rows=1,
        checkpoint_steps=max(1, min(256, MI // update)),
        weight_decay=0.01,
        aux_weight=0.01,
        precision=plan.get("precision", "fp32"),
        mode="eval" if confirm else "train",
        parent_task=parent["id"] if parent else None,
    )
    if stage in ("probe", "restore"):
        case.update(evaluation_tokens=min(case["evaluation_tokens"], 512), checkpoint_steps=1)
    r5 = plan.get("schema") == "tide.r5.research.v1"
    if r5:
        from .r5_campaign import task_options
        task_options(plan, row, case, stage)
    if sampling_arm is not None:
        sampling = plan["design"].get("sampling", {})
        appendix = "embedded_spec" in row
        if appendix:
            allowed = (
                seed not in plan["formal_seeds"]
                and ((not parent and stage == "exploration24")
                     or (parent and stage == "long96" and parent_case["model"] == case["model"]
                         and start == plan["stages"]["exploration24"]))
                and target == plan["stages"][stage]
            )
        else:
            allowed = (
                model in plan["design"].get("crossover", ())
                and seed in sampling.get("seeds", ())
                and lr == plan["default_lr"]
                and (parent or stage == "batch96" and target == plan["stages"]["batch96"])
            )
        if (
            not r5
            or sampling_arm not in sampling.get("arms", {})
            or corpus != "fineweb"
            or not allowed
            or update != sampling["update_tokens"]
            or case["sequence_length"] != plan["sequence_length"]
        ):
            raise ValueError("invalid sampling trajectory")
        case.update(sampling_arm=sampling_arm, training_stream=sampling["arms"][sampling_arm])
    key = f'{stage}-{digest([plan["batch"],stage,case])[:22]}'
    case["id"] = key
    fields = [
        "model_id",
        "family",
        "corpus",
        "dataset_id",
        "plan_sha256",
        "seed",
        "steps",
        "optimizer_steps",
        "segment_steps",
        "tokens",
        "evaluation",
        "activity",
        "resources",
        "work",
        "checkpoint",
        "parent",
    ]
    equal = {
        "model_id": model,
        "family": row["family"],
        "tokens": target,
        "seed": seed,
        "plan_sha256": digest(case),
        "corpus": corpus,
        "dataset_id": plan["datasets"][corpus],
        "evaluation.status": "completed",
        "evaluation.split": case["evaluation_split"],
        "evaluation.tokens": case["evaluation_tokens"],
        "activity.qualified": True,
        "resources.update_tokens": update,
    }
    if row.get("model_sha256"):
        equal["resources.model_sha256"] = row["model_sha256"]
    # Exposed training steps are exact for the frozen branches (endpoints are complete optimizer steps).
    if target % update == 0 and start % update == 0:
        equal.update(optimizer_steps=target // update, segment_steps=(target - start) // update)
    r4 = dict(
        stage=stage,
        model_id=model,
        family=row["family"],
        case=case,
        line="formal" if seed in plan["formal_seeds"] else "development",
    )
    desc = dict(
        id=key,
        after=sorted(set(after) | ({parent["id"]} if parent else set())),
        priority=PRIORITY[stage],
        restart="checkpoint",
        allow_yield=True,
        allow_from_start=True,
        max_attempts=3,
        checkpoint_keep=2,
        family=model,
        scope=dict(
            corpus=plan["datasets"][corpus],
            model_id=model,
            update_tokens=update,
            microbatch_rows=case["microbatch_rows"],
            sequence_length=case["sequence_length"],
            segment_tokens=target - start,
            evaluation_tokens=case["evaluation_tokens"],
        ),
        metadata=dict(r4=r4, result_kind="science", result_fields=fields, result_equals=equal),
        variants=variants(plan, model, stage, target - start + case["evaluation_tokens"], update),
    )

    if r5:
        from .r5_campaign import dispatch
        return dispatch(plan, desc, row)
    return desc


def following(plan, parent, stage, **kw):
    c = parent["metadata"]["r4"]["case"]
    return task(
        plan,
        stage,
        c["model_id"],
        seed=c["seed"],
        lr=c["lr"],
        update=c["update_tokens"],
        corpus=c["corpus"],
        parent=parent,
        **kw,
    )


def initial_tasks(plan):
    if plan.get("schema") == "tide.r5.research.v1":
        from .r5_campaign import initial
        return initial(plan)
    design = plan["design"]
    rows = plan["rows"]
    gates = {}
    result = []
    for family in ("tide", "transformer", "moe"):
        representatives = sorted(
            (k for k, r in rows.items() if r["family"] == family), key=lambda k: (rows[k]["backbone"], k)
        )
        for model in dict.fromkeys((representatives[len(representatives) // 2], representatives[-1])):
            probe = task(plan, "probe", model)
            restored = following(plan, probe, "restore")
            result.extend((probe, restored))
            gates.setdefault(family, restored["id"])
            gates[model] = restored["id"]

    def gate(model):
        return [gates.get(model, gates[rows[model]["family"]])]

    result.extend(task(plan, "exploration24", k, after=gate(k)) for k in sorted(rows))
    for bin_id in sorted(design["bins"]):
        models = design["bins"][bin_id]
        for model in models:
            for lr in plan["rates"]:
                for seed in plan["dev_seeds"]:
                    result.append(task(plan, "tune4", model, lr=lr, seed=seed, after=gate(model)))
    for model in design["crossover"]:
        for seed in plan["dev_seeds"]:
            for update in (512, 2048):
                first = task(plan, "batch12", model, seed=seed, update=update, after=gate(model))
                result.append(first)
                result.append(following(plan, first, "batch48"))
    result.extend(task(plan, "bridge12", k, corpus="wikitext", after=gate(k)) for k in design["bridge"])
    if len(result) != len({r["id"] for r in result}):
        raise ValueError("duplicate initial task")
    return result
