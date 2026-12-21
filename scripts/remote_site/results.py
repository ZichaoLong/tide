"""Small site results assembled strictly from accepted generations and their checkpoint ancestry."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from rank import read
from result_contract import accepted_fields, check_execution, read_fields, validate_contract
from site_metrics import write


def seal(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def segments(area, state, *, attempts=None):
    attempts = Path(attempts) if attempts is not None else state / "attempts"
    result = []
    visited = set()
    cutoff = None
    source_group = None
    while True:
        where = area.resolve()
        if where in visited or not where.is_relative_to(attempts.resolve()):
            raise ValueError("invalid accepted checkpoint ancestry")
        visited.add(where)
        rank = read(area / "application-r0.json")
        if not rank:
            raise ValueError("missing accepted attempt receipt")
        if rank["generation"] != int(area.name) or rank.get("diagnostic"):
            raise ValueError("generation does not own scientific checkpoint ancestry")
        if source_group and any(rank[k] != source_group[k] for k in ("world", "variant")):
            raise ValueError("checkpoint belongs to a different rank group")
        if result and (
            rank["task"] != result[-1][2]["task"]
            or rank["generation"] >= result[-1][2]["generation"]
        ):
            raise ValueError("checkpoint belongs to another task or future generation")
        rows = [
            read(
                area
                / "metrics"
                / f"{cutoff if cutoff is not None else 'final'}-r{i}.json"
            )
            for i in range(rank["world"])
        ]
        result.append((area, rows, rank, cutoff))
        if not rank.get("resume"):
            break
        # Instance and read-only clients can mount the same volume at different roots.
        suffix = Path(rank["resume"]).parts[-5:]
        if (len(suffix) != 5 or suffix[0] != area.parent.name or not suffix[1].isdecimal()
            or suffix[2] != "checkpoints" or not suffix[3].isdecimal() or suffix[4] != "complete.json"):
            raise ValueError("invalid accepted checkpoint location")
        manifest = attempts.joinpath(*suffix)
        ck = read(manifest)
        if (
            not ck
            or ck["generation"] != int(suffix[1]) or ck["step"] != int(suffix[3])
            or len(ck["ranks"]) != ck["world"]
            or any(part["rank"] != i or any(part[k] != ck[k] for k in ("step", "generation", "world", "variant"))
                   for i, part in enumerate(ck["ranks"]))
            or ck["generation"] >= rank["generation"]
        ):
            raise ValueError("invalid resume group")
        cutoff = ck["step"]
        source_group = ck
        area = manifest.parents[2]
    return list(reversed(result))


def phases(parts):
    """Replicated small-batch prefix updates have one logical loss for each optimizer step."""
    for area, rows, attempt, cutoff in parts:
        if rows and rows[0] and rows[0].get("prefix"):
            prefix = rows[0]["prefix"]
            yield area, [prefix], dict(attempt, world=prefix["replicas"]), cutoff
        yield area, rows, attempt, cutoff


def trajectory(parts):
    bins = defaultdict(lambda: [0, 0.0])
    spikes = []
    batches = []
    selection = {}
    duration = 0.0
    steps = 0
    last_step = 0
    imported = None
    missing = False
    for _, rows, attempt, _ in phases(parts):
        if not rows or any(r is None for r in rows):
            missing = True
            continue
        lead = rows[0]
        if lead.get("imported") and imported is None:
            imported = lead["imported"]
            if not last_step:
                last_step = imported["steps"]
        if lead["steps"] and lead["last_step"] - lead["steps"] != last_step and not missing:
            raise ValueError("training steps overlap or have a gap")
        if any(r["rank"] != i for i, r in enumerate(rows)):
            raise ValueError("metric row is from a different rank")
        if any(
            (r["last_step"], r["steps"], r["scope"], r["batches"], r["window_tokens"])
            != (
                lead["last_step"],
                lead["steps"],
                lead["scope"],
                lead["batches"],
                lead["window_tokens"],
            )
            for r in rows
        ):
            raise ValueError("rank training trajectories disagree")
        if lead["steps"]:
            last_step = lead["last_step"]
        steps += lead["steps"]
        duration += max(r["seconds"] for r in rows)
        for seg in lead["batches"]:
            seg = dict(seg, ranks=attempt["world"])
            if (
                batches
                and batches[-1]["last"] + 1 == seg["first"]
                and (batches[-1]["batch"], batches[-1]["ranks"])
                == (seg["batch"], seg["ranks"])
            ):
                batches[-1]["last"] = seg["last"]
            else:
                batches.append(seg)
        for item in lead["selection"]:
            # A restored endpoint may have to repeat evaluation; retain its accepted reading once.
            selection[item["step"], item["tokens"], item["split"]] = item
        for r in rows[:1] if lead["scope"] == "global" else rows:
            for idx, (n, total) in r["bins"].items():
                bucket = bins[(r["window_tokens"], int(idx))]
                bucket[0] += n
                bucket[1] += total
            spikes.extend(r["spikes"])
    return dict(
        training_seconds=None if missing else duration,
        optimizer_steps=None if missing else steps,
        imported_prefix=imported,
        batches=batches or None,
        partial=missing,
        nll=[
            dict(end_token=(i + 1) * w, tokens=n, mean=s / n)
            for (w, i), (n, s) in sorted(bins.items())
            if n
        ],
        selection=list(selection.values())[-32:],
        spikes=sorted(spikes, key=lambda r: -r["nll"])[:8],
    )


def valid_program(area, receipt, revisions, site, rolling):
    pin = read(area / "site-program.json")
    if pin:
        return (pin.get("release") == receipt.get("release") and
                pin.get("revision") == receipt["revision"] and
                pin.get("implementation") == site["implementation"] and
                pin.get("controller_revisions") == sorted(revisions))
    return not rolling and (not revisions or revisions == {str(receipt["revision"])})


def accepted_row(j, task, descriptor, s, attempts, site):
    state = j.path
    area = attempts / j.attempt(s).parent.name / str(s["generation"])
    receipt = read(area / "application-r0.json")
    grant = next((v for v in descriptor["variants"] if v["id"] == s["variant"]), None)
    if grant is None or len(s["parts"]) != grant["nodes"]:
        raise ValueError("认领的配方或节点组与任务清单不同 " + task)
    world = grant["nodes"] * max(1, grant["chips"])
    revisions = {str(p["labels"]["program"]) for p in s["parts"] if "program" in p.get("labels", {})}
    if (
        not receipt
        or receipt["generation"] != s["generation"]
        or receipt.get("rank") != 0
        or receipt.get("variant") != grant["id"]
        or type(receipt.get("world")) is not int or receipt["world"] != world
        or receipt.get("implementation") != site["implementation"]
        or not valid_program(area, receipt, revisions, site, j.raw.get("rolling"))
        or receipt["task"] != task
        or receipt.get("phase") != "finished" or receipt.get("rc") != 0
        or receipt["diagnostic"]
    ):
        raise ValueError("缺少该代成功的业务回执 " + task)
    for i in range(1, world):
        peer = read(area / f"application-r{i}.json", {})
        if (
            peer.get("rank") != i
            or peer.get("release") != receipt.get("release")
            or peer.get("rc") != 0
            or peer.get("phase") != "finished"
            or peer.get("diagnostic")
            or peer.get("execution_profile") != receipt.get("execution_profile")
            or any(
                peer.get(k) != receipt[k]
                for k in (
                    "world",
                    "revision",
                    "task",
                    "generation",
                    "implementation",
                    "variant",
                    "runq_commit",
                    "source_sha256",
                )
            )
        ):
            raise ValueError(f"{task} 缺少同代 rank {i} 成功回执")
    meta = descriptor["metadata"]
    fields = read_fields(meta, area / "result-r0.json")
    if descriptor.get("capacity") and meta.get("r4"):
        expected = check_execution(descriptor, fields, grant["id"], s["generation"], world)
        if receipt.get("execution_profile") != expected:
            raise ValueError(f"{task} execution differs from the declared variant")
    if meta.get("r4"):
        for i in range(1, world):
            peer_result = read_fields(meta, area / f"result-r{i}.json")
            if descriptor.get("capacity") and any(peer_result["resources"].get(k) != fields["resources"].get(k)
                    for k in ("execution_profile", "execution_segments", "row_trials", "microbatch_rows_per_rank", "evaluation_rows")):
                raise ValueError(f"{task} inconsistent rank execution history")
            for name in ("model_id", "plan_sha256", "seed", "tokens", "steps", "evaluation", "checkpoint"):
                if name in fields and peer_result.get(name) != fields[name]:
                    raise ValueError(f"{task} rank {i} 的全局科研字段 {name} 与 rank 0 不符")
    parts = segments(area, state, attempts=attempts)
    metrics = trajectory(parts)
    costs = []
    for gen in range(1, s["generation"]):
        prev = read(area.parent / str(gen) / "application-r0.json")
        if prev:
            costs.append(prev.get("elapsed"))
        elif (area.parent / str(gen) / "started").is_dir():
            costs.append(None)
    known = sum(t or 0 for t in costs)
    prefix = [rs for _, rs, _, cut in phases(parts) if cut is not None]
    accepted_prefix_seconds = (
        None
        if any(not rs or None in rs for rs in prefix)
        else sum(max(r["seconds"] for r in rs) for rs in prefix)
    )
    return dict(
        generation=s["generation"],
        variant=s["variant"],
        ranks=receipt["world"],
        implementation=receipt["implementation"],
        application_sha256=receipt["source_sha256"],
        runq_commit=receipt.get("runq_commit"),
        executor_commits=receipt.get("executor_commits", []),
        release=receipt.get("release"),
        program_revision=receipt["revision"],
        result_kind=validate_contract(meta),
        fields=fields,
        wall_seconds=receipt["elapsed"],
        previous_attempt_seconds=known,
        previous_attempt_time_missing=any(t is None for t in costs),
        previous_accepted_training_seconds=accepted_prefix_seconds,
        **metrics,
    )


def export(state, output, *, attempts=None):
    from runqlib.work_ledger import Journal

    j = Journal(state)
    if j.raw.get("rolling"):
        raise ValueError("滚动批次用 snapshot 导出进展，或 seal 完成全站封存")
    attempts = Path(attempts) if attempts is not None else state / "attempts"
    site = read(state / "site.json")
    rows = {}
    for task, descriptor in j.config["tasks"].items():
        s = j.get(task)
        if s["state"] != "accepted":
            raise ValueError(f"{task} 尚未接受，当前 {s['state']}")
        rows[task] = accepted_row(j, task, descriptor, s, attempts, site)
    value = dict(
        schema="tide.site.results.v1",
        batch=site["batch"],
        baseline=site["base"],
        owners=site["owners"],
        sites=[site["site"]],
        tasks=rows,
    )
    value["sha256"] = seal(value)
    write(output, value)
    return dict(
        file=str(output),
        tasks=len(rows),
        bytes=output.stat().st_size,
        sha256=value["sha256"],
    )


def merge(inputs, output, require_all=True, *, expected, contracts=None):
    merged = None
    for path in inputs:
        value = read(path)
        if (
            not isinstance(value, dict)
            or value.pop("sha256", None) != seal(value)
            or value["schema"] != "tide.site.results.v1"
        ):
            raise ValueError("结果标识或摘要不符 " + str(path))
        fields = {k: value[k] for k in ("schema", "batch", "baseline", "owners")}
        if any(fields[k] != expected[k] for k in ("batch", "baseline", "owners")):
            raise ValueError(f"本批 {expected['batch']} ({expected['baseline'][:12]}) 与回传 "
                             f"{fields['batch']} ({fields['baseline'][:12]}) 的身份或任务归属不同")
        if merged is None:
            merged = dict(fields, sites=[], tasks={})
        if any(merged[k] != v for k, v in fields.items()):
            raise ValueError("输入来自不同批次或归属清单")
        sites = value.get("sites")
        if not isinstance(sites, list) or not sites or not set(sites) <= set(expected["owners"].values()):
            raise ValueError("站点名不在本批归属清单")
        owned = {k for k, v in value["owners"].items() if v in sites}
        if owned != set(value["tasks"]):
            raise ValueError("站内任务清单不完整")
        for task, row in value["tasks"].items():
            if contracts is not None:
                meta = contracts[task]
                kind = validate_contract(meta)
                if (row.get("result_kind", kind) != kind
                        or accepted_fields(meta, row.get("fields")) != row.get("fields")):
                    raise ValueError("任务结果与本批验收条件不符 " + task)
            if task in merged["tasks"] and seal(merged["tasks"][task]) != seal(row):
                raise ValueError("结果冲突 " + task)
            merged["tasks"][task] = row
        merged["sites"] = sorted(set(merged["sites"] + value["sites"]))
    if merged is None or require_all and set(merged["tasks"]) != set(merged["owners"]):
        raise ValueError("还有站点结果未到齐")
    merged["sha256"] = seal(merged)
    write(output, merged)
    return dict(file=str(output), tasks=len(merged["tasks"]), sha256=merged["sha256"])
