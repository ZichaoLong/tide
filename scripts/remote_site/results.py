"""Small site results assembled strictly from accepted generations and their checkpoint ancestry."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from rank import read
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


def segments(area, state):
    result = []
    visited = set()
    cutoff = None
    while True:
        where = area.resolve()
        if where in visited or not where.is_relative_to((state / "attempts").resolve()):
            raise ValueError("invalid accepted checkpoint ancestry")
        visited.add(where)
        rank = read(area / "application-r0.json")
        if not rank:
            raise ValueError("missing accepted attempt receipt")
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
        manifest = Path(rank["resume"])
        ck = read(manifest)
        if (
            not ck
            or len(ck["ranks"]) != ck["world"]
            or ck["generation"] >= rank["generation"]
        ):
            raise ValueError("invalid resume group")
        cutoff = ck["step"]
        area = manifest.parents[2]
    return list(reversed(result))


def trajectory(parts):
    bins = defaultdict(lambda: [0, 0.0])
    spikes = []
    batches = []
    selection = []
    duration = 0.0
    steps = 0
    last_step = 0
    missing = False
    for _, rows, attempt, _ in parts:
        if not rows or any(r is None for r in rows):
            missing = True
            continue
        lead = rows[0]
        if lead["steps"] and (
            lead["last_step"] - lead["steps"] != last_step and last_step
        ):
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
        selection.extend(lead["selection"])
        for r in rows[:1] if lead["scope"] == "global" else rows:
            for idx, (n, total) in r["bins"].items():
                bucket = bins[(r["window_tokens"], int(idx))]
                bucket[0] += n
                bucket[1] += total
            spikes.extend(r["spikes"])
    return dict(
        training_seconds=None if missing else duration,
        optimizer_steps=None if missing else steps,
        batches=batches or None,
        partial=missing,
        nll=[
            dict(end_token=(i + 1) * w, tokens=n, mean=s / n)
            for (w, i), (n, s) in sorted(bins.items())
            if n
        ],
        selection=selection[-32:],
        spikes=sorted(spikes, key=lambda r: -r["nll"])[:8],
    )


def export(state, output):
    from runqlib.work_ledger import Journal

    j = Journal(state)
    site = read(state / "site.json")
    rows = {}
    for task in j.config["tasks"]:
        s = j.get(task)
        if s["state"] != "accepted":
            raise ValueError(f"{task} 尚未接受，当前 {s['state']}")
        area = j.attempt(s)
        receipt = read(area / "application-r0.json")
        if (
            not receipt
            or receipt["generation"] != s["generation"]
            or receipt["task"] != task
            or receipt["rc"]
            or receipt["diagnostic"]
        ):
            raise ValueError("缺少该代成功的业务回执 " + task)
        for i in range(1, receipt["world"]):
            peer = read(area / f"application-r{i}.json", {})
            if (
                peer.get("rank") != i
                or peer.get("rc") != 0
                or peer.get("diagnostic")
                or any(
                    peer.get(k) != receipt[k]
                    for k in (
                        "world",
                        "revision",
                        "task",
                        "generation",
                        "implementation",
                        "variant",
                    )
                )
            ):
                raise ValueError(f"{task} 缺少同代 rank {i} 成功回执")
        fields = j.config["tasks"][task]["metadata"].get("result_fields", [])
        product = read(area / "result-r0.json", {})
        parts = segments(area, state)
        metrics = trajectory(parts)
        costs = []
        for gen in range(1, s["generation"]):
            prev = read(area.parent / str(gen) / "application-r0.json")
            if prev:
                costs.append(prev.get("elapsed"))
        known = sum(t or 0 for t in costs)
        prefix = [rs for _, rs, _, cut in parts if cut is not None]
        accepted_prefix_seconds = (
            None
            if any(not rs or None in rs for rs in prefix)
            else sum(max(r["seconds"] for r in rs) for rs in prefix)
        )
        rows[task] = dict(
            generation=s["generation"],
            variant=s["variant"],
            ranks=receipt["world"],
            implementation=receipt["implementation"],
            application_sha256=receipt["source_sha256"],
            runq_commit=receipt.get("runq_commit"),
            program_revision=receipt["revision"],
            fields={k: product[k] for k in fields},
            wall_seconds=receipt["elapsed"],
            previous_attempt_seconds=known,
            previous_attempt_time_missing=any(t is None for t in costs),
            previous_accepted_training_seconds=accepted_prefix_seconds,
            **metrics,
        )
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


def merge(inputs, output, require_all=True):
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
        if merged is None:
            merged = dict(fields, sites=[], tasks={})
        if any(merged[k] != v for k, v in fields.items()):
            raise ValueError("输入来自不同批次或归属清单")
        owned = {k for k, v in value["owners"].items() if v in value["sites"]}
        if owned != set(value["tasks"]):
            raise ValueError("站内任务清单不完整")
        for task, row in value["tasks"].items():
            if task in merged["tasks"] and merged["tasks"][task] != row:
                raise ValueError("结果冲突 " + task)
            merged["tasks"][task] = row
        merged["sites"] = sorted(set(merged["sites"] + value["sites"]))
    if merged is None or require_all and set(merged["tasks"]) != set(merged["owners"]):
        raise ValueError("还有站点结果未到齐")
    merged["sha256"] = seal(merged)
    write(output, merged)
    return dict(file=str(output), tasks=len(merged["tasks"]), sha256=merged["sha256"])
