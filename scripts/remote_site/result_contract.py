"""The project's declared distinction between an execution and a scientific result."""

import json
import math
import os
import stat
import statistics


def validate_contract(meta):
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    fields = meta.get("result_fields", [])
    if not isinstance(fields, list) or not all(isinstance(k, str) and k.strip() for k in fields):
        raise ValueError("metadata.result_fields must list required result keys")
    if len(set(fields)) != len(fields):
        raise ValueError("duplicate scientific result field")
    kind = meta.get("result_kind", "science" if fields else None)
    if kind not in ("execution", "science") or (kind == "science") != bool(fields):
        raise ValueError("declare result_fields for science or result_kind=execution for a command")
    expected = meta.get("result_equals", {})
    if not isinstance(expected, dict):
        raise ValueError("metadata.result_equals must be a mapping")
    for path, target in expected.items():
        if not isinstance(path, str) or not all(path.split(".")) or path.split(".")[0] not in fields:
            raise ValueError("result_equals must address a declared result field")
        if target is None or isinstance(target, (dict, list)):
            raise ValueError("result_equals expects a scalar target for " + path)
    json.dumps(expected, allow_nan=False)
    return kind


def accepted_fields(meta, product):
    kind = validate_contract(meta)
    if kind == "execution":
        return {}
    if not isinstance(product, dict):
        raise ValueError("missing scientific result object")
    json.dumps(product, allow_nan=False)
    fields = {}
    for key in meta["result_fields"]:
        value = product.get(key)
        if (value is None or isinstance(value, str) and not value.strip()
                or isinstance(value, (list, dict)) and not value):
            raise ValueError("empty or missing required scientific result: " + key)
        fields[key] = value
    for path, target in meta.get("result_equals", {}).items():
        value = fields
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError("missing result target: " + path)
            value = value[key]
        if type(value) is not type(target) or value != target:
            raise ValueError(f"wrong scientific endpoint {path}: expected {target!r}, got {value!r}")
    return fields


def open_product(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("the rank result must be a regular file")
    return os.fdopen(fd, "rb")


def publish_access(path):
    """Only change the rank's own delivered file, never another linked inode."""
    from runqlib.shared_io import set_file_mode

    try:
        source = open_product(path)
    except FileNotFoundError:
        return
    with source:
        fd = source.fileno()
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise ValueError("the rank result must be a file created for this attempt")
        set_file_mode(fd, path.parent)


def read_fields(meta, path):
    if validate_contract(meta) == "execution":
        return {}
    try:
        with open_product(path) as source:
            product = json.load(source)
    except FileNotFoundError:
        product = None
    return accepted_fields(meta, product)


def check_execution(descriptor, fields, variant, generation, world):
    """Check all productive R5 intervals, including a resumed, evaluation-only endpoint."""
    grants = {v["id"]: v for v in descriptor["variants"]}
    granted = grants[variant]
    profile = json.loads(granted["env"]["TIDE_EXECUTION"])
    case = descriptor["metadata"]["r4"]["case"]
    usage = fields["resources"]
    trials = usage["row_trials"]
    intervals = usage["execution_segments"]

    def widths(p):
        return {p["rows"], max(1, p["rows"] // 2)} if p["compare"] else {p["rows"]}

    allowed_eval = {profile["eval"]}
    while min(allowed_eval) > 1:
        allowed_eval.add(min(allowed_eval) // 2)
    if (usage.get("execution_profile") != profile or usage.get("world") != world
            or world != granted["chips"] or usage["evaluation_rows"] not in allowed_eval
            or usage["microbatch_rows_per_rank"] not in widths(profile)
            or len(usage["ranks"]) != world or usage["update_tokens"] != case["update_tokens"]):
        raise ValueError("execution profile differs from grant")
    cursor = steps = previous = 0
    counts = dict.fromkeys(trials, 0)
    for segment in intervals:
        task, gen, name, rows = segment["key"]
        p = segment["profile"]
        info = trials[segment["trial"]]
        size = segment["tokens"]
        start = counts[segment["trial"]]
        end = start + segment["updates"]
        counts[segment["trial"]] = end
        if p["compare"]:
            for left, right, expected in ((0, 3, p["rows"]), (3, 6, p["rows"] // 2),
                                          (6, end, info["selected"])):
                if max(start, left) < min(end, right) and rows != expected:
                    raise ValueError("execution differs from microbatch trial")
        if (segment["start"] != cursor or size <= 0 or segment["updates"] * case["update_tokens"] != size
                or not math.isfinite(segment["seconds"]) or segment["seconds"] <= 0
                or info["world"] != segment["world"] or info["profile"] != p
                or not 1 <= segment["max_rows"] <= rows or rows not in widths(p)
                or not 0 <= segment["scaled_steps"] <= segment["updates"]
                or min(segment["divisor8"], segment["divisor16"]) < 0
                or segment["scaled_steps"] != segment["divisor8"] + segment["divisor16"]):
            raise ValueError("invalid physical training interval")
        if cursor < case["start_tokens"]:
            if cursor + size > case["start_tokens"] or task == descriptor["id"]:
                raise ValueError("execution segment crosses parent boundary")
        else:
            grant = grants.get(name)
            if (task != descriptor["id"] or not grant or not max(1, previous) <= gen <= generation
                    or segment["world"] != grant["chips"] or p != json.loads(grant["env"]["TIDE_EXECUTION"])
                    or (gen == generation and name != variant)):
                raise ValueError("execution segment outside task grant")
            previous = gen
        cursor += size
        steps += segment["updates"]
    for key, trial in trials.items():
        p = trial["profile"]
        samples = trial["samples"]
        n = min(counts[key], 6) if p["compare"] else 0
        if (len(samples) != n or any(not math.isfinite(x) or x <= 0 for x in samples)):
            raise ValueError("invalid microbatch sample history")
        selected = None if p["compare"] else p["rows"]
        if n == 6:
            faster = statistics.mean(samples[1:3]) > 1.05 * statistics.mean(samples[4:6])
            selected = p["rows"] if faster else p["rows"] // 2
        if trial["selected"] != selected:
            raise ValueError("wrong microbatch decision")
    if cursor != case["target_tokens"] or steps != fields["optimizer_steps"]:
        raise ValueError("incomplete execution history")
    if previous == generation and intervals[-1]["key"][-1] != usage["microbatch_rows_per_rank"]:
        raise ValueError("last training microbatch differs from receipt")
    return profile
