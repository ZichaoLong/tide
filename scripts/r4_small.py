#!/usr/bin/env python3
"""从 R4 的原始累计快照生成独立分析小表。只读原件，无需仓库或挂载卷。"""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zlib


FIELD_BATCH = "tide-r4-f0589ec0de92"
CATALOG = "b45fcb6dcf15bc0df95aa07e5f9f0ddcec797a4efad4810250e9dc00f3a16de4"
CHUNK = 262144


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Reader:
    """Decode one task at a time, including on machines without ijson."""

    def __init__(self, stream):
        self.stream = stream
        self.decoder = json.JSONDecoder()
        self.buf = ""
        self.pos = 0

    def fill(self):
        tail = self.buf[self.pos:]
        chunk = self.stream.read(max(CHUNK, len(tail)))
        self.buf, self.pos = tail + chunk, 0
        return bool(chunk)

    def peek(self):
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos] in " \r\n\t":
                self.pos += 1
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.fill():
                return ""

    def take(self, token):
        check(self.peek() == token, "JSON 结构不完整，请使用原始快照")
        self.pos += 1

    def value(self):
        check(self.peek(), "快照尾部缺失")
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buf, self.pos)
            except json.JSONDecodeError:
                if self.fill():
                    continue
                raise
            # A number can end at a chunk boundary in the middle of its exponent.
            if (end == len(self.buf) or self.buf[end] in ".eE") and self.fill():
                continue
            self.pos = end
            return value

    def keys(self):
        self.take("{")
        if self.peek() != "}":
            while True:
                key = self.value()
                check(isinstance(key, str), "JSON 对象缺少键名")
                self.take(":")
                yield key
                if self.peek() == "}":
                    break
                self.take(",")
        self.take("}")


def load_snapshot(path):
    """Check the original canonical digest before discarding detailed batch histories."""
    body, packed, tasks = {}, {}, {}
    batches_bytes = 0
    with path.open("rb") as source:
        compressed = source.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8-sig") as src:
        reader = Reader(src)
        for key in reader.keys():
            check(key not in body, "快照顶层键重复")
            if key != "tasks":
                body[key] = reader.value()
                continue
            body[key] = tasks
            for name in reader.keys():
                check(name not in tasks, "存在重复任务")
                row = reader.value()
                packed[name] = zlib.compress(encode(row), 1)
                batches_bytes += len(encode(row.pop("batches", None)))
                tasks[name] = row
        check(not reader.peek(), "快照末尾存在多余内容")
    check(body.get("schema") == "tide.site.snapshot.v1", "需要 job.py snapshot 导出的原件")
    expected = body.pop("sha256", None)
    # Replicate results.seal without creating a second copy of the complete JSON.
    h = hashlib.sha256()
    total = 0

    def feed(b):
        nonlocal total
        h.update(b)
        total += len(b)

    feed(b"{")
    for i, key in enumerate(sorted(body)):
        feed((b"," if i else b"") + encode(key) + b":")
        if key != "tasks":
            feed(encode(body[key]))
            continue
        feed(b"{")
        for j, name in enumerate(sorted(packed)):
            feed((b"," if j else b"") + encode(name) + b":")
            feed(zlib.decompress(packed.pop(name)))
        feed(b"}")
    feed(b"}")
    check(h.hexdigest() == expected, "原快照校验未通过，请重新导出，勿编辑原件")
    return body, batches_bytes, total


def label(text):
    check(isinstance(text, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", text)
          and not re.search(r"[0-9a-fA-F]{10,}", text), "分类名中出现非预期字符或长标识")
    return text


def model_name(key, index):
    if key.startswith("control-transformer-"):
        return "Dense-" + str(index)
    if key.startswith("control-moe-"):
        return "MoE-" + str(index)
    return label(re.sub(r"-[a-f0-9]{10}$", "", key))


def numeric(value):
    if value is not None:
        check(type(value) in (float, int, bool) and math.isfinite(value), "数值列包含异常数据")
    return value


def numbers(row, *fields):
    return [numeric(row.get(x)) for x in fields]


def peak(resource, field):
    values = [numeric((rank.get("hbm") or {}).get(field)) for rank in resource["ranks"]]
    return None if not values or None in values else max(values)


def detail(row):
    """Keep statistical blocks and sampled architecture diagnostics, never raw metadata."""
    f = row["fields"]
    e, work = f["evaluation"], f["work"]
    groups = sorted(e["groups"], key=lambda g: g["group"])
    check([g["group"] for g in groups] == list(range(16))
          and sum(g["tokens"] for g in groups) == e["tokens"]
          and math.isclose(math.fsum(g["nll_sum"] for g in groups), e["nll_sum"], rel_tol=1e-8),
          "文档组数值与评估总量不同")
    blocks = [numbers(g, "tokens", "nll_sum") for g in groups]
    curve = [numbers(v, "end_token", "tokens", "mean") for v in row.get("nll") or []]
    router = [[int(layer), [numeric(x) for x in counts]]
              for layer, counts in sorted((work.get("router_counts") or {}).items())]
    edges = []
    for key, data in sorted((work.get("tide_edge_traffic") or {}).get("by_layer_and_distance", {}).items()):
        pair, bucket = key.split("/")
        src, dst = pair.split(">")
        edges.append([int(src), int(dst), label(bucket)] +
                     numbers(data, "edges", "mean_normalized_distance", "observed_slots",
                             "positive_messages", "received_mass"))
    counts = numbers(work.get("physical_forward_counts") or {}, "candidates", "candidate_slots",
                     "positive_messages", "full", "attention_visible_pairs")
    return [blocks, curve, router, edges, counts]


def compact(snap, tiny=False):
    check(snap["batch"] == FIELD_BATCH, "此工具仅用于本轮 R4")
    members, tasks = snap["members"], snap["tasks"]
    check({k for k, v in members.items() if v["state"] == "accepted"} == tasks.keys(),
          "原快照的已接受成员与结果不一致")
    meta = {k: m["contract"]["r4"] for k, m in members.items()}
    keys = sorted({m["model_id"] for m in meta.values() if m["stage"] == "exploration24"})
    check(hashlib.sha256("\n".join(keys).encode()).hexdigest() == CATALOG, "与冻结的模型清单不同")
    models = {k: i for i, k in enumerate(keys, 1)}
    # Model numbers are stable across snapshots. Task numbers only link rows within one file.
    ids = {k: i for i, k in enumerate(sorted(members), 1)}
    additions = {d["id"] for step in snap.get("policies", []) for d in step.get("add", [])}
    columns = ("task parent model stage line corpus seed lr batch_tokens start_tokens target_tokens "
               "split generation control added program ranks optimizer_steps segment_steps "
               "eval_tokens nll nll_sum N P A active_ratio activity_tokens train_s_total chip_s_total "
               "peak_reserved_MiB").split()
    output = dict(format="R4-tiny-v1" if tiny else "R4-small-v1",
                  revision=numeric(snap["plan"]["revision"]), sampled_at=numeric(snap["sampled_at"]),
                  final=bool(snap["final"]), columns=columns, results=[])
    if not tiny:
        columns += ("data_seed eval_seed sequence_length precision microbatch_rows warmup_tokens weight_decay "
                    "aux_weight eval_sample peak_allocated_MiB train_nll_sum_total metrics_partial "
                    "blocks train_curve routes traffic forward_counts").split()
        output.update(layout=dict(blocks=["tokens", "nll_sum"], train_curve=["end_token", "tokens", "mean_nll"],
                                  routes=["layer", "expert_counts"], traffic=["src", "dst", "distance_bin",
                                  "edges", "mean_distance", "slots", "positive", "mass"],
                                  forward_counts=["candidates", "candidate_slots", "positive_messages",
                                                  "full", "attention_visible_pairs"]),
                      pending_columns="task parent model stage line corpus seed lr batch_tokens start_tokens target_tokens split generation control added state".split(),
                      pending=[], groups=[])
    used, samples = {}, {}
    for key, tid in ids.items():
        m, r = members[key], meta[key]
        c = r["case"]
        model = models[r["model_id"]]
        parent = c.get("parent_task")
        check(c["id"] == key and c["model_id"] == r["model_id"], "任务与训练配方不匹配")
        base = [tid, ids[parent] if parent else None, model, label(r["stage"]), label(r["line"]),
                label(c["corpus"])] + numbers(c, "seed", "lr", "update_tokens", "start_tokens", "target_tokens")
        base += [label(c["evaluation_split"]), numeric(m["generation"]), label(m["control"]), int(key in additions)]
        if key not in tasks:
            if not tiny:
                output["pending"].append(base + [label(m["state"])])
            continue
        row = tasks[key]
        f = row["fields"]
        e, a, res = f["evaluation"], f["activity"], f["resources"]
        check((row["generation"], f["model_id"], f["seed"], f["tokens"], e["split"], res["update_tokens"]) ==
              (m["generation"], c["model_id"], c["seed"], c["target_tokens"], c["evaluation_split"], c["update_tokens"])
              and e["tokens"] > 0 and math.isclose(e["nll_sum"]/e["tokens"], e["nll"], rel_tol=1e-8),
              "接受结果与任务配方或评估总量不匹配")
        result = (base + numbers(row, "program_revision", "ranks") + numbers(f, "optimizer_steps", "segment_steps")
                  + numbers(e, "tokens", "nll", "nll_sum") + numbers(a, "whole_model_parameters",
                  "backbone_parameters", "active_backbone_parameters", "active_ratio", "measured_tokens")
                  + numbers(res, "train_seconds", "chip_seconds") + [peak(res, "reserved_mib")])
        if not tiny:
            # Equal integers denote equal evaluation samples within the current export.
            sample = (c["corpus"], e["split"], e["coverage_sha256"])
            number = samples.setdefault(sample, len(samples) + 1)
            result += numbers(c, "data_seed", "eval_seed", "sequence_length") + [label(c["precision"])]
            result += numbers(c, "microbatch_rows", "warmup_tokens", "weight_decay", "aux_weight")
            result += [number, peak(res, "allocated_mib"), numeric(res.get("train_nll_sum")), numeric(row.get("partial"))]
            result += detail(row)
        check(len(result) == len(columns), "列数不一致")
        output["results"].append(result)
        used[model] = True
    if not tiny:
        output["group_columns"] = ["name", "type", "status", "roles", "tasks", "missing_roles"]
        output["role_columns"] = ["role", "model", "lr"]
        for d in sorted(snap["decisions"].values(), key=lambda rec: rec["key"]):
            roles = [[label(v["role"]), models[v["model"]], numeric(v["lr"])] for v in d["members"]]
            output["groups"].append([label(d["key"]), label(d["kind"]), label(d["status"]), roles,
                                     [ids[k] for k in d["tasks"]],
                                     [label(x) for x in d["details"].get("missing_roles", [])]])
    families = {r["model_id"]: r["family"] for r in meta.values()}
    output["model_columns"] = ["model", "family", "name"]
    output["models"] = [[i, label(families[k]), model_name(k, i)]
                        for k, i in models.items() if not tiny or i in used]
    output["stages"] = {label(k): {label(s): numeric(v) for s, v in values.items()}
                        for k, values in snap["coverage"].items()}
    return output


def save(path, value):
    body = encode(value)
    # Exclusive creation protects the input and existing exports, even through symlinks.
    with path.open("xb") as dest:
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dest, compresslevel=8, mtime=0) as zipped:
                zipped.write(body)
            dest.flush()
            os.fsync(dest.fileno())
            with gzip.open(path, "rb") as check_file:
                check(check_file.read() == body, "小表回读失败")
        except BaseException:
            path.unlink()
            raise
    return len(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="原始 r4-01.json.gz 或解压后的 .json")
    parser.add_argument("--tiny", action="store_true", help="只保留结果主表、模型和阶段计数")
    parser.add_argument("--output", type=Path, help="另存到指定的新 .json.gz 文件")
    args = parser.parse_args()
    src = args.snapshot
    stem = re.sub(r"(?i)\.json(?:\.gz)?$", "", src.name)
    dest = args.output or src.with_name(stem + ("-tiny" if args.tiny else "-small") + ".json.gz")
    check(not dest.exists(), "输出已存在，未覆盖。可用 --output 另选文件名")
    check(dest.name.lower().endswith(".json.gz"), "输出文件名需以 .json.gz 结尾")
    print("正在读取快照并核验原摘要…", flush=True)
    data, bsize, size = load_snapshot(src)
    obj = compact(data, args.tiny)
    new = save(dest, obj)
    print("原快照内容约 %.1f MiB，窗口片段明细占 %.1f%%" % (size/1048576, bsize*100/size))
    print("已接受 %d 项，保留 %d 项。新文件解压后 %.1f KiB" %
          (len(data["tasks"]), len(obj["results"]), new/1024))
    print("带回 %s  (%.1f KiB)" % (dest, dest.stat().st_size/1024))
    print("请在站内保留原快照。小表仅用于分析，不能供 job.py import 或 extend 使用。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zlib.error, OverflowError) as exc:
        sys.exit("未完成精简，请核对输入原件和输出位置。%s" % exc)
