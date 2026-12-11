#!/usr/bin/env python3
"""Estimate covered remaining R4 work from one cumulative snapshot at selectable site widths."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def estimate(snapshot, cards, widths):
    body = {k: v for k, v in snapshot.items() if k != "sha256"}
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if snapshot.get("schema") != "tide.site.snapshot.v1" or digest != snapshot.get("sha256"):
        raise ValueError("snapshot identity or digest differs")
    if cards < 1 or any(w < 1 for w in widths):
        raise ValueError("card counts must be positive")
    members = snapshot["members"]
    accepted = snapshot["tasks"]
    records = defaultdict(list)

    def shape(c):
        return (
            c["model_id"],
            c["corpus"],
            c["update_tokens"],
            c["microbatch_rows"],
            c["sequence_length"],
            c["precision"],
        )

    for key, r in accepted.items():
        c = members[key]["contract"]["r4"]["case"]
        usage = r["fields"]["resources"]
        world = r["ranks"]
        prev = c["parent_task"]
        n = c["target_tokens"] - c["start_tokens"]
        if r["generation"] != 1 or usage["backend"] != "npu" or (prev and prev not in accepted):
            continue
        if usage.get("microbatch_rows_per_rank", c["microbatch_rows"]) != c["microbatch_rows"]:
            continue
        prefix = accepted[prev]["fields"]["resources"] if prev else {}
        train = usage["train_seconds"] - prefix.get("train_seconds", 0)
        evaluate = max((v.get("eval_seconds") or 0 for v in usage["ranks"]), default=0)
        if train < 0 or evaluate <= 0 or n and train <= 0:
            continue
        fixed = max(0, (r["wall_seconds"] or 0) - train - evaluate)
        records[shape(c), world, c["mode"]].append(
            (train / n if n else 0, evaluate / c["evaluation_tokens"], fixed)
        )
    known = {}
    missing = []
    by_reason = Counter()
    hours = []
    for k, m in members.items():
        if m["state"] == "accepted" or m["control"] == "withdrawn":
            continue
        c = m["contract"]["r4"]["case"]
        means = []
        n = c["target_tokens"] - c["start_tokens"]
        for w in widths:
            if w > cards or w not in m["contract"]["variants"].values():
                continue
            v = records.get((shape(c), w, c["mode"]))
            if v:
                seconds = median(x * n + y * c["evaluation_tokens"] + fixed for x, y, fixed in v)
                means.append((seconds, w))
        if means:
            known[k] = min(x for x, _ in means)
            hours.append(min(x * w for x, w in means) / 3600)
        else:
            missing.append(k)
        by_reason[m["state"] if m["control"] == "active" else m["control"]] += 1

    def chain(k):
        # Compute the known part of the accepted-parent trajectory. Selection decisions may add future branches.
        cost = 0
        seen = set()
        while k and k in members and k not in seen:
            seen.add(k)
            cost += known.get(k, 0)
            k = members[k]["contract"]["r4"]["case"].get("parent_task")
        return cost

    tail = max((chain(k) for k in known), default=0) / 3600
    return dict(
        batch=snapshot["batch"],
        plan_revision=snapshot["plan"]["revision"],
        cards=cards,
        widths=widths,
        unfinished=sum(by_reason.values()),
        states=dict(by_reason),
        covered=len(known),
        missing=len(missing),
        known_card_hours=sum(hours),
        known_longest_parent_chain_hours=tail,
        idealized_covered_hours=max(tail, sum(hours) / cards),
        missing_examples=missing[:8],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--cards", type=int, required=True)
    p.add_argument("--widths", default="1,2,4,8", help="实际作业内可用的 rank 数，逗号分隔")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    with gzip.open(a.snapshot, "rt") if a.snapshot.suffix == ".gz" else a.snapshot.open() as f:
        s = json.load(f)
    r = estimate(s, a.cards, sorted(set(int(w) for w in a.widths.split(","))))
    if a.json:
        print(json.dumps(r, ensure_ascii=False))
        return
    print(
        f"修订 {r['plan_revision']}　未完成 {r['unfinished']}　有同模型/并行宽度读数 {r['covered']}　缺测 {r['missing']}"
    )
    if r["covered"]:
        print(
            f"有读数部分约 {r['known_card_hours']:.1f} 卡时，最长已知父链 {r['known_longest_parent_chain_hours']:.1f} 小时；按 {a.cards} 张持续可用卡，理想排布约 {r['idealized_covered_hours']:.1f} 小时。"
        )
    print(
        "已开工段按整个段估量。滚动未发布成员、未测宽度、抢占和排队另计。卡型混合时读数反映已接受样本的组合。"
    )


if __name__ == "__main__":
    main()
