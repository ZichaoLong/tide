#!/usr/bin/env python3
"""Read a local R4 soak without importing its runtime. Compare the same wall-clock window."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def distribution(values):
    if not values:
        return None
    seq = sorted(values)
    return dict(n=len(seq), median=round(median(seq), 4), p95=round(seq[math.ceil(.95*len(seq))-1], 4),
                maximum=round(seq[-1], 4), mean=round(sum(seq)/len(seq), 4))


def plan(state):
    rows = read(state/"workload.json")["tasks"]
    head = read(state/"plan/head.json")["head"]
    while head:
        delta = read(state/"plan/revisions"/(head+".json"))
        rows.extend(delta["changes"].get("add", []))
        head = delta["previous"]
    # The rank executable, paths and save protocol change between versions.
    # Width, step count, compute delay and bytes/rank determine the simulated work.
    return {t["id"]: (v["chips"], int(v["argv"][-3]), float(v["argv"][-2]), int(v["argv"][-1]))
            for t in rows for v in t["variants"]}


def capacity(events, duration, *, relay=False):
    """Count only bulk hosts, excluding dedicated fault and relay hosts."""
    hosts = {}
    killed = {}
    for event in events:
        if event["event"] == "allocate" and event["slot"] >= (4 if relay else 3):
            hosts[event["allocation"]] = (event["elapsed_s"], (1, 2, 4, 8)[event["slot"] % 4])
        elif event["event"] == "hard_preempt" and event["why"] == "fleet":
            killed[event["allocation"]] = event["elapsed_s"]
    return sum(max(0, min(duration, killed.get(k, duration))-start)*width
               for k, (start, width) in hosts.items()), killed


def report(root):
    cfg = read(root/"config.json")
    obs = read(root/"observer.json")
    state = root/"state"
    events = [json.loads(line) for line in (root/"timeline.jsonl").read_text().splitlines()]
    window = min(cfg["seconds"], obs["elapsed_s"])
    # Both versions write config just before starting the monotonic timer.
    origin = (root/"config.json").stat().st_mtime
    samples = [e for e in events if e["event"] == "sample" and e["elapsed_s"] <= window]
    relay = cfg["revision"] >= 9 and cfg["seconds"] >= 3600 and cfg["floor"] >= 5
    available, killed = capacity(events, window, relay=relay)
    specs = plan(state)
    history = defaultdict(list)
    for path in (state/"transitions").iterdir():
        name, _, revision = path.name.partition(".")
        if len(name) == 64 and revision.isdecimal():
            row = read(path)
            history[row["task"]].append(row)

    accepted = Counter()
    losses = Counter()
    calls, estimated, recovery = [], [], []
    occupied = elapsed = compute = nominal = 0.
    for task, records in history.items():
        if not task.startswith("bulk-"):
            continue
        width, steps, delay, _ = specs[task]
        records.sort(key=lambda r:r["revision"])
        folder = state/"attempts"/sha256(task.encode()).hexdigest()
        for i, row in enumerate(records):
            number = int(row["parts"][0]["labels"]["allocation"]) if row.get("parts") else None
            if row["state"] == "pending" and row.get("reason") == "lost_participant" and number in killed:
                losses["returned"] += 1
                step = (row.get("checkpoint") or {}).get("step", 0)
                losses["with_checkpoint"] += int(bool(step))
                next_run = next((r for r in records[i+1:] if r["state"] == "running"
                                 and r["generation"] > row["generation"]), None)
                if next_run and next_run["owner"] != row["owner"]:
                    losses["relaunched"] += 1
                    if step:
                        area = folder/str(next_run["generation"])
                        losses["restored_all_ranks"] += int(all(
                            (area/f"payload-{n}.json").exists() and read(area/f"payload-{n}.json")["start"] == step
                            for n in range(width)))
                if records[-1]["state"] == "accepted":
                    losses["accepted"] += 1
                    recovery.append(records[-1]["at"]-row["at"])
            if row["state"] != "running":
                continue
            area = folder/str(row["generation"])
            end = min(window, killed.get(number, window))
            final = records[-1]
            accepted_in_window = (final["state"] == "accepted" and final["generation"] == row["generation"]
                                  and final["at"] <= origin+window)
            if accepted_in_window:
                accepted[width] += 1
                nominal += width*steps*delay
            for rank in range(width):
                begin, result = area/f"payload-{rank}.json", area/f"result-{rank}.json"
                if not begin.exists():
                    if accepted_in_window:
                        raise ValueError(f"{task} accepted without a rank start")
                    continue
                start = read(begin)["at"]
                finish = result.stat().st_mtime if result.exists() else origin+end
                occupied += max(0., min(finish, origin+end)-start)
                if not accepted_in_window:
                    continue
                out = read(result)
                seconds = finish - start
                simulated = (steps-out["resumed"])*delay
                count = sum(s > out["resumed"] for s in (2, 4, steps)) or 1
                # 006 has no direct timer. This proxy includes wakeup jitter and result metadata.
                estimated.append(max(0., seconds-simulated)/count)
                elapsed += seconds
                compute += simulated
                calls.extend(save["seconds"] for save in out.get("group_saves", []))
    result = read(root/"result.json") if (root/"result.json").exists() else {}
    summary = dict(revision=cfg["revision"], status=result.get("status", "running"), window_s=window,
                   published=obs["total"], final_accepted=result.get("accepted_once"),
                   final_elapsed_s=result.get("elapsed_s"), bulk_accepted_in_window=sum(accepted.values()),
                   bulk_widths=dict(accepted), bulk_nominal_rank_seconds=round(nominal, 2),
                   available_bulk_slot_s=round(available, 2), payload_slot_s=round(occupied, 2),
                   outside_payload_pct=round(100*(1-occupied/available), 3) if available else None,
                   accepted_noncompute_pct=round(100*(1-compute/elapsed), 3) if elapsed else None,
                   estimated_mean_overhead_s_per_rank_save=distribution(estimated),
                   measured_group_save_s=distribution(calls),
                   measured_group_save_pct=round(100*sum(calls)/elapsed, 3) if calls and elapsed else None,
                   max_dispatch_wait_s=obs["dispatch_wait_max_s"], max_claim_to_payload_s=obs["claim_to_payload_max_s"],
                   samples=len(samples), sampled_max_permits=max((r["permits"] for r in samples), default=0),
                   sampled_writer_rss_kib=distribution([s["writer_rss_kib"] for s in samples if "writer_rss_kib" in s]),
                   sampled_io_pending=distribution([s["coord"]["io_pending"] for s in samples if s["coord"]["io_pending"] is not None]),
                   losses=dict(losses), returned_to_accept_s=distribution(recovery))
    return summary, specs, cfg


def compare(current, baseline):
    new, a, cfg = report(current)
    old, b, prev = report(baseline)
    if any(cfg[k] != prev[k] for k in ("seed", "seconds", "floor", "peak", "burst")):
        raise ValueError("load shape differs")
    common = a.keys() & b.keys()
    if len(common) != min(len(a), len(b)) or any(a[k] != b[k] for k in common):
        raise ValueError("tasks do not share the same workload prefix")
    return dict(baseline=old, current=new, common_tasks=len(common),
                both_passed=all(r["status"] == "passed" for r in (old, new)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fleet", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.fleet, args.baseline) if args.baseline else report(args.fleet)[0], indent=2))
