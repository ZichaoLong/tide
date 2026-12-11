#!/usr/bin/env python3
"""Prepare one cumulative offline policy for the frozen R4 batch."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilotlab.r4_campaign import MI, PRIORITY, digest, following, write
from remote_site.policy import matches_withdrawal, package_policy


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["priority", "withdraw", "defer", "resume", "extend"])
    p.add_argument(
        "--release", type=Path, required=True, help="directory containing base.json and research.json"
    )
    p.add_argument("--previous", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, help="site snapshot for precise members or extension parents")
    p.add_argument("--stage")
    p.add_argument("--model")
    p.add_argument("--line", choices=["formal", "development"])
    p.add_argument("--value", type=int)
    p.add_argument("--to-mi", type=int, choices=[192, 384])
    p.add_argument("--parent", action="append", default=[])
    a = p.parse_args()
    release = a.release
    plan = load(release / "research.json")
    base = load(release / "base.json")

    baseline = hashlib.sha256((release / "base.json").read_bytes()).hexdigest()
    if base["batch"] != plan["batch"]:
        p.error("research and base identities differ")
    if a.model and a.model not in plan["rows"]:
        p.error("unknown frozen model: " + a.model)
    if a.stage and a.stage not in PRIORITY:
        p.error("unknown R4 stage: " + a.stage)
    if a.parent and a.action in ("priority", "withdraw"):
        p.error("use --model/--stage/--line for a durable selector")
    where = {k: v for k, v in [("stage", a.stage), ("model_id", a.model), ("line", a.line)] if v}
    if not where and not a.parent:
        p.error("supply at least one selector or explicit parent")
    if a.output.exists():
        p.error("choose a new policy filename")
    if a.action == "priority":
        if a.value is None or not where:
            p.error("priority requires --value and a selector")
        changes = dict(prioritize_where=[dict(where=where, priority=a.value)])
    elif a.action == "withdraw":
        if not where:
            p.error("withdraw requires a selector")
        changes = dict(withdraw_where=[where])
    else:
        if not a.snapshot:
            p.error("supply --snapshot for named existing members")
        snap = load(a.snapshot)
        if (snap.get("schema"), snap.get("batch"), snap.get("baseline"), snap.get("site")) != (
            "tide.site.snapshot.v1",
            plan["batch"],
            baseline,
            "site",
        ) or snap.get("sha256") != digest({k: v for k, v in snap.items() if k != "sha256"}):
            p.error("snapshot identity or digest differs")
        matches = {
            k: m
            for k, m in snap["members"].items()
            if (not a.parent or k in a.parent)
            and (not where or matches_withdrawal({"metadata": {"r4": m["contract"]["r4"]}}, [where]))
        }
        if not matches or set(a.parent) - matches.keys():
            p.error("no matching member or missing explicit parent")
        if a.action == "extend":
            if not a.to_mi:
                p.error("supply --to-mi 192 or 384")
            allowed = {"continue128", "formal128"} if a.to_mi == 192 else {"extend192"}
            work = []
            for k, m in sorted(matches.items()):
                r = m["contract"]["r4"]
                if m["control"] == "withdrawn" or r["stage"] not in allowed:
                    p.error("invalid continuation parent " + k)
                parent = dict(id=k, metadata=dict(r4=r))
                extra = following(plan, parent, f"extend{a.to_mi}", target=a.to_mi * MI)
                confirm = following(plan, extra, "confirmation", target=a.to_mi * MI, confirm=True)
                work.extend(t for t in (extra, confirm) if t["id"] not in snap["members"])
            if not work:
                p.error("all selected extensions already exist")
            changes = dict(add=work)
        else:
            ids = [k for k, m in matches.items() if m["control"] != "withdrawn" and m["state"] != "accepted"]
            if not ids:
                p.error("no unfinished selected members")
            changes = {a.action: sorted(ids)}
    prev = load(a.previous) if a.previous else None
    package = package_policy(changes, batch=plan["batch"], baseline=baseline, site="site", previous=prev)
    write(a.output, package)
    print(f"{a.output}  {len(package['steps'])} cumulative revisions  {package['sha256'][:16]}")


if __name__ == "__main__":
    main()
