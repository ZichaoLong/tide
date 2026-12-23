"""Historical R3 ledger inspection. New jobs use the standalone runq distribution."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
import time

from .runq_devices import external, free_bytes
from .runq_place import Placement, estimated_spec, ram_available
from .runq_store import default_root, lookup, prefix, setting, unit


def dispatcher_unit(root):
    return prefix(root)+"-dispatcher.service"


def start(root, restart=False):
    raise RuntimeError("R3 dispatcher retired. Submit new work through standalone runq")


def rows_for_status(db, state=None):
    where = " WHERE state=?" if state else ""
    rows = db.execute("""SELECT j.id,job_key,target,manual,fill,j.state,backend,l.card,created AS submitted,
      assigned,started,first_step,finished,rc,j.reason,j.pid,generation FROM
      jobs j LEFT JOIN
      (SELECT id AS lease_id,card FROM leases) l ON l.lease_id=j.lease"""+where+" ORDER BY j.id",
      (state,) if state else ())
    return [dict(r) for r in rows]


def status_resources(db, root):
    samples = setting(db,"samples",[])
    with db:
        view = Placement(db,root,samples,ram_available(),time.time())
    by_backend = Counter((j["backend"],bool(j["manual"])) for j in view.active.values() if j["state"]=="running")
    workers = {b:{"auto":by_backend[b,False],"manual":by_backend[b,True]} for b in ("npu","cpu")}
    cards = []
    for number,lease in sorted(view.leases.items()):
        card = view.cards.get(str(number))
        jobs = view.by_card[lease["id"]]
        info = {k:lease[k] for k in ("id","card","role","state","reason")}
        info["running_workers"] = sum(j["state"]=="running" for j in jobs)
        if card:
            info.update(hbm_free_bytes=card["total"]-card["used"],hbm_after_reservations_bytes=free_bytes(card,jobs),
                        aicore_percent=card["core"],external_pids=[p["pid"] if p else None
                        for p in external(card,{j["unit"] for j in jobs})])
        cards.append(info)
    reasons = {row[0] or "awaiting placement":row[1] for row in db.execute(
        "SELECT reason,COUNT(*) FROM jobs WHERE state='queued' GROUP BY reason ORDER BY COUNT(*) DESC")}
    return dict(workers=workers,leases=cards,wait_reasons=reasons,
                reserved_host_bytes_by_owner={str(k):v for k,v in view.scoped.items() if v})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=default_root(),help="state directory (default RUNQ_HOME or account state)")
    sub = parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("status")
    p.add_argument("--state",choices=["queued","reserved","starting","running","completed","failed","cancelled"])
    p.add_argument("--json",action="store_true")
    p.add_argument("--jobs",action="store_true")
    p=sub.add_parser("show")
    p.add_argument("id")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    db = sqlite3.connect((root/"queue.sqlite3").as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        display(db, root, args)
    finally:
        db.close()


def display(db, root, args):
    if args.action == "show":
        row = lookup(db,args.id)
        for k in ("spec","command","grant","original"):
            row[k] = json.loads(row[k]) if row[k] else None
        effective = estimated_spec(row["spec"])
        row["placement_host_bytes"] = effective["ram"]
        row["prior_host_measurement"] = effective.get("prior_host_measurement")
        row["worker_unit"] = unit(root,"job",row["id"],row["generation"]) if row["generation"] else None
        row["events"] = [dict(r) for r in db.execute("SELECT at,event,detail FROM events WHERE job=? ORDER BY id",(row["id"],))]
        print(json.dumps(row,indent=2))
    else:
        rows = rows_for_status(db,args.state)
        info = dict(dispatcher="retired",limits=setting(db,"limits",{"cards":8,"cpu":40}),
                    counts=dict(Counter(r["state"] for r in rows)), measured_at=time.time(),
                    **status_resources(db,root),
                    sample_error=setting(db,"sample_error"), sample_at=(setting(db,"samples",[]) or [{}])[-1].get("at"))
        if args.json:
            print(json.dumps({**info,"jobs":rows},indent=2,ensure_ascii=False))
        else:
            print(f"dispatcher {info['dispatcher']}   auto targets {info['limits']['cards']} NPU / {info['limits']['cpu']} CPU")
            print("jobs", dict(Counter(r["state"] for r in rows)))
            for backend, counts in info["workers"].items():
                print(f"{backend.upper()} workers  {counts['auto']} automatic + {counts['manual']} manual")
            for lease in info["leases"]:
                free = lease.get("hbm_after_reservations_bytes")
                capacity = f", {free/2**30:.1f} GiB after reservations" if free is not None else ""
                print(f"NPU {lease['card']:2}   {lease['role']:6}  {lease['state']}   {lease['running_workers']} workers{capacity}")
            for reason,count in info["wait_reasons"].items():
                print(f"waiting  {count:4}   {reason}")
            if info["sample_error"]:
                print("NPU measurement:", info["sample_error"])
            if args.jobs or args.state:
                print("ID      STATE       PLACEMENT   KEY / WAIT")
                for row in rows:
                    place = "npu:"+str(row["card"]) if row["card"] is not None else row["backend"] or row["target"]
                    print(f"{row['id']:<7} {row['state']:11} {place:10}  {row['job_key']}  {row['reason'] or ''}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        sys.exit(str(error))
