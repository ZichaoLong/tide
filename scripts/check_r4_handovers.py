#!/usr/bin/env python3
"""Replay one decision trace against two independently frozen runq runtimes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile


def run(program, base):
    sys.path.insert(0, str(program.resolve()) + "/payload/runq")
    from runqlib import decision
    from runqlib.work_ledger import Journal
    from runqlib.work_checkpoint_group import save_group
    from runqlib.work_checkpoint_mail import service
    from runqlib.work_node import job_key
    from runqlib.work_controller import Controller
    from runqlib.simulation import build_node

    with zipfile.ZipFile(program) as z:
        revision = json.loads(z.read("site-release.json"))["revision"]
    with zipfile.ZipFile(base) as z:
        raw = json.loads(z.read("payload/workload.json"))
    low, high = [next(t for t in raw["tasks"] if t["id"].startswith(stage + "-"))
                 for stage in ("exploration24", "tune4")]
    a, b = high["id"], low["id"]

    def trial(width, delay, *, stale=False):
        # Isolate a legal single-width option of each actual R4 task, with all prerequisites met.
        tasks = [dict(t, after=[], variants=[dict(v, restore_from=[v["id"]]) for v in t["variants"] if v["chips"] == width])
                 for t in (high, low)]
        with tempfile.TemporaryDirectory() as tmp:
            j = Journal(tmp, dict(raw, tasks=tasks))
            clock = [0]
            node = build_node(dict(id="host", chips=[64000]*width, threads=32, ram_mib=256000,
                                   start_fence=True, accounted={}, drain=False, confirmed=True))
            ctl = Controller(j, None, None, dict(id="host"), clock=lambda: clock[0])
            try:
                with j.scheduling_turn():
                    v = j.config["tasks"][b]["variants"][0]
                    part, _ = decision.parts(v, [node])
                    assert j.start_group(j.claim(j.get(b), "host", dict(variant=v["id"], parts=part, start_fence=True)))
                    prior = j.get(b)
                    busy = decision.allocation([node], part, -1)[0]
                    busy["accounted"] = {b: 1}
                    for chip in busy["chips"]:
                        chip["jobs"] = [job_key(j, prior, 0)]
                    ctl.schedule(busy, {"host": busy})
                    req = j.get(a)
                    assert req["state"] == "handover" and req["decision"]["recall"] == "priority"
                    ctl.handover(req, busy)
                    marker = j.attempt(prior) / "yield.json"
                    assert marker.is_file()
                    if stale:
                        clock[0] = delay
                        ctl.handover(req, busy)
                        assert j.get(a)["state"] == "pending" and j.get(b)["state"] == "running"
                        return marker.exists()
                with ThreadPoolExecutor(width) as pool:
                    votes = [pool.submit(save_group, Journal.for_rank(tmp, b), prior, n, width,
                                         37, None, lambda out: out.write(b"synthetic checkpoint"),
                                         pin=False, yield_back=True, local_slots=None) for n in range(width)]
                    until = time.monotonic()+15
                    while not all(x.done() for x in votes) and time.monotonic() < until:
                        service(j, quantum=1)
                        time.sleep(.005)
                    if not all(x.done() for x in votes):
                        (j.attempt(prior) / "abort.json").write_text("{}")
                        raise TimeoutError("checkpoint vote")
                    assert all(x.result()["yielded"] for x in votes)
                ctl.released(prior, 0, "cooperative_yield")
                with j.scheduling_turn():
                    closed = ctl.complete(prior, [], {})
                    assert closed["state"] == "pending" and closed["checkpoint"]["step"] == 37
                    clock[0] = delay
                    result = ctl.handover(req, node)
                    if result["state"] == "claimed":
                        assert j.start_group(result)
                        assert j.get(a)["generation"] == req["generation"]
                        assert j.get(b)["state"] == "pending"
                        return "started"
                    assert result["reason"] == "handover_timeout"
                    ctl.schedule(node, {"host": node})
                    assert j.get(b)["state"] == "claimed"
                    return "timeout"
            finally:
                ctl.verifier.shutdown()
                ctl.terminator.shutdown()

    delays = (30, 180, 185, 186, 300, 600, 1200, 3600)
    by_width = {w: [trial(w, t) for t in delays] for w in (1, 2, 4, 8)}
    return dict(revision=revision, delays=delays, by_width=by_width,
                started=sum(v.count("started") for v in by_width.values()),
                stale_marker_after_timeout=trial(1, 3600, stale=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("programs", nargs="+", type=Path)
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        print(json.dumps(run(args.programs[0], args.base)))
    else:
        for program in args.programs:
            result = json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--child", args.base, program]))
            print(json.dumps(result), flush=True)
            if result["revision"] >= 9:
                assert result["started"] == 32 and not result["stale_marker_after_timeout"]
