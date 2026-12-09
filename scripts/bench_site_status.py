#!/usr/bin/env python3
"""Measure mounted file accesses through the shipped CLI, using a local POSIX fixture."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def fixture(directory, distribution):
    packages = list(distribution.glob("site-update-*.pyz"))
    latest = max(packages, key=lambda p: int(p.stem.split("-")[-1]))
    subprocess.run(
        [
            sys.executable,
            latest,
            "--root",
            directory,
            "--base",
            distribution / "site-base.zip",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    sys.path.insert(0, str(directory / "current/runq"))
    from runqlib.container import atomic_json
    from runqlib.work_ledger import Journal, initial
    from runqlib.work_view import heartbeat

    state = directory / "state"
    cpu = dict(id="cpu", backend="cpu", threads=1, ram_mib=1, argv=["true"])
    keys = [f"model-{i:03d}" for i in range(466)]
    j = Journal(
        state,
        dict(
            schema="runq.workload.v1",
            id="query-466",
            tasks=[dict(id=k, variants=[cpu]) for k in keys],
        ),
    )
    for i, k in enumerate(keys):
        owner = f"worker-{i % 64}"
        h = initial(k)
        # Multiple fenced generations, as after a restart. No simulated transition
        # bypasses the normal journal/index publication path.
        for gen in (1, 2):
            h = j.claim(h, owner, dict(variant="cpu", parts=[], start_fence=True))
            if gen == 1:
                h = j.transition(h, "pending", reason="lost")
        if i % 10:
            j.start_group(h)
            if i >= 24:
                j.transition(j.get(k), "accepted")
            else:
                atomic_json(
                    j.attempt(h) / "application-r0.json",
                    dict(phase="started", revision=1),
                )
                atomic_json(
                    j.attempt(h) / "progress-r0.json", dict(step=120, tokens=61440)
                )
        elif i >= 24:
            j.transition(h, "blocked", reason="fixture failure")
    for i in range(64):
        key = f"worker-{i}"
        rec = dict(
            id=key,
            at=time.time(),
            seq=3,
            lease_seconds=3600,
            chips=[dict(observed=True, peers=0) for _ in range((4, 8)[i % 2])],
        )
        atomic_json(state / "nodes" / (key + ".json"), rec)
        heartbeat(state, rec, lease=3600)
    return state


def trace(command, directory, tracefile):
    subprocess.run(
        [
            "strace",
            "-qq",
            "-f",
            "-yy",
            "-e",
            "trace=%file,read,getdents64",
            "-o",
            str(tracefile),
            *command,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        cwd="/tmp",
    )
    count = Counter()
    for line in tracefile.read_text().splitlines():
        # Include source, bootstrap, selected package, missing files and data.
        if str(directory) + "/" not in line and str(directory) + '"' not in line:
            continue
        match = re.match(r"^\d+\s+(\w+)\(", line)
        if not match:
            continue
        op = match[1]
        if op == "read":
            tail = re.search(r" = (\d+)$", line)
            if tail:
                count["bytes"] += int(tail[1])
            continue
        count["all_metadata"] += 1
        if (
            str(directory / "state") + "/" in line
            or str(directory / "locations.json") in line
        ):
            count["mutable_metadata"] += 1
            if op == "openat":
                count["state_file_opens"] += 1
    return dict(count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("distribution", type=Path)
    p.add_argument("--repeats", type=int, default=20)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "mount"
        fixture(root, a.distribution.resolve())
        result = {}
        for name, args in [("overview", ["status"]), ("task", ["task", "model-001"]),
                           ("running", ["running"]), ("errors", ["errors"])]:
            cmd = [sys.executable, str(root / "job.py"), *args, "--json"]
            readings = []
            counts = trace(cmd, root, base / "trace")
            for _ in range(a.repeats):
                start = time.perf_counter()
                run = subprocess.run(cmd, capture_output=True, check=True)
                readings.append(time.perf_counter() - start)
            sample = json.loads(run.stdout)
            if name == "overview":
                assert (
                    sample["total"] == 466
                    and sample["recent_nodes"] == 64
                    and sample["visible_chips"] == 384
                )
            elif name == "task":
                assert (
                    sample["generation"] == 2 and sample["progress"]["tokens"] == 61440
                )
            else:
                assert len(sample) == 24
            p95 = sorted(readings)[math.ceil(0.95 * len(readings)) - 1]
            # Upper metadata estimates, not actual network timings. Cold charges every
            # traced call; warm caches immutable code and charges all mutable metadata.
            result[name] = dict(
                counts,
                rows=sample["total"] if name == "overview" else len(sample) if isinstance(sample, list) else 1,
                local_p95_s=round(p95, 4),
                metadata_model={
                    label: {
                        str(ms): round(p95 + counts[field] * ms / 1000, 4)
                        for ms in (0.3, 10)
                    }
                    for label, field in [
                        ("cold", "all_metadata"),
                        ("warm", "mutable_metadata"),
                    ]
                },
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
