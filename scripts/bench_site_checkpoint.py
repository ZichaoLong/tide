#!/usr/bin/env python3
"""Measure the native CPU shard, the complete runq group and pinned cross-generation recovery."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
from unittest.mock import patch


def process_io():
    fields = dict(line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
    return int(fields["rchar"]), int(fields["wchar"])


def measure(action, io=None):
    before = process_io() if io is not None else None
    start = time.monotonic()
    value = action()
    elapsed = time.monotonic() - start
    if io is not None:
        after = process_io()
        io["read"] += after[0] - before[0]
        io["written"] += after[1] - before[1]
    return value, elapsed


def run(root, mib, cli):
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "scripts/remote_site"), str(cli.parent)]
    from pilotlab import worker3
    from pilotlab.worker import atomic_torch_save, digest_tree
    from runqlib.work_ledger import Journal, latest_checkpoint
    from site_metrics import publish_native, restore_native, write

    torch.set_num_threads(1)
    weights = torch.zeros(mib * 1024**2 // 4, dtype=torch.float32)
    spec = dict(schema="runq.workload.v1", id="checkpoint-measure", tasks=[
        dict(id="item", restart="checkpoint", checkpoint_keep=2,
             variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=256, argv=["true"])])
    ])
    journal = Journal(root, spec)
    grant = dict(variant="cpu", parts=[dict(node="one")])
    times = {key: [] for key in ("native_write", "native_verify", "complete_group")}
    io = {key: dict(read=0, written=0) for key in (*times, "restore", "verify_pin")}
    shard_writes = 0
    checkpoints = []
    recovery_seconds = 0.
    for g in (1, 2):
        claim = journal.claim(journal.get("item"), "one", grant)
        if not journal.start_group(claim):
            raise RuntimeError("no valid claim")
        area = journal.attempt(claim)
        native = area / "native"
        native.mkdir(parents=True)
        env = dict(RUNQ_CLI=str(cli), RUNQ_TASK="item", RUNQ_VARIANT="cpu", RUNQ_WORKLOAD=str(root),
                   RUNQ_RANK="0", RUNQ_WORLD_SIZE="1", RUNQ_ATTEMPT_DIR=str(area), RUNQ_GENERATION=str(g),
                   RUNQ_RESUME_MANIFEST=(claim.get("checkpoint") or {}).get("manifest",""))
        with patch.dict(os.environ, env):
            if g == 2:
                def restore():
                    restore_native(native, "measurement", "item")
                    part = json.loads((native/"resume.json").read_bytes())["ranks"][0]
                    loaded = worker3._read_checkpoint(Path(part["path"]), part["sha256"])
                    if loaded["steps"] != 3 or loaded["model"]["weights"][0].item() != 3:
                        raise ValueError("restored different weights")
                _, recovery_seconds = measure(restore, io["restore"])
            old_shard = None
            for number in range(1,4):
                step = (g-1)*3 + number
                weights[0] = step
                value = dict(schema=worker3.SCHEMA, model={"weights":weights}, optimizer={},
                             private_state=None, stream={}, rng={}, tokens=step, steps=step)
                value["state_sha256"] = digest_tree(worker3._state(value))
                shard = native/f"step-{step}.pt"
                _, wall = measure(lambda: atomic_torch_save(shard,value), io["native_write"])
                shard_writes += shard.stat().st_size
                times["native_write"].append(wall)
                def verify():
                    digest = worker3.sha256(shard)
                    loaded = worker3._read_checkpoint(shard, digest)
                    if loaded["state_sha256"] != value["state_sha256"]:
                        raise ValueError("native readback differs")
                    return digest
                digest, wall = measure(verify, io["native_verify"])
                times["native_verify"].append(wall)
                write(native/"resume.json",dict(plan="measurement",case="item",tokens=step,
                      ranks=[dict(path=str(shard),generation=g,sha256=digest)]))
                if old_shard:
                    old_shard.unlink()
                old_shard = shard
                _, wall = measure(lambda: publish_native(native/"resume.json",shard,step,0), io["complete_group"])
                times["complete_group"].append(wall)
                group = json.loads((area/"checkpoints"/str(step)/"complete.json").read_bytes())
                shard_writes += group["ranks"][0]["bytes"]
            point, verify_seconds = measure(lambda: latest_checkpoint(area, protect=True), io["verify_pin"])
            if not point or point["step"] != g*3:
                raise ValueError("did not pin latest complete group")
            groups = sorted(p for p in (area/"checkpoints").iterdir() if (p/"complete.json").is_file())
            if len(groups) != 2 or not (Path(point["manifest"]).with_name("pin.json")).is_file():
                raise ValueError("rolling retention or pin missing")
            files = [p for p in root.rglob("*") if p.is_file()]
            shards = [p for p in files if p.suffix==".pt" or len(p.name)==64 and p.parent.name.isdigit()]
            checkpoints.append(dict(generation=g, selected_step=point["step"], groups=len(groups),
                                    retained_shards=len(shards), retained_shard_bytes=sum(p.stat().st_size for p in shards),
                                    all_file_bytes=sum(p.stat().st_size for p in files), verify_pin_seconds=verify_seconds))
            journal.transition(journal.get("item"), "pending" if g==1 else "accepted", checkpoint=point)
    return dict(cpu_tensor_mib=mib, saves=6, shard_bytes=old_shard.stat().st_size,
                total_binary_writes_bytes=shard_writes,
                logical_process_io_bytes=io,
                median_seconds={k:round(statistics.median(v),6) for k,v in times.items()},
                generations=checkpoints, restore_seconds=round(recovery_seconds,6),
                notes="one CPU rank, cached local filesystem, ordinary native readback and runq subprocess, two retained groups per attempt")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib",type=int,default=16)
    p.add_argument("--directory",type=Path,help="parent for a temporary measurement directory")
    p.add_argument("--runq",type=Path,default=shutil.which("runq"))
    a=p.parse_args()
    if a.mib < 1:
        p.error("--mib must be positive")
    with tempfile.TemporaryDirectory(dir=a.directory) as tmp:
        print(json.dumps(run(Path(tmp),a.mib,Path(a.runq).resolve()),indent=2))
