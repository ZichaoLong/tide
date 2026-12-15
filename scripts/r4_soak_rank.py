"""Deterministic CPU payload for the mounted-dispatch soak. Each rank saves real bytes."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time


def initial(task, rank):
    trajectory = task.replace("reference-", "interrupt-", 1) if task.startswith("reference-") else task
    return hashlib.sha256(f"{trajectory}/{rank}".encode()).digest()


def advance(value, step):
    return hashlib.sha256(value + step.to_bytes(4, "big")).digest()


def expected(task, rank, steps):
    value = initial(task, rank)
    for step in range(1, steps + 1):
        value = advance(value, step)
    return value.hex()


def train(steps, delay, size):
    from runqlib.container import read_json
    from runqlib.shared_io import atomic_json
    from runqlib.work_checkpoint_mail import save
    from runqlib.work_ledger import Journal

    task = os.environ["RUNQ_TASK"]
    rank, world, gen = (int(os.environ[k]) for k in ("RUNQ_RANK", "RUNQ_WORLD_SIZE", "RUNQ_GENERATION"))
    area = Path(os.environ["RUNQ_ATTEMPT_DIR"])
    j = Journal.for_rank(os.environ["RUNQ_WORKLOAD"], task)
    head = j.get(task)
    assert head["generation"] == gen
    resume = os.environ.get("RUNQ_RESUME_MANIFEST")
    start, value = 0, initial(task, rank)
    if resume:
        manifest = Path(resume)
        cp = read_json(manifest)
        rec = cp["ranks"][rank]
        data = (manifest.parent / rec["sha256"]).read_bytes()
        start, value = struct.unpack(">I32s", data[:36])
        if (hashlib.sha256(data).hexdigest() != rec["sha256"] or start != cp["step"]
                or rec["rank"] != rank or rec["bytes"] != len(data) or len(data) != size):
            raise ValueError("invalid restored shard")
    atomic_json(area / f"payload-{rank}.json", dict(start=start, pid=os.getpid(), owner=head["owner"], at=time.time()))

    def save_step(step, value):
        def upload(out):
            header = struct.pack(">I32s", step, value)
            out.write(header)
            block = value * 256
            left = size - len(header)
            while left:
                chunk = block[:min(left, len(block))]
                out.write(chunk)
                left -= len(chunk)
                if task == "interrupt-upload" and gen == 1 and rank == 0 and step == 4 and left == size - 36 - len(block):
                    out.flush()
                    atomic_json(area / "partial-upload.json", dict(step=step, bytes=out.tell()))
                    time.sleep(360)
            # A cluster-wide slow window affects simultaneous independent uploads.
            time.sleep(.65 if int(time.monotonic()) % 90 < 15 else .04)
        save(j, head, rank, world, step, writer=upload, pin=False, yield_back=False)

    # The R4 trainer republishes the endpoint in its own generation when only evaluation remained.
    if start == steps:
        save_step(steps, value)
    for step in range(start + 1, steps + 1):
        time.sleep(delay)
        value = advance(value, step)
        if task == "interrupt-compute" and gen == 1 and step == 3:
            atomic_json(area / f"computing-{rank}.json", dict(step=step))
            time.sleep(360)
        if step in {2, 4, steps}:
            save_step(step, value)
    atomic_json(area / f"result-{rank}.json", dict(step=steps, value=value.hex(), resumed=start, generation=gen))


if __name__ == "__main__":
    train(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]))
