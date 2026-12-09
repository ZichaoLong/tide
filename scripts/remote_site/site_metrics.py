"""Small training summaries. Call record() on already available scalars and save at a checkpoint."""

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(
                value, f, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Training:
    """One rank's non-overlapping accepted segment; step/token are global trajectory coordinates."""

    def __init__(self, total_tokens, windows=16):
        self.area = Path(os.environ["RUNQ_ATTEMPT_DIR"])
        self.rank = int(os.environ["RUNQ_RANK"])
        self.width = max(1, (int(total_tokens) + windows - 1) // windows)
        self.windows = windows
        self.bins = {}
        self.spikes = []
        self.batches = []
        self.selection = []
        self.steps = 0
        self.last = 0
        self.seconds = 0.0
        self.scope = None
        self.progress_at = 0.0
        self.limit = int(os.environ.get("TIDE_SITE_DIAGNOSTIC_STEPS", "0"))

    def record(
        self,
        *,
        step,
        end_token,
        tokens,
        nll,
        batch,
        seconds,
        scope="rank",
        context=None,
    ):
        if not math.isfinite(nll):
            raise FloatingPointError(
                f"nonfinite loss step={step} tokens={end_token} context={context}"
            )
        if (
            scope not in ("rank", "global")
            or (self.scope and self.scope != scope)
            or not math.isfinite(nll)
            or not math.isfinite(seconds)
            or seconds < 0
            or tokens <= 0
            or batch <= 0
            or (self.steps and step != self.last + 1)
            or step <= self.last
        ):
            raise ValueError("invalid training sample")
        self.scope = scope
        self.last = step
        self.steps += 1
        self.seconds += seconds
        index = min(self.windows - 1, max(0, (end_token - 1) // self.width))
        bucket = self.bins.setdefault(index, [0, 0.0])
        bucket[0] += tokens
        bucket[1] += float(nll) * tokens
        if not self.batches or self.batches[-1]["batch"] != batch:
            self.batches.append(dict(first=step, last=step, batch=batch))
        self.batches[-1]["last"] = step
        self.spikes.append(
            dict(
                nll=float(nll),
                step=step,
                rank=self.rank,
                context=str(context or "")[:72],
                scope=scope,
            )
        )
        self.spikes = sorted(self.spikes, key=lambda r: -r["nll"])[:4]
        if self.rank == 0 and time.monotonic() - self.progress_at >= 30:
            write(
                self.area / "progress-r0.json",
                dict(step=step, tokens=end_token, at=time.time()),
            )
            self.progress_at = time.monotonic()
        if self.limit and self.steps >= self.limit:
            self.save()
            raise RuntimeError(
                f"diagnostic step budget {self.limit} reached; last_step={step} nll={nll}"
            )

    def evaluated(self, step, tokens, nll, split="selection"):
        if split == "selection" and math.isfinite(nll) and tokens > 0:
            self.selection.append(dict(step=step, tokens=tokens, nll=nll, split=split))
            self.selection = self.selection[-32:]

    def save(self, step=None):
        data = dict(
            rank=self.rank,
            scope=self.scope,
            window_tokens=self.width,
            bins=self.bins,
            spikes=self.spikes,
            batches=self.batches,
            steps=self.steps,
            seconds=self.seconds,
            selection=self.selection,
            last_step=self.last,
        )
        name = "final" if step is None else str(int(step))
        write(self.area / "metrics" / f"{name}-r{self.rank}.json", data)


def publish_native(resume_file, state_file, step, rank):
    """Persist native metadata before allowing the group of binary shards to commit."""
    area = Path(os.environ["RUNQ_ATTEMPT_DIR"])
    if rank == 0:
        write(
            area / "metrics" / f"native-{step}.json",
            json.loads(resume_file.read_bytes()),
        )
    # Other ranks can publish before rank zero. Their group cannot complete until
    # rank zero has published the metadata above and its own binary state file.
    subprocess.run(
        [os.environ["RUNQ_CLI"], "checkpoint", str(state_file), "--step", str(step)],
        check=True,
    )


def restore_native(out, plan, case):
    path = os.environ.get("RUNQ_RESUME_MANIFEST")
    if not path:
        return
    manifest = Path(path)
    group = json.loads(manifest.read_bytes())
    rec = json.loads(
        (manifest.parents[2] / "metrics" / f"native-{group['step']}.json").read_bytes()
    )
    if (rec["plan"], rec["case"], len(rec["ranks"]), group["world"]) != (
        plan,
        case,
        len(group["ranks"]),
        int(os.environ["RUNQ_WORLD_SIZE"]),
    ):
        raise ValueError("different native checkpoint trajectory or rank group")
    for i, (part, blob) in enumerate(zip(rec["ranks"], group["ranks"])):
        if (
            blob["rank"] != i
            or blob["sha256"] != part["sha256"]
            or part["generation"] != group["generation"]
        ):
            raise ValueError("native rank metadata differs from complete checkpoint")
        part["path"] = str(manifest.parent / blob["sha256"])
    from runqlib.work_ledger import bind

    bind(out / "resume.json", rec)
