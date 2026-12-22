"""Small training summaries. Call record() on already available scalars and save at a checkpoint."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


def write(path, value):
    # The frozen executor applies its shared-group policy to marked site volumes.
    # The metrics module is also available on its own for local application code.
    try:
        from runqlib.shared_io import atomic_json
    except ModuleNotFoundError as error:
        if error.name not in ("runqlib", "runqlib.shared_io"):
            raise
    else:
        atomic_json(path, value)
        return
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
        self.total_tokens = total_tokens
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
        self.imported = None
        self.prefix = None
        self.replicas = None

    def imported_prefix(self, steps, tokens):
        if steps or tokens:
            self.imported = dict(steps=steps, tokens=tokens)

    def record_prefix(self, *, replicas, **sample):
        if self.rank != 0:
            return
        if self.prefix is None:
            self.prefix = Training(self.width * self.windows, self.windows)
            self.prefix.replicas = replicas
            self.prefix.imported = self.imported
        self.prefix.record(scope="global", **sample)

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
        if self.rank == 0 and (self.steps == 1 or end_token == self.total_tokens or time.monotonic() - self.progress_at >= 30):
            if self.steps == 1:
                self.first_at = time.time()
            write(
                self.area / "progress-r0.json",
                dict(step=step, tokens=end_token, at=time.time(), first_at=self.first_at, first_step=step-self.steps+1, compute_s=self.seconds, saved_tokens=getattr(self, "saved_tokens", 0),
                     retained=getattr(self, "retained", None), **getattr(self, "execution", {})),
            )
            self.progress_at = time.monotonic()
        if self.limit and self.steps + (self.prefix.steps if self.prefix else 0) >= self.limit:
            self.save()
            raise RuntimeError(
                f"diagnostic step budget {self.limit} reached; last_step={step} nll={nll}"
            )

    def evaluated(self, step, tokens, nll, split="selection"):
        if split == "selection" and math.isfinite(nll) and tokens > 0:
            self.selection.append(dict(step=step, tokens=tokens, nll=nll, split=split))
            self.selection = self.selection[-32:]

    def snapshot(self):
        return dict(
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
            imported=self.imported,
            prefix=self.prefix.snapshot() if self.prefix else None,
            replicas=self.replicas,
        )

    def save(self, step=None):
        name = "final" if step is None else str(int(step))
        write(self.area / "metrics" / f"{name}-r{self.rank}.json", self.snapshot())


def publish_native(resume_file, state_file, step, rank, *, yield_requested=False):
    """Persist native metadata before allowing the group of binary shards to commit."""
    area = Path(os.environ["RUNQ_ATTEMPT_DIR"])
    if rank == 0:
        metadata = json.loads(resume_file.read_bytes())
        selection = resume_file.parent / f"selection-{metadata['tokens']}.json"
        try:
            metadata["selection_sha256"] = hashlib.sha256(selection.read_bytes()).hexdigest()
        except FileNotFoundError:
            pass
        write(area / "metrics" / f"native-{step}.json", metadata)
    # Other ranks can publish before rank zero. Their group cannot complete until
    # rank zero has published the metadata above and its own binary state file.
    command = [os.environ["RUNQ_CLI"], "--json", "checkpoint", str(state_file), "--step", str(step)]
    if yield_requested:
        command.append("--yield")
    response = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    return json.loads(response.stdout).get("yielded", False)


def share_native(path):
    """Make an atomically saved native shard readable by its configured site group."""
    from runqlib.shared_io import public_parent, set_file_mode
    mode = path.parent.stat().st_mode
    if mode & 0o2000 or public_parent(mode):
        with path.open("rb") as f:
            set_file_mode(f.fileno(), path.parent)


def native_directory(path):
    from runqlib.shared_io import ensure_directory
    ensure_directory(path)


def restore_native(out, plan, case):
    path = os.environ.get("RUNQ_RESUME_MANIFEST")
    if not path:
        return
    manifest = Path(path)
    group = json.loads(manifest.read_bytes())
    rec = json.loads(
        (manifest.parents[2] / "metrics" / f"native-{group['step']}.json").read_bytes()
    )
    world = int(os.environ["RUNQ_WORLD_SIZE"])
    if ((rec["plan"], rec["case"]) != (plan, case)
            or not len(rec["ranks"]) == len(group["ranks"]) == group["world"] == world):
        raise ValueError("different native checkpoint trajectory or rank group")
    for i, (part, blob) in enumerate(zip(rec["ranks"], group["ranks"])):
        if (
            blob["rank"] != i
            or blob["sha256"] != part["sha256"]
            or part["generation"] != group["generation"]
            or any(blob[k] != group[k] for k in ("generation", "step", "world", "variant"))
        ):
            raise ValueError("native rank metadata differs from complete checkpoint")
        part["path"] = str(manifest.parent / blob["sha256"])
    from runqlib.work_ledger import bind

    bind(out / "resume.json", rec)
