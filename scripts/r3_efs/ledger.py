"""One authoritative decision per task generation on a shared POSIX filesystem."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .assets import read, sha


def wire(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value, *, replace=False, exclusive=True):
    """Write all bytes before publishing the name. Static shards have one writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(wire(value))
            out.flush()
            os.fsync(out.fileno())
            if replace or not exclusive:
                if not replace and path.exists():
                    return False
                os.replace(tmp, path)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    return False
            sync_dir(path.parent)
            return True
        finally:
            tmp.unlink(missing_ok=True)


def bind(path, value, exclusive=True):
    if not publish(path, value, exclusive=exclusive) and read(path) != value:
        raise ValueError(f"shared identity differs at {path}")
    return value


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()


def shard_map(models, count):
    """Greedy fixed partition by approximate native duration and calibration weight."""
    loads = [0.0] * count
    result = {}
    for mid in sorted(models, key=lambda m: (-(models[m].get("legacy_hours") or 1), m)):
        i = min(range(count), key=lambda j: (loads[j], j))
        result[mid] = i + 1
        loads[i] += max(1, models[mid].get("legacy_hours") or 1)
    return result


@dataclass(frozen=True)
class Claim:
    task: str
    generation: int
    owner: str

    @property
    def token(self):
        return f"{key(self.task)}-g{self.generation}-{self.owner}"


class Ledger:
    def __init__(self, state, owner, *, static=False, lease=120, clock=time.monotonic):
        self.state, self.owner, self.static = state, owner, static
        self.lease, self.clock = lease, clock
        self.observed = {}
        self.head = {}
        self.committed = {}
        self.beats = 0

    def files(self, name, g):
        return self.state / "tasks" / key(name) / str(g)

    def heartbeat(self):
        self.beats += 1
        publish(
            self.state / "sessions" / (self.owner + ".json"),
            dict(owner=self.owner, seq=self.beats, at=time.time()),
            replace=True,
        )

    def expired(self, owner):
        try:
            seq = read(self.state / "sessions" / (owner + ".json"))["seq"]
        except FileNotFoundError:
            seq = None
        now = self.clock()
        previous = self.observed.get(owner)
        if previous is None or seq != previous[0]:
            self.observed[owner] = (seq, now)
            return False
        return now - previous[1] >= self.lease

    def inspect(self, name):
        if name in self.committed:
            return self.committed[name]
        g, previous = self.head.get(name, (1, None))
        while True:
            folder = self.files(name, g)
            try:
                decision = read(folder / "decision.json")
            except FileNotFoundError:
                decision = None
            if decision is not None:
                if decision["task"] != name or decision["generation"] != g:
                    raise ValueError("generation identity differs")
                if decision["status"] in ("completed", "blocked"):
                    self.committed[name] = (g, decision, None)
                    return self.committed[name]
                g += 1
                previous = decision
                self.head[name] = (g, previous)
                continue
            try:
                owner = read(folder / "owner.json")
            except FileNotFoundError:
                owner = None
            if owner and (owner["task"] != name or owner["generation"] != g):
                raise ValueError("wrong owner record")
            return g, previous, owner

    def claim(self, name, g):
        c = Claim(name, g, self.owner)
        path = self.files(name, g) / "owner.json"
        if publish(path, vars(c), exclusive=not self.static) or read(path) == vars(c):
            return c
        return None

    def decide(self, c, status, *, recovery=None, product=None, reason=None, failures=0):
        folder = self.files(c.task, c.generation)
        if read(folder / "owner.json") != vars(c):
            raise ValueError("decision belongs to another owner")
        rec = {
            **vars(c),
            "status": status,
            "recovery": recovery,
            "product": product,
            "reason": reason,
            "failures": failures,
        }
        return publish(folder / "decision.json", rec, exclusive=not self.static)

    def acquire(self, name, snapshot):
        g, prev, owner = self.inspect(name)
        if prev and prev["status"] in ("completed", "blocked"):
            return None
        if owner:
            if owner["owner"] == self.owner or (not self.static and not self.expired(owner["owner"])):
                return None
            old = Claim(**owner)
            # Snapshot before fencing. Its immutable bodies survive a late writer or a lost client.
            recovery = snapshot(old) or (prev or {}).get("recovery")
            if not self.decide(
                old, "fenced", recovery=recovery, reason="lost_owner", failures=(prev or {}).get("failures", 0)
            ):
                return None
            g, prev, owner = self.inspect(name)
            if owner or (prev and prev["status"] in ("completed", "blocked")):
                return None
        claimed = self.claim(name, g)
        return (claimed, prev) if claimed else None


def preserve(directory, source, digest, *, static=False):
    """Pin one opened immutable checkpoint; a rotating name can disappear at any point."""
    dest = directory / digest
    directory.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha(dest) != digest:
            raise ValueError(f"corrupt retained checkpoint {digest}")
        return dest
    with Path(source).open("rb") as src, tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        tmp = Path(out.name)
        try:
            h = hashlib.sha256()
            for block in iter(lambda: src.read(4 * 2**20), b""):
                h.update(block)
                out.write(block)
            if h.hexdigest() != digest:
                raise ValueError("checkpoint content differs from receipt")
            out.flush()
            os.fsync(out.fileno())
            if static:
                os.replace(tmp, dest)  # all writers for this digest have verified identical bytes
            else:
                try:
                    os.link(tmp, dest)
                except FileExistsError:
                    pass
            sync_dir(directory)
        finally:
            tmp.unlink(missing_ok=True)
    return dest
