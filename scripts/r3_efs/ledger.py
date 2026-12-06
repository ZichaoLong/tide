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


def execution_receipt(work, runq):
    profile = {k: work.get(k) for k in ("site", "threads", "thread_source", "chip_mode", "share_width",
                                         "policy_revision", "ownership_epoch")}
    fields = ("key", "id", "state", "chip", "placements", "rank_observations", "usage", "started", "finished")
    profile["runq"] = {k: runq[k] for k in fields if k in runq}
    return profile


def retry_authorization(decision):
    return {"task": decision["task"], "generation": decision["generation"],
            "blocked_sha256": hashlib.sha256(wire(decision)).hexdigest()}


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
        self.capacity_failures = {}
        self.capacity_reviews = {}
        self.target_memory = None
        self.trial = None
        self.beats = 0

    def files(self, name, g):
        root = self.trial.task_root(name) if self.trial else self.state
        return root / "tasks" / key(name) / str(g)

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
                if self.target_memory:
                    accepted = (decision.get("product") or {}).get("execution", {})
                    self.target_memory.add(decision.get("target_hbm") or accepted.get("target_hbm"))
                    if decision.get("hbm_retry_exclusive"):
                        self.target_memory.exclusive_retries.add(name)
                if "capacity_oom" in decision:
                    from .capacity import validate_target_oom
                    validate_target_oom(decision["capacity_oom"])
                    if decision["status"] != "retry" or any(decision[k] != decision["capacity_oom"][k]
                            for k in ("task", "generation", "owner")):
                        raise ValueError("capacity decision belongs to another attempt")
                    self.capacity_failures[name, g] = decision
                if "capacity_review_count" in decision:
                    self.capacity_reviews[name] = decision["capacity_review_count"]
                if decision["status"] == "completed":
                    self.committed[name] = (g, decision, None)
                    return self.committed[name]
                if decision["status"] == "blocked":
                    permit = folder / "retry.json"
                    if not permit.exists():
                        return g, decision, None
                    if read(permit) != retry_authorization(decision):
                        raise ValueError(f"retry authorization differs at {folder}")
                    decision = {**decision, "status": "retry", "failures": 0}
                    self.capacity_reviews.pop(name, None)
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
            return g, self.reviewed_prior(previous), owner

    def reviewed_prior(self, previous):
        recovery = (previous or {}).get("recovery") or {}
        if recovery:
            if self.trial and previous["task"] == self.trial.probe:
                # Preserve the interrupted interval in its receipt. Input checks, reservations
                # and the next rank group all start this measurement at the frozen parent.
                return {**previous, "recovery": None}
            proof = self.capacity_failures.get((previous["task"], previous["generation"]))
            if proof and proof["status"] == "reviewed":
                timed_start = proof["capacity_oom"]["limit"] - 131072
                if (recovery.get("record") or {}).get("tokens", 0) > timed_start:
                    return {**previous, "recovery": None}
        return previous

    def claim(self, name, g):
        c = Claim(name, g, self.owner)
        path = self.files(name, g) / "owner.json"
        if publish(path, vars(c), exclusive=not self.static) or read(path) == vars(c):
            return c
        return None

    def decide(self, c, status, *, recovery=None, product=None, reason=None, failures=0, capacity_oom=None,
               capacity_review_count=None, target_hbm=None, hbm_retry_exclusive=False, confirmation_review=None):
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
        if capacity_oom is not None:
            if status != "retry":
                raise ValueError("capacity evidence belongs to a retry on eligible hardware")
            rec["capacity_oom"] = capacity_oom
        if capacity_review_count is not None:
            rec["capacity_review_count"] = capacity_review_count
        if target_hbm is not None:
            rec["target_hbm"] = target_hbm
        if hbm_retry_exclusive:
            rec["hbm_retry_exclusive"] = True
        if confirmation_review is not None:
            rec["confirmation_review"] = confirmation_review
        return publish(folder / "decision.json", rec, exclusive=not self.static)

    def close_with_snapshot(self, claim, status, snapshot, previous, reason):
        recovery = (previous or {}).get("recovery")
        try:
            recovery = snapshot(claim) or recovery
        except (OSError, KeyError, TypeError, ValueError) as error:
            status = "blocked"
            reason += f"; cannot verify recovery: {error}"
        return self.decide(claim, status, recovery=recovery, reason=reason,
                           failures=(previous or {}).get("failures", 0))

    def acquire(self, name, snapshot, *, reviewed_generation=None):
        g, prev, owner = self.inspect(name)
        if prev and prev["status"] == "blocked" and g == reviewed_generation:
            review = self.capacity_failures.get((name, g))
            if not review or review["status"] != "reviewed" or review["decision_sha256"] != hashlib.sha256(wire(prev)).hexdigest():
                return None
            # Reserve the next owner BEFORE an old reader can see the retry permit.
            # A competing or restarted reviewer can finish the same permit if the first died.
            claimed = self.claim(name, g + 1)
            self.retry_blocked(name, g)
            if not claimed:
                return None
            return claimed, self.reviewed_prior({**prev, "status": "retry", "failures": 0})
        if prev and prev["status"] in ("completed", "blocked"):
            return None
        if owner:
            if owner["owner"] == self.owner or (not self.static and not self.expired(owner["owner"])):
                return None
            old = Claim(**owner)
            # Snapshot before fencing. Its immutable bodies survive a late writer or a lost client.
            if not self.close_with_snapshot(old, "fenced", snapshot, prev, "lost_owner"):
                return None
            g, prev, owner = self.inspect(name)
            if owner or (prev and prev["status"] in ("completed", "blocked")):
                return None
        claimed = self.claim(name, g)
        return (claimed, prev) if claimed else None

    def retry_blocked(self, name, generation):
        folder = self.files(name, generation)
        decision = read(folder / "decision.json")
        owner = read(folder / "owner.json")
        if (generation < 1 or owner["task"] != name or owner["generation"] != generation
                or decision["status"] != "blocked" or any(decision[k] != owner[k] for k in ("task", "generation", "owner"))):
            raise ValueError("the specified generation has no matching blocked decision")
        return bind(folder / "retry.json", retry_authorization(decision), not self.static)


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
