"""Target-site admission options and evidence from existing private runq receipts."""

from collections import Counter
import time

from .assets import read
from .ledger import Claim, key, publish


SHARING_MODES = ("auto", "exclusive", "share-short")
DEFAULT = {"claim": "ready", "sharing": "auto"}
PREFER_IDLE_SECONDS = 30
QUEUE_GRACE_SECONDS = 60
RETURN_REASON = "target ready admission expired before rank launch"
GUARD_RENEW_SECONDS = 15
GUARD_LEASE_SECONDS = 60
GUARD_GAIN_SECONDS = 60
GUARD_GAIN_FRACTION = 0.2


class GroupGuards:
    """Elect at most one volunteer per waiting gang. The training ledger is independent."""

    def __init__(self, state, owner, clock=time.monotonic):
        self.root = state / "group-openings"
        self.owner, self.clock = owner, clock
        self.heads, self.observed = {}, {}
        self.current = None
        self.renewed = 0
        self.sequence = 0
        self.error = None

    def head(self, task):
        folder = self.root / key(task)
        turn, record = self.heads.get(task, (0, {}))
        while True:
            try:
                record = read(folder / f"{turn + 1}.json")
            except FileNotFoundError:
                break
            turn += 1
        self.heads[task] = (turn, record)
        return folder, turn, record

    def release(self):
        if self.current is None:
            return
        task, turn = self.current
        self.current = None
        try:
            # A late release can never replace a successor's turn.
            publish(self.root / key(task) / f"{turn + 1}.json", {"owner": None})
        except OSError as exc:
            self.error = str(exc)  # Its independent heartbeat has stopped.

    def volunteer(self, task, eta):
        self.error = None
        try:
            return self._volunteer(task, eta)
        except (OSError, ValueError, KeyError) as exc:
            self.error = str(exc)
            return None  # The ordinary ready-only admission path stays available.

    def _volunteer(self, task, eta):
        folder, turn, record = self.head(task)
        now = self.clock()
        owner = record.get("owner")
        if owner == self.owner and self.current == (task, turn):
            if now - self.renewed >= GUARD_RENEW_SECONDS:
                self.sequence += 1
                publish(folder / f"{turn}.heartbeat.json", dict(seq=self.sequence, eta=eta), replace=True)
                self.renewed = now
            return turn
        if owner and owner != self.owner:
            try:
                sample = read(folder / f"{turn}.heartbeat.json")
            except FileNotFoundError:
                sample = record
            stamp = (turn, sample["seq"])
            seen, since = self.observed.get(task, (None, now))
            if seen != stamp:
                since = now
                self.observed[task] = (stamp, since)
            elapsed = now - since
            remaining = max(0, sample["eta"] - elapsed)
            gain = remaining - eta
            if elapsed < GUARD_LEASE_SECONDS and gain <= max(GUARD_GAIN_SECONDS, GUARD_GAIN_FRACTION * remaining):
                return None
        if self.current and self.current != (task, turn):
            self.release()
        record = dict(owner=self.owner, eta=eta, seq=0)
        if not publish(folder / f"{turn + 1}.json", record):
            return None
        self.current = task, turn + 1
        self.heads[task] = (turn + 1, record)
        self.renewed, self.sequence = now, 0
        return turn + 1


def reported_guards(state, results, sessions, now):
    guards = []
    for session, info in sessions.items():
        if (info.get("state") != "running" or int(info.get("program_revision") or 0) < 7
                or abs(now - (info.get("last_heartbeat") or 0)) > GUARD_LEASE_SECONDS):
            continue
        try:
            waits = read(results / "sessions" / session / "waiting.json")
        except FileNotFoundError:
            continue
        if abs(now - waits["at"]) > GUARD_LEASE_SECONDS:
            continue
        for task, row in waits["items"].items():
            turn = row.get("local_group_turn")
            if turn is None:
                continue
            folder = state / "group-openings" / key(task)
            try:
                owner = read(folder / f"{turn}.json").get("owner")
            except FileNotFoundError:
                continue
            if owner == session and not (folder / f"{turn + 1}.json").exists():
                guards.append(dict(task=task, session=session, turn=turn, boards=row["local_group_boards"],
                                   estimated_opening_unix=row["opening_unix"], reported_at=waits["at"]))
    return guards


def validate(value):
    if (not isinstance(value, dict) or set(value) != {"claim", "sharing"}
            or value["claim"] != "ready" or value["sharing"] not in SHARING_MODES):
        raise ValueError("目标派发需有现成卡位，共享策略应为 auto、exclusive 或 share-short")
    return value


def settings(state, update=None):
    path = state / "target-placement.json"
    if update is not None:
        publish(path, validate(update), replace=True)
    try:
        return validate(read(path))
    except FileNotFoundError:
        return DEFAULT.copy()


def observed_sharing(receipt, token, world):
    places = receipt.get("placements") or []
    if (receipt.get("key") != token or receipt.get("backend") != "npu" or not world
            or receipt.get("id") is None or receipt.get("generation") is None or len(places) != world):
        return "unknown"
    seen = set()
    for row in receipt.get("rank_observations") or []:
        rank = row.get("rank")
        if (type(rank) is not int or not 0 <= rank < world or row.get("physical_chip") is None
                or row["physical_chip"] != places[rank].get("physical")
                or (row.get("job"), row.get("generation")) != (receipt["id"], receipt["generation"])
                or type(row.get("samples")) is not int or type(row.get("missing_process_samples")) is not int
                or row["samples"] <= row["missing_process_samples"] or type(row.get("max_queue_peers")) is not int):
            continue
        if row["max_queue_peers"] > 0:
            return "same_queue_peer_seen"
        seen.add(rank)
    return "no_same_queue_peer_seen" if len(seen) == world else "unknown"


def claimed_report(claims, checkpoints):
    modes, states, observations = Counter(), Counter(), Counter()
    for name, row in claims.items():
        claim = Claim(name, row["generation"], row["owner"])
        folder = checkpoints / "attempts" / claim.token
        try:
            work = read(folder / "task.json")
        except FileNotFoundError:
            work = {}
        try:
            receipt = read(folder / "runq-receipt.json")
        except FileNotFoundError:
            receipt = {}
        modes[work.get("chip_mode", "unknown")] += 1
        states[receipt.get("state", "unknown") if receipt.get("key") == claim.token else "unknown"] += 1
        observations[observed_sharing(receipt, claim.token, work.get("world"))] += 1
    return dict(claims=len(claims), requested=dict(modes), queue_states=dict(states),
                same_queue_peer_seen=observations["same_queue_peer_seen"],
                no_same_queue_peer_seen=observations["no_same_queue_peer_seen"], unknown=observations["unknown"])
