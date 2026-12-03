"""Observed idle chip time for an otherwise admissible task waiting for an HBM trial."""
from collections import Counter
import json
import time


class ProbeIntervals:
    """Keep one feasible group per session, and only time bracketed by matching samples."""
    def __init__(self, directory):
        self.path = directory / "probe-idle.jsonl"
        self.previous = None
        self.start = self.last = 0.0

    def observe(self, candidate, now=None):
        now = time.time() if now is None else now
        continuous = 0 <= now - self.last <= 30
        if self.previous != candidate or not continuous or now - self.start >= 30:
            end = now if continuous and self.previous == candidate else self.last
            if self.previous and end > self.start:
                row = dict(start=self.start, end=end, **self.previous)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.start = now
        self.last, self.previous = now, candidate


def observed_idle(results, model=None):
    events = []
    for path in (results / "sessions").glob("*/probe-idle.jsonl"):
        owner = path.parent.name
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                events.append((row["start"], 1, owner, row))
                events.append((row["end"], 0, owner, None))
    active = {}
    seconds = Counter()
    previous = None
    for at, start, owner, row in sorted(events, key=lambda e: e[:3]):
        if previous is not None and at > previous and active:
            tasks, chips = set(), set()
            for item in sorted(active.values(), key=lambda v: (-len(v["boards"]), v["task"], v["host"])):
                group = {(item["host"], b["card"], b["physical"]) for b in item["boards"]}
                if item["task"] not in tasks and group.isdisjoint(chips):
                    tasks.add(item["task"])
                    chips.update(group)
                    seconds[item["model"]] += (at - previous) * len(group)
        if start:
            active[owner] = row
        else:
            active.pop(owner, None)
        previous = at
    if model is not None:
        seconds = Counter({model: seconds[model]}) if model in seconds else Counter()
    return dict(observed_idle_chip_hours_lower_bound=round(sum(seconds.values()) / 3600, 5),
                by_model_chip_hours={k: round(v / 3600, 5) for k, v in seconds.most_common()},
                basis="07 sampled immediately admissible idle groups; one group per session, deduplicated across sessions")
