"""Reorder whole causal windows between updates without changing the exposure at each Mi."""

from collections import Counter, defaultdict, deque
import hashlib
from heapq import heapify, heappop, heappush

ORDER = "document-order-v1"
ARMS = {"sequential": ORDER, "mix1": "document-interleave-1-v1", "mix4": "document-interleave-4-v1"}
LIMITS = {ARMS["mix1"]: 1, ARMS["mix4"]: 4}
BLOCK = 1 << 20


def _full(row, width):
    return row.first == 0 and row.stop == width


def interleave(steps, width, limit):
    """Keep tails, split windows, loss masks and physical row shapes in their original slots.

    Each document supplies a queue of whole rows. Spread its rows over the block in
    proportion to its size. Defer a document seen in this update until the next
    update unless every remaining document has already appeared.
    """
    sources = defaultdict(deque)
    for rows in steps:
        for row in rows:
            if _full(row, width):
                sources[row.epoch, row.document].append(row)
    totals = {doc: len(q) for doc, q in sources.items()}
    # Stagger equal-sized documents throughout the block. Sorting on the physical
    # document index would reintroduce source order for many short documents.
    phase = {
        doc: int.from_bytes(hashlib.sha256(q[0].identity()).digest()[:8], "big") for doc, q in sources.items()
    }

    def ticket(doc):
        total = totals[doc]
        remaining = len(sources[doc])
        return (((total - remaining) << 64) + min(limit, remaining) * phase[doc]) // total, doc

    heap = [ticket(doc) for doc in sources]
    heapify(heap)
    for rows in steps:
        slots = deque(i for i, r in enumerate(rows) if _full(r, width))
        seen = {(r.epoch, r.document) for r in rows if not _full(r, width)}
        held = []
        while slots:
            if not heap:
                # The last few slots, or a block dominated by a single very long document.
                if not held:
                    raise ValueError("missing document windows")
                heap, held = held, []
                heapify(heap)
                seen.clear()
            item = heappop(heap)
            doc = item[1]
            if doc in seen:
                held.append(item)
                continue
            q = sources[doc]
            for _ in range(min(limit, len(slots), len(q))):
                row = q.popleft()
                rows[slots.popleft()] = row
                if q and q[0].offset != row.offset + width:
                    break
            if q:
                held.append(ticket(doc))
        for item in held:
            heappush(heap, item)
    if heap:
        raise ValueError("unplaced document windows")


class InterleavedStream:
    """One bounded block per rank. Restoration needs only the frozen recipe and token cursor."""

    def __init__(self, base, update, stream):
        if base.split != "train" or stream not in LIMITS or update < 1 or BLOCK % update:
            raise ValueError("invalid interleaved training stream")
        self.base, self.update, self.limit = base, update, LIMITS[stream]
        self.tokens = base.tokens
        # Bound small CPU fixtures to the same aligned prefix on every restart.
        self.block = min(BLOCK, max(1, base.size // update) * update)
        self.start = None

    def tensors(self, rows, device):
        return self.base.tensors(rows, device)

    def windows(self, cursor, count):
        if cursor < 0 or cursor % self.update or count != self.update:
            raise ValueError("interleaving requires a complete aligned update")
        start = (cursor // self.block) * self.block
        if start != self.start:
            steps = [list(self.base.windows(i, count)) for i in range(start, start + self.block, count)]
            interleave(steps, self.base.length, self.limit)
            self.start, self.steps = start, steps
        return iter(self.steps[(cursor - start) // self.update])


def observe(stats, rows):
    """Accumulate the global input order once per successful optimizer step."""
    amounts = Counter()
    h = hashlib.sha256(bytes.fromhex(stats.get("order_sha256", "")))
    for row in rows:
        amounts[row.epoch, row.document] += row.stop - row.first
        h.update(row.identity())
    stats["order_sha256"] = h.hexdigest()
    for name, value in (
        ("updates", 1),
        ("documents", len(amounts)),
        ("rows", len(rows)),
        ("single", int(len(amounts) == 1)),
        ("dominant_tokens", max(amounts.values())),
        ("tokens", sum(amounts.values())),
    ):
        stats[name] = stats.get(name, 0) + value


def audit(corpus, seed, width, update, total):
    """Freeze the order actually consumed, checking every block against the ordinary stream."""
    if total < update or total % update:
        raise ValueError("sampling endpoint must end on a complete step")
    base = corpus.stream("train", seed, width)
    if total > base.size:
        raise ValueError("sampling experiment crosses the training epoch")
    streams = {k: InterleavedStream(base, update, v) for k, v in ARMS.items() if v != ORDER}
    block = streams["mix1"].block
    if total % block:
        raise ValueError("sampling endpoint must end on a complete block")
    stats = {k: {} for k in ARMS}
    for start in range(0, total, block):
        coverage = {k: Counter() for k in ARMS}
        for cursor in range(start, start + block, update):
            original = list(base.windows(cursor, update))
            for arm, stream in {"sequential": base, **streams}.items():
                rows = original if arm == "sequential" else list(stream.windows(cursor, update))
                if len(rows) != len(original) or any(
                    (a.first, a.stop, a.length) != (b.first, b.stop, b.length)
                    or (not _full(a, width) and a != b)
                    for a, b in zip(original, rows)
                ):
                    raise ValueError(f"{arm} changed a causal mask or row shape at {cursor}")
                coverage[arm].update(r.identity() for r in rows)
                observe(stats[arm], rows)
        if not all(c == coverage["sequential"] for c in coverage.values()):
            raise ValueError(f"sampling exposure differs in block {start}")
    return stats
