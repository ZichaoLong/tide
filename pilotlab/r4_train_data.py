"""Reproducible, document-bounded causal windows indexed by effective token count."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


@dataclass(frozen=True)
class Window:
    epoch: int
    document: int
    offset: int
    length: int
    first: int
    stop: int

    def identity(self):
        return struct.pack(">6Q", self.epoch, self.document, self.offset, self.length, self.first, self.stop)


class Corpus:
    def __init__(self, path):
        self.root = Path(path)
        self.manifest = json.loads((self.root / "manifest.json").read_bytes())
        self.vocab = self.manifest["vocab_size"]
        self.id = self.manifest["dataset_id"]
        self.dtype = np.dtype(self.manifest["token_dtype"])
        if self.dtype.kind != "u" or not 1 < self.vocab <= np.iinfo(self.dtype).max + 1:
            raise ValueError("invalid frozen vocabulary or token dtype")

    def stream(self, name, seed, length):
        return DocumentStream(self, name, seed, length)


class DocumentStream:
    def __init__(self, corpus, split, seed, length):
        if split not in ("train", "selection", "confirmation") or length < 1:
            raise ValueError("invalid token stream or window length")
        spec = corpus.manifest["splits"][split]
        self.split, self.dataset, self.seed, self.length = split, corpus.id, seed, length
        self.tokens = np.memmap(corpus.root / spec["tokens"], mode="r", dtype=corpus.dtype)
        self.docs = np.load(corpus.root / spec["documents"], mmap_mode="r", allow_pickle=False)
        if (self.docs.shape != (spec["document_count"], 2) or self.docs.dtype.kind not in "iu"
                or self.tokens.size != spec["token_count"] or (self.docs[:, 0] < 0).any()
                or (self.docs[:, 1] > self.tokens.size).any() or (self.docs[:, 0] >= self.docs[:, 1]).any()
                or (self.docs[1:, 0] < self.docs[:-1, 1]).any()):
            raise ValueError(f"{split} token or document table violates the manifest")
        self.counts = np.asarray(self.docs[:, 1] - self.docs[:, 0] - 1, dtype=np.int64)
        self.size = int(self.counts.sum())
        if self.size <= 0 or self.size != spec["effective_tokens"]:
            raise ValueError(f"{split} effective target count differs from the frozen manifest")
        self.epoch = None

    def _order(self, epoch):
        if self.epoch != epoch:
            key = f"document-order-v1/{self.dataset}/{self.split}/{self.seed}/{epoch}"
            rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")))
            self.order = rng.permutation(len(self.docs))
            self.ends = np.cumsum(self.counts[self.order], dtype=np.int64)
            self.epoch = epoch

    def windows(self, cursor, count):
        """A split optimizer step still sees the complete original causal context."""
        if min(cursor, count) < 0 or (self.split != "train" and cursor + count > self.size):
            raise ValueError("held-out evaluation exceeds unique effective targets or cursor is invalid")
        while count:
            epoch, pos = divmod(cursor, self.size)
            self._order(epoch)
            index = int(np.searchsorted(self.ends, pos, side="right"))
            doc = int(self.order[index])
            doc_offset = pos - (int(self.ends[index - 1]) if index else 0)
            offset = doc_offset // self.length * self.length
            length = min(self.length, int(self.counts[doc]) - offset)
            first = doc_offset - offset
            n = min(count, length - first)
            yield Window(epoch, doc, offset, length, first, first + n)
            count -= n
            cursor += n

    def tensors(self, rows, device):
        import torch

        width = max(r.stop for r in rows)
        x = np.zeros((len(rows), width), dtype=np.int64)
        y = np.full(x.shape, -100, dtype=np.int64)
        for i, row in enumerate(rows):
            start = int(self.docs[row.document, 0]) + row.offset
            x[i, :row.stop] = self.tokens[start:start + row.stop]
            y[i, row.first:row.stop] = self.tokens[start + row.first + 1:start + row.stop + 1]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def coverage(self, rows):
        h = hashlib.sha256(f"{self.dataset}/{self.split}/{self.seed}/{self.length}".encode())
        for r in rows:
            h.update(r.identity())
        return h.hexdigest()
