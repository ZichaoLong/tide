#!/usr/bin/env python3
"""Freeze a portable, document-bounded FineWeb-Edu pool and WikiText bridge."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


ANCHOR = re.compile(rb"\b(?:the|and|for|that|with|from|this|are|has|was|have|also|into|their)\b")


class Duplicates:
    """Normalized exact hashes and bottom-k sketches of word-anchored passages."""

    def __init__(self):
        self.exact = set()
        self.bands = defaultdict(list)
        self.sketches = []

    def admit(self, text):
        normalized = " ".join(text.casefold().split()).encode()
        key = hashlib.sha256(normalized).digest()
        if key in self.exact:
            return None
        anchors = {
            hashlib.blake2b(normalized[m.start() : m.start() + 64], digest_size=8).digest()
            for m in ANCHOR.finditer(normalized)
            if m.start() + 64 <= len(normalized)
        }
        sketch = sorted(anchors)[:24]
        if len(sketch) >= 8:
            signature = frozenset(sketch)
            # Search several rare passages. Compare the smallest shared hash range.
            candidates = {i for k in sketch[:4] for i in self.bands.get(k, ())}
            for i in candidates:
                prior = self.sketches[i]
                bound = min(sketch[-1], max(prior))
                union = {k for k in signature | prior if k <= bound}
                matches = sum(k <= bound for k in signature & prior)
                if len(union) >= 8 and matches >= 0.8 * len(union):
                    return None
            idx = len(self.sketches)
            self.sketches.append(signature)
            for k in sketch[:4]:
                self.bands[k].append(idx)
        self.exact.add(key)
        return key.hex()


class Split:
    def __init__(self, root, name):
        self.root, self.name = root, name
        self.offsets = []
        self.count = 0
        self.tokens = (root / f"{name}.tokens.bin").open("wb")
        self.ids = (root / f"{name}.documents.jsonl").open("w")

    @property
    def effective(self):
        return self.count - len(self.offsets)

    def append(self, ids, origin):
        a = np.asarray(ids, dtype="<u2")
        if len(a) < 2:
            return
        self.tokens.write(a.tobytes())
        self.offsets.append((self.count, self.count + len(a)))
        self.count += len(a)
        self.ids.write(json.dumps(origin, separators=(",", ":")) + "\n")

    def finish(self):
        self.tokens.close()
        self.ids.close()
        np.save(self.root / f"{self.name}.documents.npy", np.array(self.offsets, dtype="<i8"))
        return dict(
            tokens=self.tokens.name.rsplit("/", 1)[-1],
            documents=f"{self.name}.documents.npy",
            document_ids=f"{self.name}.documents.jsonl",
            token_count=self.count,
            effective_tokens=self.effective,
            document_count=len(self.offsets),
        )


def finalize(root, splits, tok_path, provenance):
    shutil.copyfile(tok_path, root / "tokenizer.json")
    spec = dict(
        schema="tide.r4.corpus.v1",
        token_dtype="<u2",
        vocab_size=8192,
        eos=3,
        splits={k: v.finish() for k, v in splits.items()},
        source=provenance,
    )
    spec["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(root.iterdir())}
    spec["dataset_id"] = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write(root / "manifest.json", spec)
    return spec


def wiki(args, root, tokenizer, seen):
    root.mkdir()
    original = json.loads((args.wiki / "manifest.json").read_bytes())
    old = json.loads((args.wiki_split / "manifest.json").read_bytes())
    if digest(args.wiki / "manifest.json") != old["source_manifest_sha256"]:
        raise ValueError("WikiText source manifest mismatch")
    for key, rec in original["files"].items():
        if digest(args.wiki / key) != rec["sha256"]:
            raise ValueError("WikiText source asset changed: " + key)
    splits = {key: Split(root, key) for key in ("train", "selection", "confirmation")}
    for key, s in splits.items():
        training = key == "train"
        cfg = original["splits"]["train" if training else "validation"]
        tokens = np.memmap(args.wiki / cfg["tokens"], dtype=original["token_dtype"], mode="r")
        ids = (
            args.wiki / cfg["document_ids"]
            if training
            else args.wiki_split / old["splits"][key]["document_ids"]
        )
        if not training and digest(ids) != old["files"][ids.name]["sha256"]:
            raise ValueError("WikiText split identity changed")
        unique = set()
        for line in ids.read_text().splitlines():
            rec = json.loads(line)
            if rec["document_id"] in unique:
                continue
            unique.add(rec["document_id"])
            seq = tokens[rec["start"] : rec["stop"]]
            s.append(seq, {"id": rec["document_id"]})
            if not training:
                seen.admit(tokenizer.decode(seq.tolist(), skip_special_tokens=True))
    return finalize(
        root,
        splits,
        args.wiki / "tokenizer.json",
        dict(
            corpus="WikiText-103-raw-v1",
            r3_source=old["source_manifest_sha256"],
            r3_split=old["dataset_id"],
            dedup="article-id",
        ),
    )


def fineweb(args, root, tokenizer, seen):
    paths = sorted(args.fineweb.glob("*.parquet"))
    if not paths:
        raise ValueError("no FineWeb-Edu parquet shards")
    root.mkdir()
    splits = {key: Split(root, key) for key in ("train", "selection", "confirmation")}
    goal = {"train": args.train_tokens, "selection": args.eval_tokens, "confirmation": args.eval_tokens}
    iters = [
        iter(pq.ParquetFile(p).iter_batches(batch_size=128, columns=["id", "url", "text"], use_threads=False))
        for p in paths
    ]
    scanned = Counter()
    skipped = Counter()
    exhausted = set()
    while any(splits[k].effective < n for k, n in goal.items()):
        if len(exhausted) == len(iters):
            raise ValueError("insufficient distinct input for declared splits")
        for i, chunks in enumerate(iters):
            batch = next(chunks, None)
            if batch is None:
                exhausted.add(i)
                continue
            texts = []
            origins = []
            for row in batch.to_pylist():
                row_number = scanned[i]
                scanned[i] += 1
                host = (urlsplit(row["url"]).hostname or "").lower().removeprefix("www.")
                if not host:
                    skipped["unknown_source"] += 1
                    continue
                bucket = (
                    int.from_bytes(hashlib.sha256(("r4-site-1/" + host).encode()).digest()[:4], "big") % 256
                )
                split = "selection" if bucket < 6 else "confirmation" if bucket < 12 else "train"
                if splits[split].effective >= goal[split]:
                    continue
                key = seen.admit(row["text"])
                if key is None:
                    skipped["duplicate_or_wiki_overlap"] += 1
                    continue
                texts.append(row["text"])
                origins.append((split, dict(id=key, host=host, shard=i, row=row_number, source_id=row["id"])))
            enc = tokenizer.encode_batch(texts, add_special_tokens=False) if texts else []
            for (split, origin), seq in zip(origins, enc):
                if splits[split].effective < goal[split]:
                    splits[split].append(seq.ids + [3], origin)
        if sum(scanned.values()) % (len(paths) * 128 * 16) == 0:
            print("effective", {k: s.effective for k, s in splits.items()}, flush=True)
    provenance = dict(
        corpus="FineWeb-Edu sample/10BT",
        revision=args.fineweb.parents[1].name,
        order="round-robin 128 rows per sorted shard",
        shards=[p.name for p in paths],
        scanned=dict(scanned),
        skipped=dict(skipped),
        split="SHA256(r4-site-1/ + lowercase hostname without www.) % 256; buckets 0..5 selection, 6..11 confirmation",
        dedup="casefold/whitespace exact SHA256; bottom-24 word-anchored 64-byte passages, candidate via 4 minima, Jaccard >= 0.8; indexed WikiText holdout first",
    )
    return finalize(root, splits, args.wiki / "tokenizer.json", provenance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("fineweb", "wiki", "wiki-split", "output"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--train-tokens", type=int, default=256 * 2**20)
    p.add_argument("--eval-tokens", type=int, default=2**20)
    a = p.parse_args()
    if a.output.exists() or min(a.eval_tokens, a.train_tokens) < 1:
        p.error("supply a new output directory and positive token counts")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent, prefix=".corpus-") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        tokenizer = Tokenizer.from_file(str(a.wiki / "tokenizer.json"))
        if tokenizer.get_vocab_size() != 8192 or tokenizer.token_to_id("[EOS]") != 3:
            raise ValueError("unexpected tokenizer identity")
        seen = Duplicates()
        wiki(a, stage / "wikitext", tokenizer, seen)
        fineweb(a, stage / "fineweb", tokenizer, seen)
        stage.rename(a.output)
    print("published", a.output, flush=True)


if __name__ == "__main__":
    main()
