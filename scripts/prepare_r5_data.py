"""Extend the pinned R4 pool. Old holdouts are never re-labelled as new evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from prepare_r4_data import Duplicates, Split, digest, finalize


def prepare(base, shards, dest, train_mi):
    if digest(base) != "2e06bf466b1edcabc6506f2be7353a6eaf91fb67006d7a1be779652cc7225eb4":
        raise ValueError("use the frozen R4 base")
    with zipfile.ZipFile(base) as archive:
        for name in archive.namelist():
            if name.startswith("payload/inputs/data/"):
                path = dest / name.removeprefix("payload/inputs/data/")
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as a, path.open("wb") as b:
                    shutil.copyfileobj(a, b)
    root = dest / "fineweb"
    prev = json.loads((root / "manifest.json").read_bytes())
    source = prev["source"]
    if shards.parents[1].name != source["revision"]:
        raise ValueError("unexpected FineWeb revision")
    tok = dest / "wikitext/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok))
    seen = Duplicates()
    for part in ("selection", "confirmation"):
        w = dest / "wikitext"
        tokens = np.memmap(w / f"{part}.tokens.bin", mode="r", dtype="<u2")
        for a, b in np.load(w / f"{part}.documents.npy"):
            seen.admit(tokenizer.decode(tokens[a:b].tolist(), skip_special_tokens=True))
    indexed = {}
    for part in prev["splits"]:
        for line in (root / f"{part}.documents.jsonl").open():
            item = json.loads(line)
            indexed[item["shard"], item["row"]] = item["id"]
    cursor = [0] * len(source["shards"])
    streams = [
        iter(
            pq.ParquetFile(shards / key).iter_batches(
                batch_size=128, columns=["id", "url", "text"], use_threads=False
            )
        )
        for key in source["shards"]
    ]
    # Rebuild the overlap index against every prior accepted article in admission order.
    while indexed:
        progressed = False
        for i, chunks in enumerate(streams):
            if cursor[i] >= source["scanned"][str(i)]:
                continue
            progressed = True
            for row in next(chunks).to_pylist():
                key = indexed.pop((i, cursor[i]), None)
                if key is not None and seen.admit(row["text"]) != key:
                    raise ValueError(f"prior article differs at {i}/{cursor[i]}")
                cursor[i] += 1
        if not progressed:
            raise ValueError("incomplete overlap index")
    print("verified R4 source overlap index", cursor, flush=True)
    (root / "manifest.json").unlink()
    (root / "tokenizer.json").unlink()
    train = Split.__new__(Split)
    train.root, train.name = root, "train"
    train.offsets = np.load(root / "train.documents.npy").tolist()
    train.count = prev["splits"]["train"]["token_count"]
    train.tokens = (root / "train.tokens.bin").open("ab")
    train.ids = (root / "train.documents.jsonl").open("a")
    splits = {k: Split(root, k) for k in ("selection", "confirmation", "reserve")}
    splits["train"] = train
    goals = {key: (train_mi if key == "train" else 1) * 2**20 for key in splits}
    while any(splits[k].effective < n for k, n in goals.items()):
        for i, chunks in enumerate(streams):
            texts, rows = [], []
            for row in next(chunks).to_pylist():
                n = cursor[i]
                cursor[i] += 1
                host = (urlsplit(row["url"]).hostname or "").lower().removeprefix("www.")
                bucket = hashlib.sha256(("r4-site-1/" + host).encode()).digest()[3]
                key = (
                    "selection"
                    if bucket < 6
                    else "confirmation"
                    if bucket < 9
                    else "reserve"
                    if bucket < 12
                    else "train"
                )
                if not host or splits[key].effective >= goals[key]:
                    continue
                tag = seen.admit(row["text"])
                if tag:
                    rows.append((key, dict(id=tag, host=host, shard=i, row=n, source_id=row["id"])))
                    texts.append(row["text"])
            for (key, meta), seq in zip(rows, tokenizer.encode_batch(texts, add_special_tokens=False)):
                if splits[key].effective < goals[key]:
                    splits[key].append(seq.ids + [3], meta)
        if cursor[0] % 2048 == 0:
            print("new effective targets", {k: s.effective for k, s in splits.items()}, flush=True)
    provenance = {k: source[k] for k in ("corpus", "revision", "shards", "dedup", "order")}
    provenance.update(
        parent=prev["dataset_id"],
        prefix_tokens=prev["splits"]["train"]["effective_tokens"],
        scanned=cursor,
        split="R4 host buckets 0..5 dev, 6..8 confirmation, 9..11 reserve, others train. New holdouts after R4 scan.",
    )
    spec = finalize(root, splits, tok, provenance)
    print("sealed", spec["dataset_id"], {k: v["effective_tokens"] for k, v in spec["splits"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("shards", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train-mi", type=int, default=512, choices=(512, 1024))
    a = p.parse_args()
    if a.output.exists():
        p.error("output already exists")
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "data"
        prepare(a.base, a.shards, stage, a.train_mi)
        stage.rename(a.output)
