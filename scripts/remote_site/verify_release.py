"""Explicit, full content verification on the installed shared volume."""

import hashlib
import json


def verify_tree(directory, expected):
    wire = (directory / "site-release.json").read_bytes()
    if hashlib.sha256(wire).hexdigest() != expected:
        raise ValueError(f"release manifest differs: {directory.name}")
    manifest = json.loads(wire)
    if json.loads((directory / "identity.json").read_bytes()) != {
        k: v for k, v in manifest.items() if k != "files"
    }:
        raise ValueError(f"release identity differs: {directory.name}")
    for name, rec in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != rec["bytes"]:
            raise ValueError(f"release size or kind differs: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != rec["sha256"]:
            raise ValueError(f"release content differs: {name}")
    return len(manifest["files"])
