"""Install the content-addressed R3 inputs from a local, uncompressed transport."""

import argparse
import hashlib
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path

from r3_efs.assets import sha


def install(archive, catalog, hashes, directory):
    directory.mkdir(parents=True, exist_ok=True)
    needed = set(hashes)
    if not needed or any(not re.fullmatch(r"[a-f0-9]{64}", h) or h not in catalog for h in needed):
        raise ValueError("invalid input object list")
    with tarfile.open(archive, "r:") as tar:
        seen = set()
        for member in tar:
            h = member.name.rsplit("/", 1)[-1]
            if h not in needed or member.name != "objects/sha256/" + h:
                continue
            if h in seen or not member.isfile() or member.size != catalog[h]["size"]:
                raise ValueError(f"invalid or duplicate archive member {member.name}")
            path = directory / h
            if path.exists():
                if path.stat().st_size != member.size or sha(path) != h:
                    raise ValueError(f"changed object {path}")
            else:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
                    tmp = Path(out.name)
                try:
                    digest = hashlib.sha256()
                    with tar.extractfile(member) as src, tmp.open("wb") as stream:
                        while block := src.read(4 << 20):
                            stream.write(block)
                            digest.update(block)
                    if digest.hexdigest() != h:
                        raise ValueError(f"checksum differs for {member.name}")
                    os.link(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            seen.add(h)
        if needed != seen:
            raise ValueError(f"archive lacks {sorted(needed - seen)}")
    return {"objects": len(seen), "bytes": sum(catalog[h]["size"] for h in seen)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "catalog", "list", "dest"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    print(
        json.dumps(
            install(
                a.archive,
                json.loads(a.catalog.read_bytes()),
                [line.split()[0] for line in a.list.read_text().splitlines()],
                a.dest,
            )
        )
    )
