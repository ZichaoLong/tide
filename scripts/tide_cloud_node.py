"""Materialize a frozen R3 input from its verified bytes."""
import base64
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
from tide_portable import ident, read, relative, require, sha, write
ROOT = Path(__file__).resolve().parent

def hydrate(area, obs, descriptor, *, bases=None, resolve_blob=None):
    base = relative(bases or ROOT / "bases", descriptor["source"])
    supplied = descriptor.get("base_manifest")
    manifest = supplied if supplied is not None else read(base / "base.json")
    require(manifest["identity"] == descriptor["source"], "frozen base identity differs")
    target = area / "frozen"
    if (target / "freeze.json").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    files, paths = dict(manifest["files"]), dict(manifest["paths"])
    cache = area.parents[1] / "objects"
    cache.mkdir(parents=True, exist_ok=True)

    def blob(record):
        if resolve_blob is not None:
            return resolve_blob(record)
        h = record["sha256"]
        require(len(h) == 64 and all(c in "0123456789abcdef" for c in h), "invalid object digest")
        dest = cache / h
        with (cache / (h + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not dest.exists():
                src = obs / "inputs/objects" / h
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
                    tmp = Path(temp.name)
                    try:
                        with src.open("rb") as stream:
                            shutil.copyfileobj(stream, temp, 2**20)
                        temp.flush()
                        require(tmp.stat().st_size == record["size"] and sha(tmp) == h,
                                "cloud input body differs: " + h)
                        os.replace(tmp, dest)
                    finally:
                        tmp.unlink(missing_ok=True)
            require(dest.stat().st_size == record["size"], "cached object length differs")
        return dest

    def install(name, src):
        dest = relative(target, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                os.link(src, dest)
            except OSError:
                shutil.copyfile(src, dest)

    for name, record in files.items():
        local = relative(base, name)
        install(name, local if local.is_file() else blob(record))
    for old, item in descriptor["references"].items():
        name = item["name"]
        if "bytes" in item:
            dest = relative(target, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(base64.b64decode(item["bytes"], validate=True))
            require(sha(dest) == item["sha256"], "bound auxiliary evidence differs")
        else:
            install(name, blob(item))
        paths[old] = name
        files[name] = {k: item[k] for k in ("sha256", "size")}
    key = ident(descriptor["task"])
    taskfile = relative(target, "tasks/" + key + ".json")
    taskfile.parent.mkdir(parents=True, exist_ok=True)
    taskfile.write_bytes(base64.b64decode(descriptor["task_bytes"], validate=True))
    require(sha(taskfile) == descriptor["fingerprint"], "frozen task bytes changed in transport")
    paths[descriptor["original_path"]] = "tasks/" + key + ".json"
    files[paths[descriptor["original_path"]]] = {"sha256": descriptor["fingerprint"], "size": taskfile.stat().st_size}
    if descriptor.get("resume"):
        install("runtime-endpoint.pt", blob(descriptor["resume"]))
    write(target / "freeze.json", {"schema": "tide-portable/v1", "files": files, "paths": paths,
                                   "roots": manifest["roots"], "tasks": {key: {
                                       "path": "tasks/" + key + ".json", "fingerprint": descriptor["fingerprint"]}}})
    return target
