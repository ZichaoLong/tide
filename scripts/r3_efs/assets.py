"""Client-side, content-verified inputs for the offline R3 handoff."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

PREFIX = "tide-learning-lab/production/r3-20261128/objects/sha256/"
IMAGE_NAME = "l00580095-torch2.10-cann9.1-r1-arm64"
IMAGE_DIGEST = "sha256:99442d9e494fd9b7c7dd0c666c2598bcd076cf3084429a5f0967d4b6b1472c7f"


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


class Objects:
    def __init__(self, directory, cache):
        self.directory = directory
        self.cache = cache
        self.catalog = {}
        self.paths = {}

    def add(self, digest, size, role, source=None):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or size <= 0:
            raise ValueError(f"invalid {role} object {digest}")
        row = self.catalog.setdefault(digest, {"size": size, "roles": []})
        if row["size"] != size:
            raise ValueError(f"inconsistent object length {digest}")
        if role not in row["roles"]:
            row["roles"].append(role)
        if source and Path(source).is_file():
            self.paths[digest] = Path(source)

    def materialize(self, digest):
        row = self.catalog[digest]
        dest = self.directory / digest
        if not dest.exists():
            local = self.paths.get(digest, self.cache / digest)
            if local.is_file():
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    shutil.copyfile(local, tmp)
                    if tmp.stat().st_size != row["size"] or sha(tmp) != digest:
                        raise ValueError(f"invalid local input {digest}")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                # Offline handoff programs also import read/sha from this module.
                if __package__ == "scripts.r3_efs":
                    from ..archive_obs import download
                else:
                    from archive_obs import download
                download("east:/" + PREFIX + digest, dest, digest, row["size"])
                return
        if dest.stat().st_size != row["size"] or sha(dest) != digest:
            raise ValueError(f"archive object verification failed {digest}")

    def fetch(self, workers=6):
        self.directory.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(self.materialize, sorted(self.catalog)):
                pass


def retained(control, calibration, objects):
    state = read(control / "state.json")
    for row in state["retries"].values():
        r = row["resume"]
        objects.add(r["sha256"], r["size"], "native_resume")
    for path in (control / "consolidation/failed-attempts").glob("*.json"):
        for r in read(path)["checkpoints"].values():
            objects.add(r["sha256"], r["size_bytes"], "native_crash", r["local"])
    endpoints = read(calibration / "dispatch.json")["endpoints"]
    for group in endpoints.values():
        for rec in group.values():
            for r in rec["checkpoints"]:
                h = r["sha256"]
                proof = read(control / "regional-objects" / (h + ".json"))
                if proof["verified_sha256"] != h:
                    raise ValueError("unverified rank " + h)
                objects.add(h, proof["size"], "calibrated_rank")
    saved = {}
    for path in (control / "consolidation/paused-ranks").glob("*.json"):
        entry = read(path)
        key = entry["binding"] + "/" + entry["case"]
        saved[key] = entry["resume_record"]
        for r in entry["ranks"]:
            objects.add(r["sha256"], r["size"], "paused_rank")
    for entry in read(control / "local-retirement-20261130/verified.json")["segments"].values():
        key = entry["binding"] + "/" + entry["case"]
        # The last local pause may have a newer verified generation of this same case.
        saved[key] = entry["resume"]
    for key, entry in read(control / "stage-a-only-20261130/calibration-pause.json").items():
        claim = read(calibration / "dispatch.json")["claims"][key]
        binding, case = claim["binding"], claim["case"]
        record = read(calibration / "local/models" / binding / "out" / case / "resume.json")
        h = entry["checkpoint_sha256"]
        if record["tokens"] != entry["saved_tokens"] or [r["sha256"] for r in record["ranks"]] != [h]:
            raise ValueError("last local calibration pause changed")
        saved[binding + "/" + case] = record
    for rec in saved.values():
        for r in rec["ranks"]:
            h = r["sha256"]
            if h not in objects.catalog:
                source = objects.cache / h
                objects.add(h, source.stat().st_size, "paused_rank", source)
    for task in read(control / "completion-plan.json")["tasks"]:
        if task["phase"] == "b" and task["state"] == "completed":
            cp = read(state["accepted"][task["fingerprint"]]["result_path"])["checkpoint"]
            objects.add(cp["sha256"], cp["size_bytes"], "completed_native")
    for r in read(control / "data-objects.json"):
        objects.add(r["sha256"], r["size"], "data", r["path"])
    return saved
