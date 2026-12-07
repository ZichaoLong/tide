"""Package the c945 controller, result verifier and target 910B device and image checks."""
import hashlib
import gzip
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import zipfile

from r3_efs.assets import read, sha
from r3_efs.sites import BASE, INDEPENDENT, MODEL


HERE = Path(__file__).resolve().parent
MODULE = "tools/runq/runqlib/cloud_devices.py"
PLACEMENT = "tools/runq/runqlib/placement.py"
PLACEMENT_SHA = "628b9e2b000c603da2d9e0265a3d6517fab6f18f6efb6707bb556e55557adfa9"
ADAPTER = HERE / "vendor/runq-910b/cloud_devices.py"
PIN = {
    "upstream": "ZichaoLong/runq",
    "commit": "b9fc0e83a795f5d855e2f5596420cec9d71c6b25",
    "path": "runqlib/cloud_devices.py",
    "before_sha256": "f268a801757e38552991e9bef560d2fcb1d8b6e8e801adcbc1c5f80900f5bd97",
    "upstream_sha256": "be9758fa605a7df99d9bca4590617b042e44c5cca4807b2de036a9e4176dc136",
    "sha256": "31c4bc337dfb778ac0ca5a4ec3dbc3edc669a9009ce39f53ba7750154e97edc6",
}


def adapter(catalog):
    if catalog["files"][MODULE]["sha256"] != PIN["before_sha256"] or sha(ADAPTER) != PIN["sha256"]:
        raise ValueError("the frozen runq or the reviewed device adapter differs from its pin")
    return ADAPTER


def ready_placement(source):
    """Adapt only the pinned private runq; resolve queued admission inside its placement transaction."""
    from r3_efs.target_placement import QUEUE_GRACE_SECONDS, RETURN_REASON

    plan = b"        group = self.backfill.plan(job, boards, new_boards)"
    expiry = b'            if spec.get("deadline") and self.now >= spec["deadline"]:'
    if source.count(plan) != 1 or source.count(expiry) != 1:
        raise ValueError("unexpected frozen runq admission code")
    current_group = '''        meta = spec.get("metadata") or {}
        if meta.get("tide_claim") == "ready":
            if host_wait:
                return host_wait
            slots = {(p["card"], p["physical"]) for p in meta["slots"]}
            for board in boards:
                board.chips = [slot for slot in board.chips if (board.id, slot[0]) in slots
                               and (not meta.get("start_empty") or
                                    not (slot[2].residents_at(self.now) or slot[2].external))]
            group = self.backfill.choose(job, boards, new_boards, self.now)
        else:
            group = self.backfill.plan(job, boards, new_boards)'''
    # A rejected pre-launch grant can return to queued. Nothing in starting
    # or running can expire via this transaction.
    expire_queued = f'''            if ((spec.get("metadata") or {{}}).get("tide_claim") == "ready"
                    and row["started"] is None and self.now - row["requested"] >= {QUEUE_GRACE_SECONDS}):
                self.db.execute("UPDATE jobs SET state='cancelled',finished=?,reason=? WHERE id=? AND state='queued' AND started IS NULL",
                                (self.now, {RETURN_REASON!r}, job["id"]))
                event(self.db, job["id"], "admission_expired", row["reason"])
                continue
'''
    return source.replace(plan, current_group.encode()).replace(expiry, expire_queued.encode() + expiry)


def packaged_runq(manifest):
    """Import the verified maflow export into the next immutable program."""
    info = read(manifest)
    commit = info["commit"]
    name = f"runq-{commit}.tar.gz"
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit) or info["file"] != name:
        raise ValueError("invalid runq release identity")
    archive = manifest.parent / name
    body = archive.read_bytes()
    if len(body) != info["bytes"] or hashlib.sha256(body).hexdigest() != info["sha256"]:
        raise ValueError("runq release checksum or size mismatch")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as stream:
        if stream.pax_headers.get("comment") != commit:
            raise ValueError("runq archive commit differs from the release manifest")
        for member in stream:
            path = Path(member.name)
            if path.parts[:1] != ("runq",) or ".." in path.parts or not (member.isdir() or member.isfile()):
                raise ValueError("unexpected runq package member")
            if member.isfile():
                files["tools/" + path.as_posix()] = stream.extractfile(member).read()
    required = ("launcher.py", "runq", "runqlib/admission.py", "runqlib/cloud_devices.py", "runqlib/work_controller.py")
    if any("tools/runq/" + name not in files for name in required):
        raise ValueError("expected a complete physical-admission and workload runtime")
    identity = {k: info[k] for k in ("commit", "sha256", "bytes")}
    files["tools/runq/.maflow-release.json"] = (json.dumps(identity, sort_keys=True) + "\n").encode()
    return info, files


def build_device_update(release, output, *, revision=None, runq_manifest=None):
    if sha(release / "release.json") != BASE:
        raise ValueError("this device update requires the c9456142f2f5 field release")
    catalog = read(release / "release.json")
    files = {}
    if runq_manifest is not None:
        if revision is None or revision <= 7:
            raise ValueError("select a new cumulative revision for a new runq")
        package, files = packaged_runq(Path(runq_manifest))
    else:
        for name, rec in catalog["files"].items():
            if name.startswith("tools/runq/"):
                path = release / name
                if sha(path) != rec["sha256"]:
                    raise ValueError("changed frozen tool: " + name)
                files[name] = path.read_bytes()
        files[MODULE] = adapter(catalog).read_bytes()
    files["controller.py"] = (HERE / "tide_efs.py").read_bytes()
    original = release / "job.py"
    if sha(original) != catalog["files"]["job.py"]["sha256"]:
        raise ValueError("the original job.py differs from the frozen release")
    files["base-job.py"] = original.read_bytes()
    files["public-job.py"] = (HERE / "r3_window_public_job.py").read_bytes()
    for name in ("node", "execution", "dispatch", "exchange", "planning", "policy", "simulation", "sites", "study", "ledger", "hbm", "probe_wait", "capacity", "oom_review", "offline", "operators", "assets", "k1_trial", "confirmations", "target_placement"):
        key = f"r3_efs/{name}.py"
        files[key] = (HERE / key).read_bytes()
    guide = "r3-c945-site.md" if revision is not None else "r3-split-site.md"
    files["FIELD-GUIDE.md"] = (HERE.parent / "docs" / guide).read_bytes()
    if revision is not None:
        files["FIELD-GUIDE.md"] = re.sub(rb"tide-r3-c945-update-[0-9]+\.py",
                                         f"tide-r3-c945-update-{revision:03d}.py".encode(), files["FIELD-GUIDE.md"])
    files["results.py"] = (HERE / "tide_efs_results.py").read_bytes()
    files["checkpoints.py"] = (HERE / "tide_efs_checkpoints.py").read_bytes()
    files["tide_calibration_rules.py"] = (HERE / "tide_calibration_rules.py").read_bytes()
    files["tide_segmented_worker.py"] = (HERE / "tide_segmented_worker.py").read_bytes()
    files["tide_worker_profile.py"] = (HERE / "tide_worker_profile.py").read_bytes()
    files["runtime_migration3.py"] = (HERE.parent / "pilotlab/runtime_migration3.py").read_bytes()
    for name in ("tide_calibration_plan.py", "tide_portable.py"):
        source = release / "worker" / name
        if sha(source) != catalog["files"]["worker/" + name]["sha256"]:
            raise ValueError("changed frozen calibration dependency: " + name)
        files[name] = source.read_bytes()
    files["r3_window_recovery_proof.py"] = (HERE / "r3_window_recovery_proof.py").read_bytes()
    # Sort only after runq admits the whole group. Its rank receipts and actual devices
    # then use the same order as the local per-rank capacity measurements.
    if runq_manifest is None:
        source = files[PLACEMENT]
        before = b'        lease = placements[0]["lease"] if placements else None'
        if hashlib.sha256(source).hexdigest() != PLACEMENT_SHA or source.count(before) != 1:
            raise ValueError("unexpected frozen placement code")
        order_ranks = (b'        if placements and json.loads(job["command"])["env"].get("TIDE_R3_SITE") == "local-npu":\n'
                       b'            placements = sorted(placements, key=lambda slot: slot["physical"])\n')
        files[PLACEMENT] = source.replace(before, order_ranks + before)
        if revision is not None and revision >= 7:
            files[PLACEMENT] = ready_placement(files[PLACEMENT])
    files["__main__.py"] = (HERE / "r3_window_device_entry.py").read_bytes()
    if revision is not None:
        files["c945-launcher.py"] = (HERE / "r3_c945_job.py").read_bytes()
    receipt = dict(schema="tide-r3-device-runtime/v1", release=BASE,
                   base_runq=catalog["runq"]["commit"], adapter=PIN, local_npu_model=MODEL, protocol=INDEPENDENT,
                   target_910b_ops=True, target_hbm=True,
                   files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    if runq_manifest is not None:
        receipt.update(base_runq=package["commit"], adapter={"upstream":"ZichaoLong/runq",**package})
    if revision is not None:
        receipt.update(k1_trial=revision >= 5, program_revision=revision, ledger_format=1, entry_sha256=receipt["files"]["c945-launcher.py"])
    if receipt.get('k1_trial'):
        from r3_efs.k1_trial import WORKERS
        if any(receipt['files'][name] != h for name,h in WORKERS.items()):
            raise ValueError('K1 分块方案与实际入包的 worker 身份不符')
    files["runtime.json"] = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        archive = Path(temp) / "runtime.pyz"
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, data in sorted(files.items()):
                # Shared copies made from the same source have stable bytes and filenames.
                entry = zipfile.ZipInfo(name)
                entry.external_attr = 0o600 << 16
                bundle.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        digest = sha(archive)
        dest = output / f"tide-r3-offline-{digest[:12]}.pyz"
        try:
            os.link(archive, dest)
        except FileExistsError:
            if sha(dest) != digest:
                raise ValueError("existing device update differs: " + str(dest))
        return dict(file=str(dest), bytes=dest.stat().st_size, sha256=digest, release=BASE)


def direct_package(release, bundle, destination):
    """Ship a plain Python runtime and the complete c945 release, leaving the ledger and objects in place."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    prefix = "r3-job-06/"
    catalog_body = (release / "release.json").read_bytes()
    catalog = json.loads(catalog_body)

    def add(archive, name, body, mode=0o644):
        info = tarfile.TarInfo(name)
        info.size, info.mode = len(body), mode
        archive.addfile(info, io.BytesIO(body))

    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "update"
        with zipfile.ZipFile(bundle) as program, staged.open("wb") as stream:
            index = program.read("runtime.json")
            spec = json.loads(index)
            if hashlib.sha256(catalog_body).hexdigest() != spec["release"] or spec["release"] != BASE:
                raise ValueError("the runtime and release directory must both belong to c945")
            launcher = (HERE / "r3_window_plain_job.py").read_bytes().replace(
                b"@RUNTIME_INDEX_SHA256@", hashlib.sha256(index).hexdigest().encode())
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=5) as compressed, \
                    tarfile.open(fileobj=compressed, mode="w|") as archive:
                for name, rec in sorted(catalog["files"].items()):
                    source = release / name
                    body = source.read_bytes()
                    if len(body) != rec["size"] or hashlib.sha256(body).hexdigest() != rec["sha256"]:
                        raise ValueError("changed c945 release file " + name)
                    add(archive, prefix + "base/" + name, body, 0o755 if source.stat().st_mode & 0o100 else 0o644)
                add(archive, prefix + "base/release.json", catalog_body)
                for name, expected in sorted(spec["files"].items()):
                    body = program.read(name)
                    if hashlib.sha256(body).hexdigest() != expected:
                        raise ValueError("changed field program " + name)
                    add(archive, prefix + name, body)
                add(archive, prefix + "runtime.json", index)
                add(archive, prefix + "job.py", launcher)
                # Publish the public entry last, after all versioned dependencies.
                add(archive, "releases/r3-efs-v6/job.py", launcher)
        digest = sha(staged)
        sidecar = Path(tmp) / "checksum"
        sidecar.write_text(f"{digest}  {destination.name}\n")
        for src, dst in ((staged, destination), (sidecar, destination.with_name(destination.name + ".sha256"))):
            try:
                os.link(src, dst)
            except FileExistsError:
                if sha(src) != sha(dst):
                    raise ValueError(f"已有不同的交付文件 {dst}")
    return dict(file=str(destination), bytes=destination.stat().st_size, sha256=digest)


def full_package(root, bundle, destination):
    """Include just the frozen inputs, fresh run manifest and executable field release."""
    from r3_window_target import RELEASE, archive_members, package

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp)
        patch = staging / "programs.tar.gz"
        direct_package(root / RELEASE, bundle, patch)
        programs = staging / "programs"
        with tarfile.open(patch) as archive:
            archive.extractall(programs, filter="data")
        installed = programs / "r3-job-06"
        # Use the full versioned base once. The conventional entry and CLI helpers
        # are also available at the paths used on the mounted client.
        entries = {h.name: (h, src, digest) for h, src, digest in archive_members(root)
                   if not h.name.startswith(RELEASE.as_posix() + "/")}
        aliases = {"TARGET-GUIDE.md": installed / "FIELD-GUIDE.md",
                   str(RELEASE / "checkpoints.py"): installed / "checkpoints.py",
                   str(RELEASE / "CHECKPOINTS.md"): installed / "base/CHECKPOINTS.md"}
        aliases.update({p.relative_to(programs).as_posix(): p for p in programs.rglob("*") if p.is_file()})
        for name, src in aliases.items():
            head = tarfile.TarInfo(name)
            head.mode = 0o755 if os.access(src, os.X_OK) else 0o644
            head.size = src.stat().st_size
            entries[name] = (head, src, sha(src))
        for head, _, _ in entries.values():
            head.mode |= 0o444
        return package(root, destination, members=[entries[k] for k in sorted(entries)])
