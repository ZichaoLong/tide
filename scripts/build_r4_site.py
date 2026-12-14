#!/usr/bin/env python3
"""Build the R4 release using committed lab, foundation and runq sources and a fixed input directory."""
import argparse
import hashlib
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
APP = [
    "pilotlab/__init__.py",
    "pilotlab/io.py",
    "pilotlab/models.py",
    "pilotlab/models3.py",
    "pilotlab/r4_campaign.py",
    "pilotlab/r4_resources.py",
    "pilotlab/r4_train.py",
    "pilotlab/r4_train_state.py",
    "pilotlab/r4_train_data.py",
    "pilotlab/r4_train_work.py",
    "scripts/r4_decisions.py",
    "scripts/r4_report.py",
    "scripts/r4_time.py",
]


def command(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def pinned_copy(repo, commit, names, target):
    for name, destination in names:
        f = target / destination
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(command(repo, "show", commit + ":" + name))


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def field_archive(out, revision, names):
    """The three field files and exactly their checksums, reproducible on any client."""
    folder = f"tide-r4-{revision:03d}"
    dest = out / (folder + ".tar.gz")
    contents = {name: (out / name).read_bytes() for name in names}
    contents["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in contents.items()
    ).encode()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / dest.name
        with stage.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|") as archive:
                for name, data in contents.items():
                    member = tarfile.TarInfo(folder + "/" + name)
                    member.mode, member.size = 0o644, len(data)
                    archive.addfile(member, io.BytesIO(data))
        if dest.exists() and checksum(stage) != checksum(dest):
            raise FileExistsError("现场包同名而内容不同 " + str(dest))
        stage.replace(dest)
    return dest.name


def build(a):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = command(ROOT, "rev-parse", a.project_commit + "^{commit}").decode().strip()
    foundation = command(a.foundation, "rev-parse", a.foundation_commit + "^{commit}").decode().strip()
    rq = command(a.runq, "rev-parse", a.runq_commit + "^{commit}").decode().strip()
    if not a.compatible_with and (not a.inputs or not a.spec):
        raise ValueError("initial release requires --inputs and --spec")
    frozen = "docs/evidence/r4/"
    plan = json.loads(command(ROOT, "show", project + ":" + frozen + "research.json"))
    inputs = a.inputs.resolve() if a.inputs else None
    if a.compatible_with:
        with zipfile.ZipFile(a.compatible_with) as old:
            if json.loads(old.read("site-release.json"))["batch"] != plan["batch"]:
                raise ValueError("this compatible update identifies a different frozen batch")
    else:
        approved = {"research.json", "models.json", "candidates.csv"}
        for name in sorted(approved):
            if (inputs / name).read_bytes() != command(ROOT, "show", project + ":" + frozen + name):
                raise ValueError("unauthorized input table or mismatched code revision: " + name)
        for corpus, identifier in plan["datasets"].items():
            prefix = f"data/{corpus}/"
            manifest = (inputs / prefix / "manifest.json").read_bytes()
            if manifest != command(ROOT, "show", project + ":" + frozen + corpus + "-manifest.json"):
                raise ValueError("mismatched data manifest for " + corpus)
            data = json.loads(manifest)
            if data["dataset_id"] != identifier:
                raise ValueError("unexpected corpus ID " + corpus)
            approved.add(prefix + "manifest.json")
            for name, rec in data["files"].items():
                path = inputs / prefix / name
                approved.add(prefix + name)
                if path.stat().st_size != rec["bytes"] or checksum(path) != rec["sha256"]:
                    raise ValueError("frozen data file changed: " + str(path))
        if approved != {str(f.relative_to(inputs)) for f in inputs.rglob("*") if f.is_file()}:
            raise ValueError("unexpected file in site inputs")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        app = tmp / "app"
        builder = tmp / "builder"
        bundle = tmp / "export"
        pinned_copy(ROOT, project, [(p, Path(p).name if p.startswith("scripts/") else p) for p in APP], app)
        library = (
            command(a.foundation, "ls-tree", "-r", "--name-only", foundation, "src/tide")
            .decode()
            .splitlines()
        )
        pinned_copy(a.foundation, foundation, [(p, p[4:]) for p in library if p.endswith(".py")], app)
        verifier = "import sys,json; sys.path.insert(0,sys.argv[1]); from pilotlab.r4_campaign import initial_tasks; print(json.dumps(initial_tasks(json.load(sys.stdin))))"
        declared = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-c", verifier, str(app)], input=json.dumps(plan).encode()
            )
        )
        if not a.compatible_with:
            spec = json.loads(a.spec.read_bytes())
            if spec["id"] != plan["batch"] or not spec.get("rolling") or spec["tasks"] != declared:
                raise ValueError("initial task declarations differ from the frozen design")
        site = (
            command(ROOT, "ls-tree", "-r", "--name-only", project, "scripts/remote_site")
            .decode()
            .splitlines()
        )
        names = ["scripts/pack_site.py", "docs/remote-site.md", *site]
        pinned_copy(ROOT, project, [(p, p) for p in names], builder)
        subprocess.run(
            [sys.executable, str(a.runq / "tools/package.py"), str(bundle), "--revision", rq], check=True
        )
        args = [
            sys.executable,
            str(builder / "scripts/pack_site.py"),
            "--project",
            str(app),
            *(["--coordinated"] if (builder / "scripts/remote_site/coordinator_service.py").exists() else []),
            "--runq-manifest",
            str(bundle / "release.json"),
            "--revision",
            str(a.revision),
            "--output",
            str(out),
        ]
        if a.compatible_with:
            args.extend(["--compatible-with", str(a.compatible_with.resolve())])
        else:
            args.extend(["--spec", str(a.spec.resolve()), "--inputs", str(inputs)])
        subprocess.run(args, check=True)
    update = out / f"site-update-{a.revision:03d}.pyz"
    with zipfile.ZipFile(update) as z:
        manifest = json.loads(z.read("site-release.json"))
    # Researchers on another client can read these small inputs without unzipping the corpus.
    reports = [
        "research.json",
        "models.json",
        "candidates.csv",
        *(k + "-manifest.json" for k in plan["datasets"]),
    ]
    pinned_copy(ROOT, project, [(frozen + k, k) for k in reports], out)
    service_tools = ([("docs/r4-003-start.md", "003开跑.md"), ("scripts/tide-service.py", "tide-service.py")]
                     if a.revision >= 3 else [])
    pinned_copy(
        ROOT,
        project,
        [
            ("docs/r4-field.md", "现场操作.md"),
            *service_tools,
            ("scripts/r4_report.py", "r4_report.py"),
            ("scripts/r4_time.py", "r4_time.py"),
        ],
        out,
    )
    names = [update.name, *(name for _, name in service_tools), "现场操作.md", "r4_report.py", "r4_time.py", *reports]
    if service_tools:
        names.append(field_archive(out, a.revision, [update.name, *(name for _, name in service_tools)]))
    if not a.compatible_with:
        names.extend(["site-base.zip", "base.json", "task-map.json"])
    files = [out / n for n in names]
    hashes = {p.name: {"bytes": p.stat().st_size, "sha256": checksum(p)} for p in sorted(files)}
    receipt = dict(
        schema="tide.r4.release.v1",
        batch=plan["batch"],
        lab_commit=project,
        foundation_commit=foundation,
        runq_commit=rq,
        base=manifest["base"],
        implementation=manifest["implementation"],
        revision=a.revision,
        datasets=plan["datasets"],
        initial_tasks=len(declared),
        files=hashes,
    )
    f = out / "release.json"
    f.write_text(json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    (out / "SHA256SUMS").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in hashes.items()) + f"{checksum(f)}  release.json\n"
    )
    print(f"{out}  {plan['batch']}  lab={project[:12]} base={manifest['base'][:12]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "spec"):
        p.add_argument("--" + arg, type=Path)
    for arg in ("output", "foundation", "runq"):
        p.add_argument("--" + arg, type=Path, required=True)
    for arg in ("project", "foundation", "runq"):
        p.add_argument("--" + arg + "-commit", default="HEAD")
    p.add_argument("--revision", type=int, default=1)
    p.add_argument("--compatible-with", type=Path)
    build(p.parse_args())
