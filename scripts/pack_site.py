#!/usr/bin/env python3
"""Build a project-owned base and independently installable cumulative software update."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from remote_site.task_codes import short_code
from remote_site.site_workload import project as for_site

HERE = Path(__file__).resolve().parent
SITE = HERE / "remote_site"


def wire(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def files(root):
    root = root.resolve(strict=True)
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__"))
        for d in dirs:
            if (Path(folder) / d).is_symlink():
                raise ValueError("select regular project files: " + d)
        for name in sorted(names):
            p = Path(folder) / name
            if p.is_symlink() or not p.is_file():
                raise ValueError("select regular project files: " + str(p))
            if p.suffix not in (".pyc", ".pyo"):
                yield p.relative_to(root).as_posix(), p


def zip_member(name, mode=0o644):
    member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    member.create_system = 3
    member.external_attr = (0o100000 | mode) << 16
    member.compress_type = zipfile.ZIP_DEFLATED
    return member


def archive(dest, details, entries):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        manifest = dict(schema="tide.site.package.v1", **details, files={})
        with zipfile.ZipFile(
            temp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as z:
            if details["kind"] == "program":
                z.writestr(zip_member("__main__.py"), (SITE / "install.py").read_bytes())
            for name, source in entries:
                if name in manifest["files"]:
                    raise ValueError("duplicate package path: " + name)
                sha = hashlib.sha256()
                mode = 0o644
                if isinstance(source, bytes):
                    z.writestr(zip_member("payload/" + name), source)
                    sha.update(source)
                    size = len(source)
                else:
                    mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
                    size = 0
                    with (
                        source.open("rb") as src,
                        z.open(zip_member("payload/" + name, mode), "w", force_zip64=True) as out,
                    ):
                        for chunk in iter(lambda: src.read(1024**2), b""):
                            size += len(chunk)
                            sha.update(chunk)
                            out.write(chunk)
                manifest["files"][name] = dict(
                    bytes=size, sha256=sha.hexdigest(), mode=mode
                )
            if manifest["kind"] == "program":
                app_files = {
                    name[4:]: rec["sha256"]
                    for name, rec in manifest["files"].items()
                    if name.startswith("app/")
                }
                app_sha = hashlib.sha256(wire(app_files)).hexdigest()
                manifest["application_sha256"] = app_sha
                manifest["implementation"] = manifest.get("implementation") or app_sha
            z.writestr(zip_member("site-release.json"), wire(manifest))
        if dest.exists():
            with zipfile.ZipFile(dest) as prior:
                if prior.read("site-release.json") != wire(manifest):
                    raise FileExistsError(
                        "existing filename belongs to another release: " + str(dest)
                    )
        else:
            os.link(temp, dest)
        return manifest
    finally:
        temp.unlink(missing_ok=True)


def build(args):
    out = args.output.resolve()
    src = args.project.resolve(strict=True)
    if out.is_relative_to(src) or (
        args.inputs and out.is_relative_to(args.inputs.resolve())
    ):
        raise ValueError("请把输出目录放在输入目录之外")
    out.mkdir(parents=True, exist_ok=True)
    project = list(files(src))
    compatible = None
    if args.compatible_with:
        with zipfile.ZipFile(args.compatible_with) as old:
            compatible = json.loads(old.read("site-release.json"))
        if (compatible.get("schema") != "tide.site.package.v1" or
                compatible.get("kind") != "program" or
                not compatible.get("implementation") or compatible["revision"] >= args.revision):
            raise ValueError("--compatible-with 需要同批较早修订的累计程序包")
    if args.base_manifest:
        base = json.loads(args.base_manifest.read_bytes())
        if base.get("kind") != "base" or base.get("schema") != "tide.site.package.v1":
            raise ValueError("invalid base manifest")
    elif not compatible:
        if not args.spec:
            raise ValueError("初版需要 --spec")
        spec = json.loads(args.spec.read_bytes())
        assignments = (
            json.loads(args.owners.read_bytes())
            if args.owners
            else {t["id"]: "site" for t in spec["tasks"]}
        )
        if set(assignments) != {t["id"] for t in spec["tasks"]} or not all(
            isinstance(v, str) and v for v in assignments.values()
        ):
            raise ValueError("每个任务需要一个明确归属")
        if any(
            assignments[t["id"]] != assignments[d]
            for t in spec["tasks"]
            for d in t.get("after", [])
        ):
            raise ValueError("跨站依赖需要先移交为冻结输入")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        manifest = args.runq_manifest
        if not manifest:
            subprocess.run(
                ["runq", "--json", "export", str(tmp)],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            manifest = tmp / "release.json"
        q = json.loads(manifest.read_bytes())
        artifact = manifest.parent / q["file"]
        if (
            q["file"] != f"runq-{q['commit']}.tar.gz"
            or artifact.stat().st_size != q["bytes"]
            or hashlib.sha256(artifact.read_bytes()).hexdigest() != q["sha256"]
        ):
            raise ValueError("runq artifact differs from its manifest")
        entries = [(p.name, p) for p in sorted(SITE.glob("*.py"))]
        entries.append(("SITE.md", HERE.parent / "docs/remote-site.md"))
        entries.extend(("app/" + k, p) for k, p in project)
        with tarfile.open(artifact) as t:
            if t.pax_headers.get("comment") != q["commit"]:
                raise ValueError("runq commit mismatch")
            for m in t:
                path = Path(m.name)
                if (
                    path.parts[:1] != ("runq",)
                    or ".." in path.parts
                    or not (m.isfile() or m.isdir())
                ):
                    raise ValueError("unexpected runtime package member")
                if m.isfile():
                    p = tmp / "payload" / path
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with t.extractfile(m) as source, p.open("xb") as f:
                        shutil.copyfileobj(source, f)
                    p.chmod(0o755 if m.mode & 0o111 else 0o644)
                    entries.append((m.name, p))
        subprocess.run(
            [sys.executable, "-I", "-B", SITE / "site_workload.py", "--check-runq", tmp / "payload/runq"],
            check=True,
        )
        if not args.base_manifest and not compatible:
            from remote_site.result_contract import validate_contract

            parser = "import json,sys; sys.path.append(sys.argv[1]); from runqlib.workload import parse; parse(json.load(sys.stdin))"
            def validate(workload):
                subprocess.run(
                    [sys.executable, "-I", "-B", "-c", parser, str(tmp / "payload/runq")],
                    input=wire(workload), check=True,
                )

            validate(spec)
            for task in spec["tasks"]:
                validate_contract(task.get("metadata", {}))
            for site in sorted(set(assignments.values())):
                validate(for_site(spec, assignments, site, args.implementation or "build"))
            base_entries = [
                ("workload.json", wire(spec)),
                ("owners.json", wire(assignments)),
            ]
            names = set(assignments)
            mapping = {}
            for task in spec["tasks"]:
                name = task["id"]
                short = short_code(name)
                if short in mapping or (short != name and short in names):
                    raise ValueError("short task code collides: " + short)
                mapping[short] = dict(
                    task=name,
                    site=assignments[name],
                    variants=[v["id"] for v in task["variants"]],
                )
                if short != name:
                    base_entries.append(("aliases/" + short + ".json", wire(name)))
            base_entries.append(("task-map.json", wire(mapping)))
            if args.inputs:
                base_entries.extend(("inputs/" + k, p) for k, p in files(args.inputs))
            base = archive(
                out / "site-base.zip", dict(kind="base", batch=spec["id"]), base_entries
            )
            (out / "base.json").write_bytes(wire(base))
            (out / "task-map.json").write_bytes(wire(mapping))
        digest = hashlib.sha256(wire(base)).hexdigest() if args.base_manifest or not compatible else compatible["base"]
        if compatible and digest != compatible["base"]:
            raise ValueError("所选维护程序属于另一基线")
        details = dict(
            kind="program",
            base=digest,
            batch=compatible.get("batch") if compatible else base["batch"],
            revision=args.revision,
            implementation=compatible["implementation"] if compatible else args.implementation,
            runq=q["commit"],
        )
        if args.coordinated or compatible and compatible.get("coordination") == "mount":
            if not (tmp / "payload/runq/runqlib/work_authority.py").is_file():
                raise ValueError("the mount coordinator requires a runq runtime with work_authority")
            details["coordination"] = "mount"
        dest = out / f"site-update-{args.revision:03d}.pyz"
        m = archive(dest, details, entries)
    return dict(
        base=m["base"],
        update=str(dest),
        revision=m["revision"],
        bytes=dest.stat().st_size,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path)
    p.add_argument("--project", type=Path, help="选定的小型业务程序目录")
    p.add_argument("--policy", type=Path, help="生成累计策略包，读入增补、排序、暂缓、恢复或撤项对象")
    p.add_argument("--previous-policy", type=Path, help="累加到已发布的策略包")
    p.add_argument("--site", default="site", help="策略包的所属站")
    p.add_argument("--owners", type=Path, help="可选的全批任务与站点归属 JSON")
    p.add_argument("--inputs", type=Path, help="首版大输入目录")
    p.add_argument("--base-manifest", type=Path, help="后续只读取首版 base.json")
    p.add_argument("--runq-manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--coordinated", action="store_true", help="只允许由指定挂载机派发")
    p.add_argument("--revision", type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--implementation", help="显式声明科研及恢复兼容的实现身份")
    group.add_argument("--compatible-with", type=Path, help="经科研与恢复核对，沿用该累计包的基线和实现身份")
    a = p.parse_args()
    if a.policy:
        from remote_site.policy import package_policy
        if (not a.compatible_with or any((a.spec, a.inputs, a.owners, a.implementation, a.base_manifest,
                                         a.project, a.revision, a.runq_manifest))):
            p.error("--policy 需要 --compatible-with 累计程序，可选 --previous-policy 与 --site")
        with zipfile.ZipFile(a.compatible_with) as old:
            program = json.loads(old.read("site-release.json"))
        if program.get("kind") != "program" or not program.get("batch"):
            p.error("需要含批次身份的程序包")
        previous = json.loads(a.previous_policy.read_bytes()) if a.previous_policy else None
        package = package_policy(json.loads(a.policy.read_bytes()), batch=program["batch"],
                                 baseline=program["base"], site=a.site, previous=previous)
        a.output.mkdir(parents=True, exist_ok=True)
        target = a.output / ("site-policy-%03d.json" % len(package["steps"]))
        data = wire(package)
        try:
            with target.open("xb") as f:
                f.write(data)
        except FileExistsError:
            if target.read_bytes() != data:
                p.error("同一输出文件已有不同内容")
        print(target)
        sys.exit(0)
    if (not a.project or not a.revision or a.revision < 1 or a.previous_policy or
            (a.base_manifest or a.compatible_with) and (a.spec or a.inputs or a.owners)):
        p.error("选择首版输入或已有 base.json，并给正修订号")
    print(json.dumps(build(a), ensure_ascii=False))
