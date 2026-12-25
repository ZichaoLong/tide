#!/usr/bin/env python3
"""Build an R4 or R5 release using committed lab, foundation and runq sources and a fixed input directory."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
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


R5_APP = [
    *APP,
    "pilotlab/r5_models.py",
    "pilotlab/r5_execution.py",
    "pilotlab/r5_campaign.py",
    "pilotlab/r5_sampling.py",
    "pilotlab/local_moe.py",
    "pilotlab/r5_diagnostics.py",
    "pilotlab/r5_sources.py",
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


def initial_r5_archive(out):
    """Keep the field delivery stable and separate from the numbered build components."""
    names = ("site-base.zip", "tide-r5.pyz", "现场操作.md", "tide-return.pyz")
    sums = "".join(f"{checksum(out / name)}  {name}\n" for name in names).encode()
    dest = out / "tide-r5.zip"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / dest.name
        with zipfile.ZipFile(stage, "x") as archive:
            for name in (*names, "SHA256SUMS"):
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                if name == "SHA256SUMS":
                    archive.writestr(info, sums)
                else:
                    info.file_size = (out / name).stat().st_size
                    with archive.open(info, "w") as target, (out / name).open("rb") as source:
                        shutil.copyfileobj(source, target, length=1024**2)
        if dest.exists() and checksum(stage) != checksum(dest):
            raise FileExistsError("请为新冻结批次选择独立打包目录")
        stage.replace(dest)
    return dest.name


def field_installer(dest, program, entry, service, card, *, permissions=None, io_tool=None, extras=None):
    """Make one deterministic, self-installing field delivery around the pinned program."""
    contents = {
        "__main__.py": entry,
        "tide_service.py": service,
        "开跑.md": card,
        "program.pyz": program.read_bytes(),
    }
    if permissions is not None:
        contents["tide-perms.py"] = permissions
    if io_tool is not None:
        contents["tide-io.py"] = io_tool
    contents.update(extras or {})
    sums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    contents["sha256.json"] = json.dumps(sums, ensure_ascii=False, sort_keys=True).encode()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        with zipfile.ZipFile(stage, "w") as archive:
            for name, data in contents.items():
                member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED)
        if dest.exists() and checksum(stage) != checksum(dest):
            raise FileExistsError("现场安装包同名而内容不同 " + str(dest))
        stage.replace(dest)


def build(a):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = command(ROOT, "rev-parse", a.project_commit + "^{commit}").decode().strip()
    foundation = command(a.foundation, "rev-parse", a.foundation_commit + "^{commit}").decode().strip()
    rq = command(a.runq, "rev-parse", a.runq_commit + "^{commit}").decode().strip()
    if getattr(a, "executor_only", False) and not a.compatible_with:
        raise ValueError("--executor-only requires --compatible-with")
    if not a.compatible_with and (not a.inputs or not a.spec):
        raise ValueError("initial release requires --inputs and --spec")
    r5 = getattr(a, "r5", False)
    policy_path = getattr(a, "r5_policy", None)
    if policy_path and not (r5 and a.compatible_with and a.revision >= 28):
        raise ValueError("--r5-policy requires an R5 cumulative update (028 or newer)")
    if r5 and a.revision in (28, 29, 30, 31) and not policy_path:
        raise ValueError("028/029/030/031 include the registered J policy, supply --r5-policy")
    if r5 and a.revision < 10:
        raise ValueError("R5 starts with coordinator revision 10")
    frozen = "docs/evidence/r5/" if r5 else "docs/evidence/r4/"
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
        pinned_copy(
            ROOT,
            project,
            [(p, Path(p).name if p.startswith("scripts/") else p) for p in (R5_APP if r5 else APP)],
            app,
        )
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
            *(
                ["--coordinated"]
                if (builder / "scripts/remote_site/coordinator_service.py").exists()
                else []
            ),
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
            if manifest["runq"] != rq or json.loads(z.read("payload/runq/.runq-release.json"))["commit"] != rq:
                raise ValueError("the delivered runq does not match the selected commit")
            if r5 and a.revision >= 21:
                sources = runpy.run_path(str(app / "pilotlab/r5_sources.py"))
                current_source = sources["checked_source"](manifest)
                if a.compatible_with:
                    with zipfile.ZipFile(a.compatible_with) as old:
                        prior = json.loads(old.read("site-release.json"))
                    if not sources["can_restore"](sources["checked_source"](prior), current_source):
                        raise ValueError("R5 checkpoint source has no approved migration")
            if getattr(a, "executor_only", False) or (r5 and a.revision >= 21):
                skill = z.read("payload/runq/skills/use-runq/SKILL.md")
                if skill != command(a.runq, "show", rq + ":skills/use-runq/SKILL.md"):
                    raise ValueError("embedded use-runq and selected runq differ")
                if getattr(a, "executor_only", False) and a.compatible_with:
                    with zipfile.ZipFile(a.compatible_with) as old:
                        prior = json.loads(old.read("site-release.json"))
                    if any(prior[k] != manifest[k] for k in ("base", "batch", "implementation", "application_sha256")):
                        raise ValueError("executor update cannot change frozen training code or data")
        if a.revision >= 8 and not r5:
            # Check against the report shipped in this exact application revision.
            report = runpy.run_path(str(app / "r4_report.py"))
            if (
                manifest["batch"],
                manifest["base"],
                manifest["implementation"],
                report["program_source"](manifest),
            ) != (
                report["FIELD_BATCH"],
                report["FIELD_BASE"],
                report["FIELD_IMPLEMENTATION"],
                report["TILED_SOURCE"],
            ):
                raise ValueError("unapproved R4 base, contract or model implementation")
    # Researchers on another client can read these small inputs without unzipping the corpus.
    reports = [
        "research.json",
        "models.json",
        "candidates.csv",
        *(k + "-manifest.json" for k in plan["datasets"]),
    ]
    pinned_copy(ROOT, project, [(frozen + k, k) for k in reports], out)
    if r5:
        pinned_copy(ROOT, project, [("docs/r5-field.md", "现场操作.md")], out)
        helper = io.BytesIO()
        with zipfile.ZipFile(helper, "w") as archive:
            archive.writestr(zipfile.ZipInfo("r5_sources.py"),
                             command(ROOT, "show", project + ":pilotlab/r5_sources.py"),
                             compress_type=zipfile.ZIP_DEFLATED)
            for src, dest in [("r5_return", "__main__"), ("r4_small", "r4_small"), ("remote_site/r5_groups","r5_groups")]:
                archive.writestr(
                    zipfile.ZipInfo(dest + ".py"),
                    command(ROOT, "show", project + ":scripts/" + src + ".py"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        (out / "tide-return.pyz").write_bytes(helper.getvalue())
        names = ["现场操作.md", "tide-return.pyz", *reports]
    else:
        pinned_copy(
            ROOT,
            project,
            [
                ("docs/r4-field.md", "现场操作.md"),
                ("scripts/r4_report.py", "r4_report.py"),
                ("scripts/r4_time.py", "r4_time.py"),
            ],
            out,
        )
        names = ["现场操作.md", "r4_report.py", "r4_time.py", *reports]
    delivery = {}
    if a.revision >= 3:
        component = out / "components" / update.name
        component.parent.mkdir(exist_ok=True)
        if component.exists() and checksum(component) != checksum(update):
            raise FileExistsError("累计程序同号而内容不同 " + str(component))
        update.replace(component)
        update = component
        installer = out / ("tide-r5.pyz" if r5 else f"tide-r4-{a.revision:03d}.pyz")
        card = command(
            ROOT, "show", project + (":docs/r5-field.md" if r5 else f":docs/r4-{a.revision:03d}-start.md")
        )
        perms = command(ROOT, "show", project + ":scripts/tide-perms.py") if a.revision >= 5 else None
        io_tool = None
        if command(ROOT, "ls-tree", "--name-only", project, "--", "scripts/tide_r4_io.py"):
            io_tool = command(ROOT, "show", project + ":scripts/tide_r4_io.py")
        extra = {}
        if policy_path:
            sys.path.insert(0, str(ROOT))
            from scripts.remote_site.policy import validate
            extra["research-policy.json"] = policy_path.read_bytes()
            policy = json.loads(extra["research-policy.json"])
            validate(policy, batch=manifest["batch"], baseline=manifest["base"], site="site")
            if a.revision in (28, 29, 30, 31):
                registry = json.loads(command(ROOT, "show", project + ":" + frozen + "j-study.json"))
                if policy["sha256"] != registry["policy_sha256"]:
                    raise ValueError("policy does not match the registered J tasks")
        field_installer(
            installer,
            update,
            command(ROOT, "show", project + ":scripts/r4_field_install.py"),
            command(ROOT, "show", project + ":scripts/tide-service.py"),
            card,
            permissions=perms,
            io_tool=io_tool,
            extras={
                **extra,
                "tide-now.py": command(ROOT, "show", project + ":scripts/tide_now.py"),
                "tide-return.pyz": helper.getvalue(),
            }
            if r5
            else None,
        )
        names.append(installer.name)
        delivery = dict(field_installer=installer.name, program=update.relative_to(out).as_posix())
        if policy_path:
            delivery["policy_sha256"] = policy["sha256"]
    names.append(update.relative_to(out).as_posix())
    if not a.compatible_with:
        names.extend(["site-base.zip", "base.json", "task-map.json"])
        if r5:
            names.append(initial_r5_archive(out))
    hashes = {
        name: {"bytes": (out / name).stat().st_size, "sha256": checksum(out / name)}
        for name in sorted(names)
    }
    receipt = dict(
        schema="tide.r5.release.v1" if r5 else "tide.r4.release.v1",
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
        **delivery,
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
    p.add_argument("--r5", action="store_true")
    p.add_argument("--r5-policy", type=Path, help="累计升级时一并应用的 R5 研究策略")
    p.add_argument("--revision", type=int, default=1)
    p.add_argument("--compatible-with", type=Path)
    p.add_argument("--executor-only", action="store_true", help="verify the runq skill and require unchanged application bytes")
    build(p.parse_args())
