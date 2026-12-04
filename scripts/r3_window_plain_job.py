"""Run the c945 R3 batch from the installed job.py or a ModelArts code directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import zipfile

DIRECTORY = "r3-job-06"
INDEX_SHA256 = "@RUNTIME_INDEX_SHA256@"


def digest(body):
    return hashlib.sha256(body).hexdigest()


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--results", action="store_true")
    parser.add_argument("--check-dir", type=Path)
    parser.add_argument("--merge-results", type=Path, nargs=2)
    parser.add_argument("--devices", action="store_true")
    image_check = parser.add_mutually_exclusive_group()
    image_check.add_argument("--check-image", action="store_true")
    image_check.add_argument("--check-embedding", action="store_true")
    parser.add_argument("--guide", action="store_true")
    args, other = parser.parse_known_args()
    entry = Path(__file__).resolve()
    here = entry.parent
    original_path = here.name == "r3-efs-v6" and here.parent.name == "releases"
    snapshot = here / "field-root.json"
    if snapshot.is_file():
        location = json.loads(snapshot.read_bytes())
        root = Path(location["root"])
    elif original_path:
        root = here.parents[1]
    elif here.name == DIRECTORY:
        root = here.parent
    elif (here / DIRECTORY).is_dir():
        root = here
    elif args.run_dir:
        root = args.run_dir.absolute().parents[1]
    else:
        parser.error("从平台代码目录运行时，请用 --run-dir 指定 EFS 上的 runs/r3-ab-v6")
    programs = here if snapshot.is_file() else root / DIRECTORY
    release = Path(location["base"]) if snapshot.is_file() else programs / "base"
    index = (programs / "runtime.json").read_bytes()
    if digest(index) != INDEX_SHA256:
        raise ValueError(f"入口与 {programs}/runtime.json 版本不一致，请核对解包根目录")
    spec = json.loads(index)
    internal = sys.argv[1:2] in (["_group"], ["_rank"], ["_held"])
    if original_path and internal:
        # Outstanding pre-update controller commands address the old public name. New
        # sessions launch their ranks through the private job.py below the versioned directory.
        sys.path.insert(0, str(release))
        runpy.run_path(str(release / "job.py"), run_name="__main__")
        return
    if not internal:
        for name, expected in spec["files"].items():
            if digest((programs / name).read_bytes()) != expected:
                raise ValueError(f"程序文件校验失败 {programs / name}")
        if (programs / "job.py").read_bytes() != entry.read_bytes():
            raise ValueError("平台代码目录与 EFS 中的 job.py 版本不同")
    if not (internal or args.merge_results or args.check_dir or args.guide) and digest((release / "release.json").read_bytes()) != spec["release"]:
        raise ValueError(f"冻结发布校验失败 {release}/release.json")
    if args.check_image or args.check_embedding:
        if other or args.merge_results or args.results or args.devices or args.check_dir or args.guide:
            parser.error("镜像或算子检查只接收可选的 --run-dir")
        sys.path.insert(0, str(programs))
        from r3_efs.operators import check_embedding, target_image
        image = target_image()
        if args.check_embedding:
            image["embedding"] = check_embedding(programs)
        print(json.dumps(image, ensure_ascii=False))
        return
    if args.guide:
        if other or args.merge_results or args.results or args.devices or args.check_dir:
            parser.error("--guide 只接收可选的 --run-dir")
        print((programs / "FIELD-GUIDE.md").read_text(), end="")
        return
    sys.path[:0] = [str(programs), str(release / "worker"), str(release)]
    if "--checkpoints" in other:
        sys.argv.remove("--checkpoints")
        if not args.run_dir:
            sys.argv[1:1] = ["--run-dir", str(root / "runs/r3-ab-v6")]
        runpy.run_path(str(programs / "checkpoints.py"), run_name="__main__")
        return
    if args.merge_results:
        if args.run_dir or args.check_dir or args.results or args.devices:
            parser.error("--merge-results 只接受两份终包和 --output")
        from results import collect
        from r3_efs.offline import merge_results
        merge = argparse.ArgumentParser()
        merge.add_argument("--output", type=Path, required=True)
        print(json.dumps(merge_results(args.merge_results, merge.parse_args(other).output, collect), ensure_ascii=False))
        return
    if args.check_dir and (args.run_dir or not args.results):
        parser.error("--check-dir 用于 --results 验收解包的结果")
    if not internal and not args.check_dir:
        run = args.run_dir or root / "runs/r3-ab-v6"
        path = run / "manifest.json"
        try:
            manifest = path.read_bytes()
        except FileNotFoundError:
            raise ValueError(f"找不到原批次账本 {path}。请把更新包解到含 runs 和 objects 的原 EFS 根目录。") from None
        if json.loads(manifest)["release"] != spec["release"]:
            raise ValueError(f"运行清单不属于本次 c945 发布 {path}")
        if not args.run_dir:
            sys.argv.extend(["--run-dir", str(run)])
    if args.devices:
        if args.results or other:
            parser.error("--devices 只接收可选的 --run-dir")
        with tempfile.TemporaryDirectory() as state:
            return subprocess.call([sys.executable, "-B", "-I", str(programs / "tools/runq/launcher.py"),
                                    "--root", state, "--json", "devices"], env={**os.environ, "RUNQ_EXECUTOR": "container"})
    if args.results:
        from results import main as results_main
        sys.argv.remove("--results")
        if args.check_dir:
            return results_main()
        if not any(w == "--release-dir" or w.startswith("--release-dir=") for w in other):
            sys.argv.extend(["--release-dir", str(release)])
        # Preserve the portable verifier in returned archives. It is assembled solely
        # for the recipient and is never executed by the field controller.
        with tempfile.TemporaryDirectory() as temp:
            checker = Path(temp) / "field.pyz"
            with zipfile.ZipFile(checker, "w", compression=zipfile.ZIP_DEFLATED) as out:
                for name in [*spec["files"], "runtime.json"]:
                    member = zipfile.ZipInfo(name)
                    member.compress_type = zipfile.ZIP_DEFLATED
                    out.writestr(member, (programs / name).read_bytes())
            return results_main(field_entry=checker)
    from controller import main as controller_main
    receipt = dict(release=spec["release"], base_runq=spec["base_runq"], adapter=spec["adapter"],
                   protocol=spec["protocol"], local_npu_model=spec["local_npu_model"], runtime_index_sha256=INDEX_SHA256,
                   target_910b_ops=spec["target_910b_ops"], target_hbm=spec["target_hbm"])
    if "program_revision" in spec:
        receipt.update(k1_trial=spec.get("k1_trial", False), program_revision=f"{spec['program_revision']:03d}", ledger_format=spec["ledger_format"])
    return controller_main(release=release, programs=programs, runtime_receipt=receipt)


if __name__ == "__main__":
    rank_invocation = sys.argv[1:2] == ["_rank"]
    try:
        sys.exit(main())
    except PermissionError as error:
        sys.exit(f"R3 PermissionError · {error} (uid={os.geteuid()} gid={os.getegid()})")
    except (OSError, ValueError, RuntimeError) as error:
        if rank_invocation:
            # The worker replaces sys.argv before training. Its original invocation owns this rank log.
            raise
        sys.exit(f"R3 {type(error).__name__} · {error}")
