"""Run the frozen R3 campaign from a writable shared volume."""

import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import re
import sys
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "worker"))
from r3_efs.assets import read, sha
from r3_efs.ledger import Ledger, bind, publish, shard_map


def verify(release, objects, manifest, full):
    catalog = read(release / "release.json")
    if (
        manifest["release"] != sha(release / "release.json")
        or manifest["production"] != catalog["production"]
        or catalog["schema"] != "tide-r3-efs/v4"
    ):
        raise ValueError("the mounted run and release have different identities")
    need = {"job.py", "results.py", "checkpoints.py", "study.json", "policy.json", "objects.json",
            "planning-rates.json", "FIELD-GUIDE.md"}

    def check(row):
        p, v = row
        if not p.is_file() or p.stat().st_size != v["size"] or sha(p) != v["sha256"]:
            raise ValueError("missing or changed " + str(p))

    files = catalog["files"]
    if not need <= files.keys():
        raise ValueError("incomplete executable release")
    for n, v in files.items():
        if full or n in need or n.startswith(("r3_efs/", "worker/", "tools/", "campaign/campaign/")):
            check((release / n, v))
    if full:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(
                pool.map(
                    check,
                    ((objects / h, {**v, "sha256": h}) for h, v in read(release / "objects.json").items()),
                )
            )
    if read(release / "study.json")["deadline"] is not None or manifest["deadline"] is not None:
        raise ValueError("v4 runs to the frozen task endpoints without a calendar deadline")
    return catalog


def parse_shard(value):
    try:
        index, total = map(int, value.split("/"))
        if not 1 <= index <= total:
            raise ValueError
        return index, total
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use 1/N through N/N") from exc


def configure(run, paths, manifest, models, shard, init=False, readonly=False):
    mode = run / "locations.json"
    if not mode.exists():
        for role, name in (("state", "tasks"), ("checkpoints", "attempts"), ("results", "accepted"),
                           ("results", "final.json")):
            if (paths[role] / name).exists():
                raise ValueError("existing run records without their locations.json: " + str(paths[role]))
        if readonly:
            return
    static = shard is not None
    if not mode.exists() and static and not init:
        raise ValueError("initialize fixed partitions once with --init --shard 1/N")
    if mode.exists():
        contract = read(mode)
    else:
        roots = {}
        for name, path in paths.items():
            path.mkdir(parents=True, exist_ok=True)
            marker = path / ".tide-efs-root.json"
            if not marker.exists():
                publish(
                    marker,
                    dict(id=uuid.uuid4().hex, role=name, release=manifest["release"]),
                    exclusive=not static,
                )
            identity = read(marker)
            if identity.get("role") != name or identity.get("release") != manifest["release"]:
                raise ValueError("foreign shared root: " + str(path))
            roots[name] = identity["id"]
        contract = dict(
            schema="tide-r3-efs-layout/v1",
            release=manifest["release"],
            roots=roots,
            shards=shard[1] if static else None,
        )
        bind(mode, contract, not static)
    if contract["release"] != manifest["release"] or (
        not readonly and contract["shards"] != (shard[1] if static else None)
    ):
        raise ValueError("shared release or partition count differs")
    for name, p in paths.items():
        marker = read(p / ".tide-efs-root.json")
        if marker != {"id": contract["roots"][name], "role": name, "release": manifest["release"]}:
            raise ValueError("wrong shared " + name)
    if readonly and shard:
        if shard[1] != contract["shards"]:
            raise ValueError("fixed partition count differs")
        return {m for m, i in read(run / "shards.json").items() if i == shard[0]}
    if contract["shards"] and not readonly:
        rows = shard_map(models, contract["shards"])
        bind(run / "shards.json", rows, False)
        return {m for m, i in rows.items() if i == shard[0]}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_rank":
        from r3_efs.execution import run_rank

        _, _, area, h, case, rank, g, limit = sys.argv
        return run_rank(Path(area), h, case, int(rank), int(g), int(limit))
    if len(sys.argv) > 1 and sys.argv[1] == "_held":
        from tide_calibration_products import run_confirmation

        _, _, area, h, mid, k = sys.argv
        return run_confirmation(Path(area), h, mid, k, deadline=math.inf)
    p = argparse.ArgumentParser(description="在每份作业中启动同一入口，按已分配资源认领并接续 R3。")
    p.add_argument("--run-dir", type=Path, required=True, help="解包得到的 runs/r3-ab-v4")
    p.add_argument("--state-dir", type=Path, help="共享认领和代次目录")
    p.add_argument("--checkpoint-dir", type=Path, help="共享检查点及各代工作目录")
    p.add_argument("--results-dir", type=Path, help="共享结果目录")
    p.add_argument("--object-dir", type=Path, help="导入对象目录，默认从 run-dir 找 objects/sha256")
    op = p.add_mutually_exclusive_group()
    for flag, help_ in (
        ("verify", "离线逐件回读发布文件、检查点与数据"),
        ("status", "读取完成量、阻塞、实例及当前策略"),
        ("list", "列出就绪任务、后端和各 rank 预约"),
        ("plan", "从冻结清单及当前账本生成工作量、资源和工期情景"),
        ("init", "初始化共享布局"),
        ("drain", "整批停止认领并跑完在途工作"),
        ("refill", "恢复整批认领"),
    ):
        op.add_argument("--" + flag, action="store_true", help=help_)
    op.add_argument("--retry-blocked", type=int, metavar="GEN", help="为 --task 指定的阻塞代次登记一次人工重试")
    op.add_argument("--probe-share", metavar="TOKEN", help="多客户机用相同的新名称检查共享卷的可见性和排他发布")
    op.add_argument("--strategy", nargs="?", const="show", choices=("show", "finish", "first-results"),
                    help="查看或热切换整套派发偏好。finish 优先较长模型，first-results 优先较短模型")
    p.add_argument("--prefer-model", metavar="ID", nargs="+", action="extend", help="本次策略优先的模型，按列出顺序")
    p.add_argument("--fillers", choices=("on", "off"), help="本次策略是否认领新的原配方补位，默认 on")
    op.add_argument("--drain-session", metavar="ID", help="只让指定实例完成在途任务后退出")
    op.add_argument("--refill-session", metavar="ID", help="撤回指定实例的排空请求，适用于尚在运行的实例")
    p.add_argument("--peer", type=parse_shard, metavar="I/N", help="共享卷测试的本机编号")
    p.add_argument("--timeout", type=int, default=90, help="共享卷测试等待秒数")
    p.add_argument("--tasks-csv", type=Path, help="随 --plan 导出逐项清单到客户机的新文件")
    p.add_argument("--chips", nargs="+", type=int, default=[8, 16, 32, 64, 128], help="工期情景的可用芯片总数")
    p.add_argument("--candidate-speedup", type=float, default=1.0, help="未测大 batch 相对原 batch 的假设速度倍率")
    p.add_argument("--formal-choice", choices=("original", "largest"), default="original", help="未选方模型的正式配方情景")
    p.add_argument("--follow", choices=("necessary", "all"), default="necessary", help="预测已确定或全部模型进行延长校准")
    p.add_argument("--shard", type=parse_shard, metavar="I/N", help="固定分片，同一片只启动一个实例")
    p.add_argument("--task", help="仅接续这项任务，ID 见 --list")
    p.add_argument("--resume-from", type=Path, help="核验指定任务应接续的检查点正文或 rank 清单")
    p.add_argument("--site", default="modelarts-efs", help="同一套硬件与运行环境的计时名称")
    p.add_argument(
        "--idle-exit",
        type=int,
        default=300,
        metavar="SECONDS",
        help="持续无适配任务时自然退出，0 为等到结案、排空或作业停止",
    )
    args = p.parse_args()
    if args.resume_from:
        args.resume_from = args.resume_from.resolve(strict=True)
    if args.resume_from and not args.task:
        p.error("--resume-from 需要配套 --task")
    if args.retry_blocked is not None and (not args.task or args.retry_blocked < 1 or args.resume_from):
        p.error("--retry-blocked 需要正代次和 --task")
    if args.tasks_csv and not args.plan:
        p.error("--tasks-csv 需要 --plan")
    if (args.prefer_model or args.fillers) and args.strategy not in ("finish", "first-results"):
        p.error("--prefer-model 和 --fillers 需要 --strategy finish 或 first-results")
    if args.idle_exit < 0:
        p.error("--idle-exit 必须非负")
    run = args.run_dir.resolve(strict=True)
    manifest = read(run / "manifest.json")
    if manifest.get("schema") != "tide-r3-efs-run/v4":
        p.error("指定目录没有本批的共享清单")
    change = (args.drain or args.refill or args.drain_session or args.refill_session
              or args.retry_blocked is not None or args.strategy in ("finish", "first-results"))
    client = change or args.status or args.list or args.plan or args.probe_share or args.strategy == "show"
    objects = (args.object_dir or run.parents[1] / "objects/sha256").resolve(strict=not client)
    catalog = verify(HERE, objects, manifest, args.verify)
    if args.verify:
        print(json.dumps({"verified": manifest["release"], **catalog["summary"]}))
        return
    from r3_efs.study import Study

    paths = dict(
        state=(args.state_dir or run / "state").resolve(),
        checkpoints=(args.checkpoint_dir or run / "checkpoints").resolve(),
        results=(args.results_dir or run / "results").resolve(),
    )
    if args.probe_share:
        from r3_efs.share import probe
        print(json.dumps(probe(paths, args.probe_share, args.peer, args.timeout), indent=2))
        return
    ledger = Ledger(paths["state"], uuid.uuid4().hex, static=bool(args.shard))
    study = Study(HERE, paths["state"], paths["results"], ledger)
    assigned = configure(
        run,
        paths,
        manifest,
        study.models,
        args.shard,
        args.init,
        readonly=client,
    )
    if args.plan:
        from r3_efs.planning import forecast
        print(json.dumps(forecast(study, paths["checkpoints"], args.chips, args.candidate_speedup,
                                  args.formal_choice, args.follow, args.tasks_csv), ensure_ascii=False, indent=2))
        return
    if args.status:
        print(json.dumps(study.status(paths["checkpoints"]), ensure_ascii=False, indent=2))
        return
    if args.list:
        if (paths["results"] / "final.json").is_file() or (paths["state"] / "drain").is_file():
            return
        for row in study.ready(assigned, readonly=True):
            if not ledger.inspect(row["name"])[2]:
                print(json.dumps(row, ensure_ascii=False))
        return
    if args.init:
        return
    if change and not (run / "locations.json").is_file():
        p.error("请先用 --init 初始化本批运行布局")
    if change:
        ledger.static = bool(read(run / "locations.json")["shards"])
    if args.strategy:
        value = study.strategy() if args.strategy == "show" else study.set_strategy(
            args.strategy, args.fillers != "off", args.prefer_model or [])
        print(json.dumps(value, ensure_ascii=False))
        return
    if args.drain_session or args.refill_session:
        owner = args.drain_session or args.refill_session
        folder = paths["results"] / "sessions" / owner
        if not re.fullmatch(r"[a-f0-9]{32}", owner) or not (folder / "allocation.json").is_file():
            p.error("会话 ID 未登记，见 --status 的 sessions")
        if args.drain_session:
            publish(folder / "drain.json", {"session": owner}, replace=True)
        else:
            (folder / "drain.json").unlink(missing_ok=True)
        return
    if args.retry_blocked is not None:
        study.task_model(args.task)
        print(json.dumps(ledger.retry_blocked(args.task, args.retry_blocked)))
        return
    if args.drain:
        publish(paths["state"] / "drain", {"drain": True}, replace=True)
        return
    if args.refill:
        (paths["state"] / "drain").unlink(missing_ok=True)
        return
    if args.task:
        study.task_model(args.task)
    if args.task in study.names and study.names[args.task] not in study.fillers:
        p.error("原配方任务在本次执行范围之外，见 policy.json")
    # Bind the measurement population once; all cooperating jobs use the same site.
    bind(paths["state"] / "site.json", {"site": args.site}, not ledger.static)
    from r3_efs.node import serve

    serve(args, study, objects, paths["checkpoints"], manifest, assigned)


if __name__ == "__main__":
    main()
