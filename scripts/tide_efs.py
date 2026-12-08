"""Run the frozen R3 campaign from a writable shared volume."""

import argparse
from collections import Counter
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "worker"))
from r3_efs.assets import read, sha
from r3_efs.ledger import Ledger, bind, publish, shard_map


def verify(release, objects, manifest, full, *, public_entry=None):
    catalog = read(release / "release.json")
    if (
        manifest["release"] != sha(release / "release.json")
        or manifest["production"] != catalog["production"]
        or catalog["schema"] not in ("tide-r3-efs/v5", "tide-r3-efs/v6")
        or manifest["schema"] != catalog["schema"].replace("efs/", "efs-run/")
    ):
        raise ValueError("the mounted run and release have different identities")
    need = {
        "job.py",
        "results.py",
        "checkpoints.py",
        "study.json",
        "policy.json",
        "objects.json",
        "planning-rates.json",
        "FIELD-GUIDE.md",
        "cpu-profiles.json",
        "execution-policy.json",
        "owners.json",
        "baseline-tasks.csv",
    }

    def check(row):
        p, v = row
        if not p.is_file() or p.stat().st_size != v["size"] or sha(p) != v["sha256"]:
            raise ValueError("missing or changed " + str(p))

    files = catalog["files"]
    original_entry = release / "job.py"
    if public_entry and original_entry.read_bytes() == (public_entry / "public-job.py").read_bytes():
        # The installed, reviewed entry delegates to the new controller. Verify the
        # preserved c945 executable against its original release digest as well.
        original_entry = public_entry / "base-job.py"
    if catalog["schema"] == "tide-r3-efs/v6":
        need.update(("window-handoff.json", "window-measurements.json", "input-checksums.sha256"))
    if not need <= files.keys():
        raise ValueError("incomplete executable release")
    for n, v in files.items():
        if full or n in need or n.startswith(("r3_efs/", "worker/", "tools/", "campaign/campaign/")):
            check((original_entry if n == "job.py" else release / n, v))
    if read(release / "study.json")["deadline"] is not None or manifest["deadline"] is not None:
        raise ValueError("this release runs to the frozen task endpoints without a calendar deadline")
    return catalog


def parse_shard(value):
    try:
        index, total = map(int, value.split("/"))
        if not 1 <= index <= total:
            raise ValueError
        return index, total
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use 1/N through N/N") from exc


def parse_instance_group(value):
    match = re.fullmatch(r"([1-9][0-9]*)(?:x([1-9][0-9]*))?", value)
    if not match:
        raise argparse.ArgumentTypeError("实例卡数用正整数，或用 每实例卡数x实例数，如 1x8")
    return int(match[1]), int(match[2] or 1)


def parse_assumed_recipe(value):
    match = re.fullmatch(r"([^=/\s]+)=([1-9][0-9]*)/([1-9][0-9]*)", value)
    if not match:
        raise argparse.ArgumentTypeError("正式配方假设格式为 模型ID=全局batch/rank数")
    return match[1], (int(match[2]), int(match[3]))


def reporting(session, now, lease):
    return session.get("state") == "running" and not session.get("drain_requested") and all(
        isinstance(stamp, (int, float)) and abs(now - stamp) <= lease
        for stamp in (session.get("at"), session.get("last_heartbeat"))
    )


def target_capacity(sessions, ready, claimed, now, lease, *, site="target-npu"):
    eligible = [
        session for session in sessions.values()
        if session.get("backend") == site and session.get("state") != "stopped"
        and not session.get("drain_requested")
    ]
    widths = Counter(
        session["healthy_chips"] for session in eligible
        if reporting(session, now, lease) and type(session.get("healthy_chips")) is int
    )
    widest = max(widths, default=None)
    requests = Counter(w["world"] for w in ready if w.get("site_role", "target-npu") == site
                       and w["backend"] == "npu" and w["name"] not in claimed)
    return dict(
        observed_instances_by_healthy_chips=dict(widths),
        unobserved_instances=len(eligible) - sum(widths.values()),
        total_observed_healthy_chips=sum(size * count for size, count in widths.items()),
        widest_observed_instance=widest,
        unclaimed_ready_by_ranks=dict(requests),
        ready_beyond_observed_width_by_ranks=(
            {width: n for width, n in requests.items() if width > widest} if widest is not None else None
        ),
    )


def configure(run, paths, manifest, models, shard, init=False, readonly=False):
    mode = run / "locations.json"
    if not mode.exists():
        for role, name in (("state", "tasks"), ("checkpoints", "attempts"), ("results", "accepted"),
                           ("results", "final.json")):
            if (paths[role] / name).exists() and not mode.exists():
                raise ValueError("existing run records without their locations.json: " + str(paths[role]))
        if readonly and not mode.exists():
            return
    static = shard is not None
    if not mode.exists() and static and not init and shard[0] != 1:
        raise ValueError("固定分片布局尚未建立，请先启动使用 --shard 1/N 的实例")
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


def main(*, release=HERE, programs=None, runtime_receipt=None):
    from r3_efs.sites import INDEPENDENT

    if len(sys.argv) > 1 and sys.argv[1] == "_group":
        from r3_efs.dispatch import rank_command

        return rank_command(sys.argv[2])
    if len(sys.argv) > 1 and sys.argv[1] == "_rank":
        from r3_efs.execution import run_rank

        _, _, area, h, case, rank, g, limit = sys.argv
        try:
            return run_rank(Path(area), h, case, int(rank), int(g), int(limit))
        finally:
            if os.environ.get("TIDE_R3_TARGET_HBM") == "1":
                from r3_efs.hbm import save_allocator_peak
                save_allocator_peak(Path(area), int(rank))
    if len(sys.argv) > 1 and sys.argv[1] == "_held":
        _, _, area, h, mid, k = sys.argv
        if runtime_receipt and runtime_receipt.get("protocol") == INDEPENDENT:
            from r3_efs.offline import site_confirmation
            try:
                site_confirmation(release, Path(area), h, mid, k)
            finally:
                if os.environ.get("TIDE_R3_TARGET_HBM") == "1":
                    from r3_efs.hbm import save_allocator_peak
                    save_allocator_peak(Path(area), 0)
        else:
            from tide_calibration_products import run_confirmation
            run_confirmation(Path(area), h, mid, k, deadline=math.inf)
        # The evaluator has already published its result. Only the process status goes to sys.exit.
        return 0
    image_help = None
    if runtime_receipt and runtime_receipt.get("target_910b_ops") and runtime_receipt.get("runtime_index_sha256"):
        image_help = ("目标容器内可用 --check-image 核对 910B 镜像，--check-embedding 在一张授权卡上验证"
                      "前向与梯度，--devices 列出获配卡。上述检查均可在排空期间运行。")
    p = argparse.ArgumentParser(description="在每份作业中启动同一入口，按已分配资源认领并接续 R3。", epilog=image_help)
    p.add_argument("--run-dir", type=Path, required=True, help="解包得到的 runs/r3-ab-v6 或对应版本的运行目录")
    p.add_argument("--state-dir", type=Path, help="共享认领和代次目录")
    p.add_argument("--checkpoint-dir", type=Path, help="共享检查点及各代工作目录")
    p.add_argument("--results-dir", type=Path, help="共享结果目录")
    p.add_argument("--object-dir", type=Path, help="导入对象目录，默认从 run-dir 找 objects/sha256")
    op = p.add_mutually_exclusive_group()
    from r3_efs import exchange
    from r3_efs.sites import LOCAL, MODEL, assignment

    exchange.arguments(op, p)
    p.add_argument(
        "--role",
        choices=("target-npu", "local-cpu", "local-npu"),
        help="站点职责，首次默认为 target-npu，此后从运行目录读取",
    )
    op.add_argument("--set-policy", type=Path, help="读取完整 JSON 策略，对后续认领生效")
    op.add_argument("--show-policy", action="store_true", help="显示各站预算、线程规则及预测假设")
    op.add_argument("--placement", nargs="?", const="show", choices=("show", "auto", "exclusive", "share-short"),
                    help="目标站有位才领。无参数显示策略及采样；auto 优先空卡，exclusive 独占，share-short 允许短任务直接共享")
    op.add_argument("--verify-all", action="store_true", help="离线核验发布清单声明的全部对象及程序")
    op.add_argument("--cpu-candidates", action="store_true", help="列出可审阅并移交的单 rank、CPU 来源模型")
    op.add_argument("--inputs", action="store_true", help="列出本站所需初始对象、大小及缺件")
    p.add_argument(
        "--compare-candidates", action="store_true", help="在 --plan 附加全部可移交 CPU 候选的条件工期"
    )
    p.add_argument("--runq-frontier", type=Path, help="随 --plan 导出当前就绪配方，供 runq simulate 比较容量")
    p.add_argument("--tasks-json",type=Path,help="配合 --plan 导出 JSON 任务表")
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
    op.add_argument("--recover-confirmations", action="store_true",
                    help="在挂卷机复核因旧入口退出码 1 而阻塞的完整保留集回执，满足条件时生成本站终态")
    p.set_defaults(retry_embedding_blocked=False)
    op.add_argument("--review-oom", nargs=2, metavar=("MODEL", "BATCH/RANKS"),
                    help="复核一个目标开发候选两个种子的历史失败，登记有独占证据的硬件容量档")
    if runtime_receipt and runtime_receipt.get("target_910b_ops"):
        op.add_argument("--retry-embedding-blocked", action="store_true", help="为目标站退出 rank 已证实缺少 GatherV2 的当前阻塞代次登记重试")
    op.add_argument("--probe-share", metavar="TOKEN", help="多客户机用相同的新名称检查共享卷的可见性和排他发布")
    op.add_argument("--strategy", nargs="?", const="show", choices=("show", "finish", "first-results"),
                    help="查看或热切换整套派发偏好。finish 优先较长模型，first-results 优先较短模型")
    p.add_argument("--prefer-model", metavar="ID", nargs="+", action="extend", help="本次策略优先的模型，按列出顺序")
    p.add_argument("--fillers", choices=("on", "off"), help="本次策略是否派发本发布范围内的旧 B 补位")
    p.add_argument("--max-candidate-ranks", metavar="N|wait",
                   help="--strategy 热调或 --plan 仅本次预演。N 略过更宽且尚未配对测完的候选，wait 等合适实例")
    op.add_argument("--drain-session", metavar="ID", help="只让指定实例完成在途任务后退出")
    op.add_argument("--refill-session", metavar="ID", help="撤回指定实例的排空请求，适用于尚在运行的实例")
    p.add_argument("--peer", type=parse_shard, metavar="I/N", help="共享卷测试的本机编号")
    p.add_argument("--timeout", type=int, default=90, help="共享卷测试等待秒数")
    p.add_argument("--tasks-csv", type=Path, help="随 --plan 导出逐项清单到客户机的新文件")
    p.add_argument("--track-model", nargs="+", action="extend", metavar="ID",
                   help="在 --plan 里同时显示这些模型抵达正式终点的天数，沿用同一派发次序")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--chips", nargs="+", type=int, help="预测不同总卡数，按策略中的实例大小分组")
    layout.add_argument("--instances", nargs="+", type=parse_instance_group, metavar="N[xK]",
                        help="仅用于 --plan，按给定的各实例卡数预测，如 4 2 1 1，或 1x8")
    p.add_argument("--candidate-speedup", type=float, default=1.0, help="未测大 batch 相对原 batch 的假设速度倍率")
    p.add_argument("--formal-choice", choices=("original", "largest"), default="original", help="未选方模型的正式配方情景")
    p.add_argument("--assume-recipe", type=parse_assumed_recipe, action="append", default=[], metavar="ID=B/R",
                   help="在 --plan 仅给指定模型假定正式 batch/rank，报告其完成日。保留校准、排队和已冻结的选方")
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
    op.add_argument('--enroll-k1', action='store_true', help='登记 c945 K1 的一次性正式归属')
    op.add_argument('--k1', action='store_true', help='在挂卷机查看 K1 首测进展、显存与正式归属')
    args = p.parse_args()
    placement_supported = int((runtime_receipt or {}).get("program_revision") or 0) >= 7
    if args.placement is not None:
        if not placement_supported:
            p.error("--placement 需要 c945 累计更新 007 或更高版本")
    if args.track_model and not args.plan:
        p.error("--track-model 需要 --plan")
    if args.assume_recipe and (not args.plan or len(dict(args.assume_recipe)) != len(args.assume_recipe)):
        p.error("--assume-recipe 仅用于 --plan，每个模型指定一次")
    if args.instances:
        if not args.plan:
            p.error("--instances 只用于 --plan")
        args.instances = sorted(width for width, count in args.instances for _ in range(count))
        args.chips = [sum(args.instances)]
    elif args.chips is None:
        args.chips = [16, 32, 64]
    if args.resume_from:
        args.resume_from = args.resume_from.resolve(strict=True)
    if args.resume_from and not args.task:
        p.error("--resume-from 需要配套 --task")
    if args.retry_blocked is not None and (not args.task or args.retry_blocked < 1 or args.resume_from):
        p.error("--retry-blocked 需要正代次和 --task")
    if args.review_oom and (args.task or args.resume_from):
        p.error("--review-oom 已按模型及配方限定范围")
    if args.retry_embedding_blocked and args.task:
        p.error("选定一条代次请用 --retry-blocked GEN --task ID")
    if (args.tasks_csv or args.tasks_json or args.compare_candidates or args.runq_frontier) and not args.plan:
        p.error("--tasks-csv、--tasks-json、--compare-candidates 和 --runq-frontier 需要 --plan")
    if (args.prefer_model or args.fillers) and args.strategy not in ("finish", "first-results"):
        p.error("--prefer-model 和 --fillers 需要 --strategy finish 或 first-results")
    if args.max_candidate_ranks and not args.plan and args.strategy not in ("finish", "first-results"):
        p.error("--max-candidate-ranks 需要 --plan 或 --strategy finish / first-results")
    if args.max_candidate_ranks and args.max_candidate_ranks != "wait" and not re.fullmatch(r"[1-9][0-9]*", args.max_candidate_ranks):
        p.error("--max-candidate-ranks 需要正整数或 wait")
    if args.idle_exit < 0:
        p.error("--idle-exit 必须非负")
    run = args.run_dir.resolve(strict=True)
    manifest = read(run / "manifest.json")
    if manifest.get("schema") not in ("tide-r3-efs-run/v5", "tide-r3-efs-run/v6"):
        p.error("指定目录没有本批的共享清单")
    split = bool(runtime_receipt and runtime_receipt.get("local_npu_model"))
    if args.role == "local-npu" and not split:
        p.error("本机 NPU 需要本批双站更新入口")
    exchanging = args.exchange_import or args.exchange_export
    if manifest["schema"].endswith("/v6") and (args.role == "local-cpu" or args.cpu_candidates
            or args.fillers == "on" or args.compare_candidates or exchange.requested(args) and not args.ownership and not (split and exchanging)
            or args.to_site or args.expect_epoch is not None):
        p.error("v6 按已登记的 NPU 分工认领，手动改派、CPU 与旧 B 补位不在本批范围内")
    change = (
        args.set_policy
        or args.drain
        or args.refill
        or args.drain_session
        or args.refill_session
        or args.retry_blocked is not None
        or args.retry_embedding_blocked
        or args.recover_confirmations
        or args.review_oom
        or args.strategy in ("finish", "first-results")
    )
    client = (
        args.cpu_candidates
        or args.verify
        or args.verify_all
        or exchange.requested(args)
        or args.show_policy
        or args.placement is not None
        or args.inputs
        or args.enroll_k1 or args.k1
        or change
        or args.status
        or args.list
        or args.plan
        or args.probe_share
        or args.strategy == "show"
    )
    objects = (args.object_dir or run.parents[1] / "objects/sha256").resolve(strict=not (client or args.init))
    public_entry = programs if runtime_receipt and runtime_receipt.get("original_job_entry") else None
    catalog = verify(release, objects, manifest, args.verify or args.verify_all, public_entry=public_entry)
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
    study = Study(release, paths["state"], paths["results"], ledger, object_dirs=(objects, paths["checkpoints"] / "objects"))
    assigned = configure(
        run,
        paths,
        manifest,
        study.models,
        args.shard,
        args.init,
        readonly=client,
    )
    from r3_efs.policy import Policy

    if (run / "locations.json").exists():
        ledger.static = bool(read(run / "locations.json")["shards"])
    role_file = paths["state"] / "role.json"
    role = (read(role_file)["role"] if role_file.is_file() else "target-npu") if not args.role else args.role
    if args.placement is not None and role != "target-npu":
        p.error("--placement 管理目标站的卡位和同卡共享，请指定目标站运行目录")
    if role == LOCAL and args.max_candidate_ranks and not args.plan:
        p.error("本机按完整四卡候选做同站比较，目标实例的宽度上限请在目标账本设置")
    if role_file.is_file() and role != read(role_file)["role"]:
        p.error("该运行目录已绑定另一站点职责，请使用该站独立运行目录")
    if not client:
        bind(role_file, {"role": role}, not ledger.static)
    args.role = role
    if role == "target-npu" and runtime_receipt and runtime_receipt.get("target_hbm"):
        from r3_efs.hbm import TargetMemory
        ledger.target_memory = TargetMemory()
    study.attach_sites(role, read(release / "owners.json"), initialize=not client)
    if split:
        study.exchange.activate_field_split(write=not client)
        if runtime_receipt.get("protocol") == INDEPENDENT:
            study.exchange.activate_independent(write=not client)
            study.rolling_confirmations = bool(role == "target-npu" and study.exchange.scope
                                               and int(runtime_receipt.get("program_revision") or 0) >= 8)
            if exchanging:
                p.error("两站独立运行，结案时用 --merge-results 合并两份站点终包")
            if not study.exchange.scope and (args.list or args.plan or args.ownership):
                p.error("独立分工尚未启用，启动首个作业后即可查询")
    elif role == "local-npu":
        p.error("此账本已启用双站分工，请使用更新入口")
    study.execution_policy = Policy(release, paths["state"], manage_target_placement=placement_supported and role == "target-npu")
    if role == "target-npu" and study.exchange.scope and ledger.target_memory:
        from r3_efs.oom_review import OomReviews
        study.oom_reviews = OomReviews(study, paths["checkpoints"])
    if role == 'target-npu' and runtime_receipt and runtime_receipt.get('k1_trial'):
        from r3_efs.k1_trial import SPACE, Trial, enroll
        marker = paths['state'] / SPACE / 'enrollment.json'
        if args.enroll_k1 or not client and not marker.exists():
            enroll(study, paths['checkpoints'])
        if marker.is_file():
            study.trial = ledger.trial = Trial(release, paths['state'], paths['results'], study.models)
            study.trial.apply(study)
    if args.enroll_k1 or args.k1:
        if not study.trial:
            print('本站未登记目标 K1 分块试验。')
        elif args.enroll_k1:
            print(json.dumps(study.trial.enrollment, ensure_ascii=False))
        else:
            study.refresh()
            print(study.trial.report(study, paths['checkpoints']))
        return
    if args.placement is not None:
        from r3_efs.target_placement import PREFER_IDLE_SECONDS, QUEUE_GRACE_SECONDS, claimed_report, reported_guards, settings
        if args.placement != "show":
            value = settings(paths["state"], dict(claim="ready", sharing=args.placement))
        else:
            policy = study.execution_policy
            status = study.status()
            value = dict(**policy.placement, prefer_idle_seconds=PREFER_IDLE_SECONDS,
                         queued_grace_seconds=QUEUE_GRACE_SECONDS, short_hours=policy.config["short_hours"],
                         workers_per_chip=policy.config["workers_per_chip"],
                         group_guards=reported_guards(paths["state"], paths["results"], status["sessions"], time.time()),
                         in_flight=claimed_report(status["claimed"], paths["checkpoints"]))
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if args.recover_confirmations:
        from r3_efs.confirmations import recover_confirmations
        print(json.dumps(recover_confirmations(study, paths["checkpoints"], args.task), ensure_ascii=False, indent=2))
        return
    if args.review_oom:
        if study.oom_reviews is None:
            p.error("请在已启动独立运行的目标站挂卷机上复核")
        model, recipe = args.review_oom
        request = study.oom_reviews.enroll(model, recipe)
        print(f"已登记 {model} · {recipe} 容量复核")
        for line in study.oom_reviews.scan(write=True, only=request):
            print(line)
        # A mounted CPU client can publish the normal selection if the target
        # measurements are ready. It never acquires or launches a training job.
        study.ready({model})
        choice = study.decisions.get(study.models[model]["binding"])
        if choice:
            print(f"正式配方已冻结 {choice['batch']}/{choice['ranks']}，现有实例可接续。")
        else:
            print("正式配方待定。正常启动的 004 及后续实例自动复核后续代次、校准和选方。")
        return
    if args.cpu_candidates:
        from r3_efs.policy import cpu_candidates

        print(json.dumps(cpu_candidates(study, study.execution_policy.rates), ensure_ascii=False, indent=2))
        return
    if exchange.requested(args):
        if not role_file.is_file() and not args.ownership:
            p.error("请先按正确站点职责 --init 初始化本批运行布局")
        print(json.dumps(exchange.operation(args, study, paths["checkpoints"]), ensure_ascii=False, indent=2))
        return
    if args.show_policy or args.set_policy:
        if args.set_policy and not role_file.is_file():
            p.error("请先 --init")
        value = (
            study.execution_policy.replace(args.set_policy)
            if args.set_policy
            else study.execution_policy.config
        )
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if args.verify or args.verify_all or args.inputs:
        subset = (
            read(release / "objects.json")
            if args.verify_all
            else study.execution_policy.inputs(study, study.exchange.current_owners(), role)
        )
        if args.verify or args.verify_all:

            def check_object(item):
                h, rec = item
                if (
                    not (objects / h).is_file()
                    or (objects / h).stat().st_size != rec["size"]
                    or sha(objects / h) != h
                ):
                    raise ValueError("missing or changed object " + str(objects / h))

            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                for _ in pool.map(check_object, subset.items()):
                    pass
            summary = dict(catalog["summary"])
            if split:
                summary["frozen_formal_owners"] = summary["formal_owners"]
                owners = study.exchange.current_owners()
                summary["formal_owners"] = dict(Counter(owners.values()))
                summary["field_split_applied"] = owners[MODEL] == LOCAL
            print(json.dumps(dict(role=role, verified=manifest["release"], objects_verified=len(subset), **summary)))
            return
        print(
            json.dumps(
                dict(
                    role=role,
                    bytes=sum(v["size"] for v in subset.values()),
                    objects={
                        k: dict(
                            **v, present=(objects / k).is_file() and (objects / k).stat().st_size == v["size"]
                        )
                        for k, v in subset.items()
                    },
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.plan:
        from r3_efs.planning import hybrid_plan

        print(json.dumps(hybrid_plan(study, paths["checkpoints"], args), ensure_ascii=False, indent=2))
        return
    if args.status:
        status = study.status(paths["checkpoints"])
        if study.execution_policy.placement:
            status["target_placement"] = study.execution_policy.placement
        if study.trial:
            status["k1"] = study.trial.summary(study)
        if runtime_receipt and runtime_receipt.get("program_revision"):
            status["program"] = dict(revision=runtime_receipt["program_revision"], release=manifest["release"],
                                     ledger_format=runtime_receipt["ledger_format"])
        if study.rolling_confirmations:
            status["rolling_confirmations"] = dict(accepted=sum("model_seal" in p for p in study.confirmed.values()),
                                                  site_sealed=bool(study.seal))
        if ledger.target_memory:
            from r3_efs.probe_wait import observed_idle
            row = study.execution_policy.rows.get(args.task, {})
            status["target_hbm"] = ledger.target_memory.status(row.get("model"))
            status["target_hbm"]["probe_wait"] = observed_idle(paths["results"], row.get("model"))
        if runtime_receipt and runtime_receipt.get("protocol") == INDEPENDENT and not study.exchange.scope:
            phase = "prior_protocol" if (run / "locations.json").exists() else "uninitialized"
            status["pending_protocol"] = dict(protocol=INDEPENDENT, action="--init", current_ledger=phase)
            if runtime_receipt.get("runtime_index_sha256"):
                from r3_efs.sites import independent_scope
                planned = independent_scope(manifest["release"], role, study.models)
                status["pending_protocol"].update(action="start_job", site=role, planned_models=len(planned["models"]))
        now = time.time()
        offered = [] if status["draining"] or status["final_published"] else study.ready(readonly=True, all_sites=True)
        status["candidate_exclusions"] = study.selection_exclusions()
        status["target_capacity"] = target_capacity(status["sessions"], offered, status["claimed"], now, ledger.lease)
        if runtime_receipt and runtime_receipt.get("protocol") == INDEPENDENT:
            status["site_capacity"] = (status["target_capacity"] if role == "target-npu" else
                                       target_capacity(status["sessions"], offered, status["claimed"], now, ledger.lease, site=role))
        reasons = {}
        task_waits = {}
        for owner, session in status["sessions"].items():
            report = paths["results"] / "sessions" / owner / "waiting.json"
            if report.is_file() and reporting(session, now, ledger.lease):
                observed = read(report)
                if abs(now - observed["at"]) > ledger.lease:
                    continue
                for name, row in observed["items"].items():
                    if name == args.task and name not in status["claimed"]:
                        task_waits[owner] = dict(**row, at=observed["at"])
                    if name not in status["claimed"] and (
                        name not in reasons or reasons[name]["at"] < observed["at"]
                    ):
                        reasons[name] = dict(**row, at=observed["at"], session=owner)

        status["placement_waits"] = dict(Counter(v["reason"] for v in reasons.values()))
        if ledger.target_memory:
            sampling = status["target_hbm"]["probe_wait"]
            waiting = {name: item for name, item in reasons.items()
                if item["reason"] in ("waiting_for_target_hbm_probe", "waiting_for_capacity_first_seed")
                and (not args.task or name == args.task)}
            sampling["currently_waiting_models"] = sorted({study.task_model(name) for name in waiting})
            sampling["preferred_models_waiting"] = sorted({study.task_model(name) for name, item in waiting.items()
                                                         if item.get("preferred")})
            sampling["instrumented_sessions"] = sum(bool(v.get("probe_wait_sampling")) for v in status["sessions"].values())
            if not sampling["instrumented_sessions"] and not sampling["by_model_chip_hours"]:
                sampling["observed_idle_chip_hours_lower_bound"] = None
        if args.task:
            from r3_efs.ledger import Claim

            row = study.execution_policy.rows.get(args.task)
            if row is None and study.trial:
                row = study.trial.budget.get(args.task)
            if row is None:
                p.error("未知任务 ID")
            mid = row["model"]
            if row["stage"] == "original_b":
                row = {**row, "scope": study.policy[mid].get("native_role", "imported")}
            gen, decision, claim = ledger.inspect(args.task)
            info = dict(
                task=args.task,
                model=mid,
                generation=gen,
                claim=claim,
                decision=(decision or {}).get("status"),
                observed=status["claimed"].get(args.task),
                waiting=reasons.get(args.task),
                waits_by_session=task_waits,
                formal_owner=study.exchange.current_owners()[mid],
                dependency=row["dependency"],
                scope=row["scope"],
                ranks=int(row["ranks"]),
            )
            formal = row["stage"] in ("new_b", "confirmation") or (row["stage"] == "prefix" and "/s2-" in args.task)
            site, epoch = assignment(study.exchange.assignments[mid], formal)
            info.update(assigned_site=site, ownership_epoch=epoch)
            if study.rolling_confirmations and row["stage"] == "confirmation":
                binding = study.models[mid]["binding"]
                recipe = study.decisions.get(binding)
                info["dependency"] = (f"seg/{binding}/s2-g{recipe['batch']}r{recipe['ranks']}@12582912"
                                      if recipe else "recipe/" + binding)
            if row["stage"] in ("screen", "follow"):
                phase = int(args.task.rsplit("@", 1)[1])
                info["candidate_exclusion"] = next((r for r in status["candidate_exclusions"].get(mid, [])
                    if (r["batch"], r["ranks"]) == (int(row["batch"]), int(row["ranks"])) and r["limit"] <= phase), None)
                if info["candidate_exclusion"] and not claim:
                    info["waiting"] = {"reason": info["candidate_exclusion"]["kind"]}
                review = status["capacity_reviews"].get(f"{mid}/{row['batch']}/{row['ranks']}")
                if review:
                    point = next((p for p in review[row["stage"]] if p["task"] == args.task), None)
                    if point and not claim and not info["waiting"] and point["state"].startswith("waiting_for_"):
                        info["waiting"] = {"reason": point["state"]}
            identity = claim or decision
            if identity:
                c = Claim(identity["task"], identity["generation"], identity["owner"])
                reviewed = ledger.capacity_failures.get((c.task, c.generation), {})
                if reviewed.get("status") == "reviewed":
                    info["capacity_review"] = dict(generation=c.generation, log=reviewed["capacity_oom"]["log"]["file"],
                                                   profile=reviewed["capacity_oom"]["profile"], original=info["decision"])
                    if info["decision"] == "blocked" and not claim:
                        info["decision"] = "capacity_reviewed"
                a = paths["checkpoints"] / "attempts" / c.token
                for field, file in (("execution", "task.json"), ("runq", "runq-receipt.json")):
                    if (a / file).is_file():
                        info[field] = read(a / file)
            if row["stage"] == "follow":
                _, binding, point = args.task.split("/")
                case, limit = point.split("@")
                anchor = study.data.get("warm_starts", {}).get(binding + "/" + case)
                if anchor:
                    info["local_anchor"] = {
                        "source_result": anchor["result_sha256"],
                        "usable_from_matching_target_screen": study.initial_resume(binding, case, int(limit)) == anchor["resume"],
                        "target_screen_accepted": (binding, case + "@1179648") in study.products,
                    }
            imported = row["stage"] == "original_b" and mid in study.native
            archived = args.task.startswith("seg/") and tuple(args.task.split("/")[1:]) in study.products
            if (
                not claim
                and not decision
                and (imported or archived or args.task.startswith("held/") and mid in study.confirmed)
            ):
                info["decision"] = "imported"
            if (not info["decision"] or claim) and (row["stage"] != "original_b" or row["scope"] == "filler"):
                study.execution_policy.refresh_evidence(study)
                frontier = study.ready({mid}, readonly=True, all_sites=True)
                available = next((w for w in frontier if w["name"] == args.task), None)
                settings = (
                    study.execution_policy.work_settings(
                        available, site, len(frontier), study, (decision or {}).get("recovery")
                    )
                    if available
                    else study.execution_policy.resolve(row, site)
                )
                info["prospective_request"] = settings
                if not claim and not decision:
                    if role != site:
                        info["waiting"] = {"reason": "assigned_to_peer", "site": site}
                    elif not info["waiting"]:
                        info["waiting"] = {"reason": "ready" if available else "awaiting_dependencies_or_selection"}
            status["task"] = info
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return
    if args.list:
        if (study.final_dir() / ("site-final.json" if study.exchange.scope else "final.json")).is_file() or (paths["state"] / "drain").is_file():
            return
        ready = study.ready(assigned, readonly=True)
        study.execution_policy.refresh_evidence(study)
        for row in study.execution_policy.work(ready,role,study.strategy(),study):
            if not ledger.inspect(row["name"])[2]:
                print(json.dumps(row, ensure_ascii=False))
        return
    if args.init:
        if study.exchange.scope:
            study.ready(assigned)
            study.finish()
            print(json.dumps(dict(protocol=study.exchange.scope["schema"], site=role,
                                  site_models=len(study.exchange.scope["models"]))))
        return
    if change and not (run / "locations.json").is_file():
        p.error("请先用 --init 初始化本批运行布局")
    if change:
        ledger.static = bool(read(run / "locations.json")["shards"])
    if args.strategy:
        current = study.strategy()
        limit = current.get("max_candidate_ranks")
        if args.max_candidate_ranks:
            limit = None if args.max_candidate_ranks == "wait" else int(args.max_candidate_ranks)
        value = current if args.strategy == "show" else study.set_strategy(
            args.strategy, manifest["schema"] != "tide-r3-efs-run/v6" and args.fillers != "off",
            args.prefer_model or (current["prefer_models"] if args.max_candidate_ranks else []), limit)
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
    if args.retry_embedding_blocked:
        from checkpoints import Run, embedding_blocked
        if role != "target-npu" or not study.exchange.scope:
            p.error("请使用已启动独立运行的目标站账本")
        report = embedding_blocked(Run(args))
        for row in report["matched"]:
            if study.task_model(row["task"]) not in study.exchange.scope["models"]:
                raise ValueError("目标批次不拥有任务 " + row["task"])
            ledger.retry_blocked(row["task"], row["generation"])
        print(json.dumps(dict(**report, authorized=len(report["matched"])), ensure_ascii=False))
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
    if role in ("local-cpu", "local-npu"):
        args.site = role
    if role == "local-npu":
        owned = {mid for mid, site in study.exchange.current_owners().items() if site == role}
        assigned = owned if assigned is None else assigned & owned
    bind(paths["state"] / "site.json", {"site": args.site}, not ledger.static)
    from r3_efs.node import serve

    if runtime_receipt and runtime_receipt.get("runtime_index_sha256"):
        print(json.dumps(dict(site=role, site_models=len(study.exchange.scope["models"]),
                              protocol=study.exchange.scope["schema"])), flush=True)
    serve(args, study, objects, paths["checkpoints"], manifest, assigned,
          programs=programs, runtime_receipt=runtime_receipt)


if __name__ == "__main__":
    main()
