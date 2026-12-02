"""Operate the prepared local calibration window and build a single EFS handoff."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from r3_efs.assets import read, sha
from r3_window_plan import summary


def paths(root):
    return (
        root / "software/scripts",
        root / "source/releases/r3-efs-v5",
        root / "objects/sha256",
        root / "run",
    )


@contextmanager
def kit_lock(root, *, exclusive=False):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def verify(root, *, check_weights=False):
    bundle = read(root / "kit.json")
    _, release, objects, _ = paths(root)
    for name, digest in bundle["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"本机冻结文件已变化 {name}")
    plan = read(root / "window.json")
    catalog = read(release / "release.json")
    if sha(release / "release.json") != plan["source_release"]:
        raise ValueError("源发布与窗口绑定不一致")
    # The source release contains all training modules and the original audit proofs.
    for name, rec in catalog["files"].items():
        p = release / name
        if not p.is_file() or p.stat().st_size != rec["size"] or sha(p) != rec["sha256"]:
            raise ValueError(f"源发布文件不符合清单 {name}")
    for h, size in plan["objects"].items():
        p = objects / h
        if not p.is_file() or p.stat().st_size != size or check_weights and sha(p) != h:
            raise ValueError(f"窗口输入不完整 {h}")
    return {
        "kit": sha(root / "kit.json"),
        "source_release": plan["source_release"],
        "window": sha(root / "window.json"),
        "files": len(catalog["files"]),
        "objects": len(plan["objects"]),
        "object_bytes": sum(plan["objects"].values()),
        "object_sha256_readback": check_weights,
    }


def build_args(root, *, baseline, foundation=None):
    scripts, release, objects, run = paths(root)
    verify(root)
    args = [
        sys.executable,
        "-B",
        str(scripts / "r3_window_target.py"),
        "build",
        "--from-v5",
        str(release),
        "--window-plan",
        str(root / "window.json"),
        "--object-dir",
        str(objects),
    ]
    if not baseline:
        if not (run / "window-state.json").is_file() or sha(run / "window.json") != sha(root / "window.json"):
            raise ValueError("尚无本机窗口账本。可用 pack --baseline 取初始目标包")
        args += ["--evidence", str(run)]
        selected = root / "qualification/selected-foundation.json"
        if foundation is None and selected.is_file():
            pinned = read(selected)
            foundation = Path(pinned["root"])
            if sha(foundation / "release/release.json") != pinned["release"]:
                raise ValueError("已登记的基座验证发布摘要发生变化")
        if foundation is not None:
            args += ["--foundation-window", str(foundation)]
    return args


def pack(root, *, baseline, archive, foundation=None):
    scripts = paths(root)[0]
    args = build_args(root, baseline=baseline, foundation=foundation)
    # Only add immutable release inputs to the transport. A second export of an
    # evolving window gets a new identity, leaving any in-use target release intact.
    location = root / "exports"
    location.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=location, prefix=".build-") as tmp:
        stage = Path(tmp) / "target"
        out = subprocess.run([*args, "--output", str(stage)], check=True, stdout=subprocess.PIPE, text=True)
        record = json.loads(out.stdout)
        identity = record["release"]
        destination = location / identity
        if destination.exists():
            if sha(destination / "releases/r3-efs-v6/release.json") != identity:
                raise ValueError("已构建目标发布身份冲突")
        else:
            stage.rename(destination)
    archive = archive or location / ("tide-r3-efs-v6-" + identity[:12] + ".tar")
    receipt = subprocess.check_output(
        [
            sys.executable,
            "-B",
            str(scripts / "r3_window_target.py"),
            "pack",
            "--root",
            str(destination),
            "--archive",
            str(archive),
        ],
        text=True,
    )
    if foundation is not None:
        from r3_window_worker import publish
        publish(root / "qualification/selected-foundation.json",
                dict(root=str(foundation), release=sha(foundation / "release/release.json")), replace=True)
    return {**record, "root": str(destination), **json.loads(receipt)}


def review_catalog(release, details):
    orders = {r["id"]: r for r in read(release / "window-plan.json")["tasks"]}
    handoff = read(release / "window-handoff.json")["tasks"]
    evidence = read(release / "window-measurements.json")
    observations = {v["task"]: v for v in evidence["observations"]}
    states, selected_states, widths, handoffs = Counter(), Counter(), {}, Counter()
    transferable = {"prefix": 0, "anchor": 0}
    screen_seeds = {}
    attempts, resource_changes, measurements = [], [], []
    rejected, history_errors = {}, {}
    for r in handoff:
        name, width = r["task"], r["ranks"]
        order = orders[name]
        state = r["controller_state"]
        reason = r.get("admission", {}).get("reason")
        if reason == "optional work order disabled":
            state = "disabled"
        elif reason == "failed prerequisites":
            state = "blocked"
        elif state == "unstarted":
            state = "pending"
        states[state] += 1
        selected = r.get("selected", state != "disabled")
        if selected:
            selected_states[state] += 1
        group = widths.setdefault(str(width), dict(selected=0, measured=0, sampled_exclusive=0))
        group["selected"] += int(selected)
        handoffs[r["status"]] += 1
        if r["status"] == "admitted":
            transferable[r["mode"]] += 1
        if r["mode"] == "screen" and (selected or name in observations):
            seeds = screen_seeds.setdefault(order["model"], {})
            tally = seeds.setdefault(str(order["seed"]), dict(accepted=0, planned=0))
            tally["planned"] += 1
            tally["accepted"] += int(name in observations)
        for failure in r.get("failed_attempts", []):
            attempts.append(dict(task=name, generation=failure["generation"], reason=failure["reason"],
                                 current=state, devices=[v["device"] for v in failure["ranks"]]))
        if r["status"] == "fallback":
            rejected[name] = r["reason"]
        if r.get("failure_history_error"):
            history_errors[name] = r["failure_history_error"]
        if r["status"] == "failed" and not r.get("failed_attempts"):
            attempts.append(dict(task=name, generation=r.get("generation"), current=state, reason=r.get("reason")))
        if name not in observations:
            continue
        v = observations[name]
        m = v["measurement"]
        placement = v["placement"]["status"]
        group["measured"] += 1
        group["sampled_exclusive"] += int(placement == "sampled_exclusive")
        profile_key = f"{v['model']}/{v['batch']}/{width}/{v['threads']}/" + ("prefix" if v["mode"] == "prefix" else "arm")
        profile = evidence["profiles"][profile_key]
        floor = evidence["reservation_floors"][f"{v['model']}/{v['batch']}/{width}"]
        request = {k: max(floor[k], profile[k]) for k in ("hbm_mib", "ram_mib")}
        if any(request[k] > floor[k] for k in request):
            change = dict(model=v["model"], batch=v["batch"], ranks=width, floor=floor,
                          measured_request_mib_per_rank=request)
            if change not in resource_changes:
                resource_changes.append(change)
        if details:
            receipt = read(release / r["source_result"])
            endpoint = receipt.get("endpoint") or {}
            measurements.append(dict(
                task=name, mode=v["mode"], seed=order["seed"], model=v["model"], batch=v["batch"], ranks=width,
                train_tokens=m["train_tokens"], measured_train_tps=m["train_tps"], placement=placement,
                timing_eligible=placement == "sampled_exclusive", rank_usage=m["rank_usage"],
                driver_samples=v["placement"].get("ranks"), selection_seconds=m["selection_seconds"],
                placement_reason=v["placement"].get("reason"), selection_tokens=m["selection_tokens"],
                local_selection_nll=endpoint.get("nll"), request_mib_per_rank=request, result_sha256=r["sha256"],
            ))
    result = dict(selected=sum(selected_states.values()), selected_states=dict(selected_states), states=dict(states),
                  handoff=dict(handoffs), transferable=transferable, by_ranks=widths,
                  local_screen_arms_by_model_seed=screen_seeds, failed_attempts=attempts,
                  rejected_receipts=rejected, resource_requests_above_window_floor=resource_changes)
    if history_errors:
        result["failure_history_errors"] = history_errors
    if details:
        result["measurements"] = measurements
    fork = release / "foundation-fork.json"
    if fork.is_file():
        from r3_window_target import driver_hbm_mib

        validation = read(fork)
        screens = []
        for digest in validation["local_screen_results"]:
            receipt = read(release / "window/foundation" / (digest + ".json"))
            observation = observations[receipt["task"]]
            measured = observation["measurement"]
            screen = dict(seed=receipt["seed"], generation=receipt["run_generation"], result_sha256=digest,
                          selection_nll=receipt["endpoint"]["nll"], train_tps=measured["train_tps"],
                          peak_reserved_mib_per_rank=measured["peak_hbm_mib_per_rank"],
                          peak_sampled_driver_mib_per_rank=driver_hbm_mib(observation["placement"]) or None,
                          placement=observation["placement"]["status"])
            if details:
                screen["rank_usage"] = measured["rank_usage"]
            screens.append(screen)
        result["foundation_validation"] = {**validation, "screens": screens}
    return result


def review(root, layouts=None, formal_choice="original", details=False, *, track_models=None, max_candidate_ranks=None,
           assumed_recipes=()):
    from r3_window_target import RELEASE, RUN

    args = build_args(root, baseline=False)
    with tempfile.TemporaryDirectory(prefix="tide-r3-review-") as work:
        stage = Path(work)
        build = json.loads(subprocess.check_output(
            [*args, "--output", str(stage), "--catalog-only"], text=True
        ))
        release = stage / RELEASE
        result = dict(release=build["release"], local=review_catalog(release, details))
        forecasts = []
        for instances in layouts or []:
            cmd = [sys.executable, "-B", str(release / "job.py"), "--run-dir", str(stage / RUN),
                   "--plan", "--formal-choice", formal_choice, "--instances", *instances]
            if track_models:
                cmd.extend(["--track-model", *track_models])
            if max_candidate_ranks is not None:
                cmd.extend(["--max-candidate-ranks", max_candidate_ranks])
            for recipe in assumed_recipes:
                cmd.extend(["--assume-recipe", recipe])
            replay = json.loads(subprocess.check_output(cmd, text=True))
            layout = replay["instance_layout"]
            scenario = replay["scenarios"]["npu+sharing"][str(layout["total"])]
            if not forecasts:
                policy = replay["execution_policy"]
                result["target_assumptions"] = dict(
                    **replay["scenario"], workers_per_chip=policy["workers_per_chip"],
                    **{k: policy["forecast"][k] for k in ("hbm_mib_per_chip", "ram_mib_per_instance",
                                                          "threads_per_instance", "shared_slowdown", "rate_range")})
            forecasts.append(dict(
                layout=layout, formal_choice=formal_choice, **{k: scenario[k] for k in (
                    "days", "last_completion_days", "completed_tasks_by_stage", "remaining_tasks_by_stage",
                    "ready_beyond_instance_width_by_ranks", "scenario_days_range",
                )}))
            if track_models or assumed_recipes:
                forecasts[-1]["tracked_formals"] = scenario["tracked_formals"]
        if forecasts:
            result["target_forecasts"] = forecasts
        return result


def main():
    parser = argparse.ArgumentParser(description="R3 本机有限校准与目标 EFS 交接")
    parser.add_argument("--root", type=Path, required=True, help=argparse.SUPPRESS)
    ops = parser.add_subparsers(dest="action", required=True)
    ops.add_parser("plan", help="查看 25 个主体的工作量、窗口工期和清单位置")
    ops.add_parser("verify", help="从磁盘逐一校验冻结源码、数据、窗口权重与镜像身份")
    start = ops.add_parser("start", help="在明确获准的八颗 Device 上开跑或恢复同一窗口")
    start.add_argument("--devices", required=True, metavar="ID,ID,…")
    start.add_argument("--include-optional", action="store_true", help="连同 D128 深测一起补位")
    start.add_argument("--max-hours", type=float, metavar="小时", help="首次启动时可选的硬时限，默认运行至所选任务收尾")
    ops.add_parser("status", help="查看逐项完成、失败、资源和实测工期")
    check = ops.add_parser("review", help="核验现有回执，查看可移交结果，可按目标实例组合预演")
    check.add_argument("--details", action="store_true", help="逐项列出种子、各 rank 实测、局部 NLL 和计时资格")
    check.add_argument("--instances", nargs="+", action="append", metavar="N[xK]",
                       help="每实例卡数，例如 4 2 1 1 或 1x8。重复使用可在同一份回执上比较组合")
    check.add_argument("--formal-choice", choices=("original", "largest"), help="预演未选方模型的正式 batch，默认 original")
    check.add_argument("--track-model", nargs="+", action="extend", metavar="ID", help="随实例预演显示指定模型的正式终点天数")
    check.add_argument("--max-candidate-ranks", metavar="N|wait", help="本次预演采用的未选方候选宽度上限")
    check.add_argument("--assume-recipe", action="append", default=[], metavar="ID=B/R",
                       help="单独改变指定模型在预演里的正式 batch/rank，保留其余任务及校准")
    ops.add_parser("stop", help="暂停本批并保留可恢复的检查点")
    ops.add_parser("upgrade-launcher", help="为新认领切换本机启动器，已有 rank 沿用原代次")
    ops.add_parser("optional", help="热调 D128 深测").add_argument("value", choices=("on", "off"))
    ops.add_parser("backfill", help="可恢复补位的最短预测空档，单位分钟。off 关闭新借用").add_argument("value", metavar="分钟|off")
    relinquish = ops.add_parser("yield", help="让一条正在借卡的前缀保存并归还资源")
    relinquish.add_argument("task")
    relinquish.add_argument("--generation", type=int, required=True)
    ops.add_parser("anchor", help="明确选择一条延长计时起点及其前件").add_argument("task")
    ops.add_parser("retry", help="重试一个已修复或可重试的失败项").add_argument("task")
    transport = ops.add_parser("pack", help="冻结当前可移交成果和全部目标输入为一个 tar")
    transport.add_argument("--foundation-window", type=Path, help="采用经双种子本机验证的基座窗口，并用于后续打包")
    transport.add_argument("--baseline", action="store_true", help="只用开窗前的输入生成可运行的目标包")
    transport.add_argument("--output", type=Path, help="指定输出 .tar，默认按内容标识命名")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.action == "review" and (args.formal_choice or args.track_model or args.max_candidate_ranks or args.assume_recipe) and not args.instances:
        parser.error("预演参数需要 --instances 实例组合")
    if args.action == "pack" and args.baseline and args.foundation_window:
        parser.error("--foundation-window 需要本机验证记录")
    with kit_lock(root):
        return operate(root, args)


def operate(root, args):
    scripts, release, objects, run = paths(root)
    plan = read(root / "window.json")
    if args.action == "plan":
        return {
            **summary(plan),
            "models_csv": str(root / "models.csv"),
            "tasks_csv": str(root / "tasks.csv"),
            "manifest": str(root / "window.json"),
        }
    if args.action == "verify":
        from r3_window_run import pinned_image, storage

        return {**verify(root, check_weights=True), "image_config": pinned_image(), "storage": storage(root)}
    if args.action == "status" and not (run / "window-state.json").exists():
        return dict(
            state="prepared",
            started=None,
            deadline=None,
            stop_condition=plan["stop_condition"],
            accepted=0,
            devices=[],
            primary_tasks=summary(plan)["tiers"]["primary"]["tasks"],
        )
    if args.action == "status":
        from r3_window_run import status

        report = status(run)
        peer = report.get("peer_window")
        selected = root / "qualification/selected-foundation.json"
        validation = Path(peer["root"]) if peer else None
        if validation is None and selected.is_file():
            validation = Path(read(selected)["root"]) / "run"
        if validation is not None:
            details = dict(run_dir=str(validation), state="unavailable")
            if (validation / "controller.json").is_file():
                other = status(validation)
                details.update(state=other["state"], counts=other["counts"], devices=other["devices"],
                               tasks={n: {k: t[k] for k in ("state", "generation", "progress", "reason") if k in t}
                                      for n, t in other["tasks"].items()})
            report["foundation_validation"] = details
        return report
    if args.action == "pack":
        return pack(
            root, baseline=args.baseline, archive=args.output.expanduser().resolve() if args.output else None,
            foundation=args.foundation_window.expanduser().resolve() if args.foundation_window else None,
        )
    if args.action == "review":
        return review(root, args.instances, args.formal_choice or "original", args.details,
                      track_models=args.track_model, max_candidate_ranks=args.max_candidate_ranks,
                      assumed_recipes=args.assume_recipe)
    cmd = [sys.executable, "-B", str(scripts / "r3_window_run.py"), args.action, "--run-dir", str(run)]
    if args.action == "start":
        # Re-read the local 5.4 GiB once per explicit start, before any reservation or timer.
        verify(root, check_weights=True)
        cmd += [
            "--plan",
            str(root / "window.json"),
            "--release",
            str(release),
            "--objects",
            str(objects),
            "--devices",
            args.devices,
        ]
        if args.include_optional:
            cmd.append("--include-optional")
        if args.max_hours is not None:
            cmd += ["--max-hours", str(args.max_hours)]
    elif args.action in ("optional", "backfill"):
        cmd.append(args.value)
    elif args.action == "yield":
        cmd += [args.task, "--generation", str(args.generation)]
    elif args.action in ("anchor", "retry"):
        cmd.append(args.task)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    try:
        info = main()
        if info is not None:
            print(json.dumps(info, ensure_ascii=False, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
