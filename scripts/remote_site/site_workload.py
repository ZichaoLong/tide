"""Project one frozen workload onto a site without changing task identities."""


def diagnostic_settings(config):
    if not isinstance(config, dict):
        raise ValueError("metadata.diagnostic 需要给出诊断参数")
    seconds = config.get("seconds", 120)
    steps = config.get("steps", 2)
    argv = config.get("argv")
    if type(seconds) is not int or not 1 <= seconds <= 3600:
        raise ValueError("诊断 seconds 需要 1 至 3600 的整数")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("诊断 steps 需要 1 至 10000 的整数")
    if argv is not None and (
        not isinstance(argv, list) or not argv or not all(isinstance(s, str) and s for s in argv)
    ):
        raise ValueError("诊断 argv 需要非空命令数组")
    return dict(seconds=seconds, steps=steps, argv=argv)


def project(raw, owners, site, implementation):
    if raw.get("simulation_only"):
        raise ValueError("模拟工作集仅用于 runq simulate")
    if site not in (set(owners.values()) or ({"site"} if raw.get("rolling") else set())):
        raise ValueError("该基线无本站任务 " + site)
    tasks = []
    for task in raw["tasks"]:
        if owners[task["id"]] != site:
            continue
        if task.get("items") or any(v.get("protocol") == "jsonl" for v in task["variants"]):
            raise ValueError("站点训练入口支持普通命令，JSONL 工作集可直接使用 runq")
        metadata = task.get("metadata", {})
        if "diagnostic" in metadata:
            diagnostic_settings(metadata["diagnostic"])
        launcher = "launch_rank.py" if raw.get("rolling") else "rank.py"
        variants = [dict(v, argv=["python3", launcher, *v["argv"]]) for v in task["variants"]]
        tasks.append(dict(task, metadata=metadata, variants=variants,
                          checkpoint_keep=task.get("checkpoint_keep", 2),
                          scope=dict(task.get("scope", {}), implementation=implementation)))
    selected = dict(raw, tasks=tasks)
    if "prefer" in raw.get("objective", {}):
        prefer = [key for key in raw["objective"]["prefer"] if owners[key] == site]
        selected["objective"] = dict(raw["objective"], prefer=prefer)
    return selected


def preflight(root, implementation):
    from pathlib import Path
    from install import load, location
    from result_contract import validate_contract
    from runqlib.workload import parse

    root = Path(root)
    spec = load(root / "base/workload.json")
    owners = load(root / "base/owners.json")
    locations = load(root / "locations.json")
    for task in spec["tasks"]:
        validate_contract(task.get("metadata", {}))
    for site in set(owners.values()) or {"site"}:
        raw = project(spec, owners, site, implementation)
        if raw.get("rolling"):
            from runqlib.work_ledger import Journal
            if not all(hasattr(Journal, name) for name in ("plan", "revise")):
                raise ValueError("此滚动计划需要支持 batch revise 的 runq")
        parse(raw)
        if locations.get("site") == site:
            directory = location(root, locations, "state", "state")
            frozen = load(directory / "workload.json")
            if frozen and frozen != raw:
                raise ValueError(f"站点 {site} 已登记的工作集与该程序不符")
            if frozen and raw.get("rolling"):
                current = Journal(directory)
                for task in current.config["tasks"].values():
                    validate_contract(task.get("metadata", {}))
                    if (task["scope"].get("implementation") != implementation or
                            any(v["argv"][:2] != ["python3", "launch_rank.py"] for v in task["variants"])):
                        raise ValueError("无法在该实现接续滚动任务 " + task["id"])


def check_executor():
    from inspect import signature

    try:
        from runqlib.shared_io import atomic_json, ensure_directory, locked, set_file_mode
        from runqlib.work_members import node_report
        from runqlib.work_ledger import Journal

        supported = all(callable(f) for f in (atomic_json, ensure_directory, locked, set_file_mode, node_report))
        if supported and "labels" in signature(Journal.inspect).parameters:
            return
    except (ImportError, AttributeError):
        pass
    raise ValueError("所选 runq 缺少共享账本诊断和成员接口，请用匹配的已安装版本导出")


if __name__ == "__main__":
    from pathlib import Path
    import sys

    program = Path(__file__).resolve().parent
    if sys.argv[1] == "--check-runq":
        sys.path.insert(0, sys.argv[2])
        check_executor()
        sys.exit(0)
    sys.path[:0] = [str(program), str(program / "runq")]
    check_executor()
    if "--verify-existing" in sys.argv[3:]:
        from verify_release import verify_tree

        verify_tree(program, program.name)
    preflight(sys.argv[1], sys.argv[2])
