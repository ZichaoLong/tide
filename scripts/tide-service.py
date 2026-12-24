#!/usr/bin/env python3
"""View one mounted Tide batch's user journal, upgrade its coordinator, or finish it."""
import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile


UNIT = re.compile(r"tide-coordinator-([0-9a-f]{16})\.service")


def ctl(*args, capture=True):
    return subprocess.run(["systemctl", "--user", *args], check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def load(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def units():
    args = ["systemctl", "--user", "list-unit-files", "tide-coordinator-*.service", "--no-legend", "--no-pager"]
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return []
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"systemctl rc={result.returncode}")
    return [line.split()[0] for line in result.stdout.splitlines() if line.split() and UNIT.fullmatch(line.split()[0])]



def fragment(unit):
    return Path(ctl("show", unit, "-p", "FragmentPath", "--value").strip())


def config(unit):
    file = fragment(unit)
    fields = {}
    for line in file.read_text().splitlines():
        key, sep, body = line.partition("=")
        if sep:
            fields[key] = body
    argv = [arg.replace("%%", "%").replace("$$", "$") for arg in shlex.split(fields["ExecStart"])]
    if len(argv) < 4 or argv[1] != "-u" or Path(argv[2]).name != "job.py" or argv[3] != "coordinator":
        raise ValueError(f"{unit} 的 ExecStart 无法识别，可用 systemctl --user cat 核对")
    setting, = shlex.split(fields["Environment"])
    k, v = setting.split("=", 1)
    if k != "RUNQ_AUTHORITY_HOME":
        raise ValueError("unit 缺少原协调器身份目录")
    return Path(argv[2]).parent, argv, dict(os.environ, RUNQ_AUTHORITY_HOME=v.replace("%%", "%")), file


def select(root):
    names = units()
    if root is None and len(names) == 1:
        return names[0]
    matches = [(u, config(u)[0]) for u in names]
    if root is not None:
        # A retired batch can leave a disabled unit referring to this same mount path.
        batch = load(state_dir(root) / "authority/host.json").get("batch")
        for unit, path in matches:
            if path.resolve() == root and (not batch or unit == f"tide-coordinator-{batch[:16]}.service"):
                return unit
    if not matches:
        raise ValueError("当前用户没有已登记的 Tide 服务")
    raise ValueError("用 --root 指定本批目录。已登记 " + ", ".join(f"{u} {p}" for u, p in matches))


def state_dir(root):
    rec = load(root / "locations.json")
    return root / rec.get("state", "state")


def properties(unit):
    return dict(line.split("=", 1) for line in ctl("show", unit, "-p", "ActiveState",
                "-p", "MainPID", "-p", "UnitFileState").splitlines() if "=" in line)


def report(unit, root, state):
    props = properties(unit)
    pulse = load(state / "authority/status.json")
    installed = load(root / "current/site-release.json").get("revision")
    same_pid = pulse.get("pid") == int(props["MainPID"])
    print(f"{unit} {props['UnitFileState']} {props['ActiveState']} pid={props['MainPID']} "
          f"installed={installed} running={pulse.get('revision', '?') if same_pid else '?'} "
          f"seq={pulse.get('seq', '?')} age_s={round(time.time()-pulse['at'],1) if pulse else '?'} "
          f"workers={pulse.get('workers','?')} release_pending={pulse.get('release_pending','?')}", flush=True)
    if same_pid and pulse.get("protocol") == 2:
        fields = ("poll_s", "read_to_writer_s", "observed_idle_to_grant_s", "grant_to_observed_ack_s",
                  "observed_claim_to_ready_s", "observed_ready_commit_s", "start_to_observed_worker_s")
        print("最近样本 P95/最大秒 " + " ".join(
            key + "=" + "/".join(map(str, pulse[key])) for key in fields if pulse.get(key)))
        if pulse.get("writer_phases_s"):
            phases = " ".join(k + "=" + "/".join(map(str, v)) for k, v in pulse["writer_phases_s"].items() if v)
            backlog = (f"可发开工={pulse['ready_waiting']} 等会话={pulse['ready_unconfirmed']} "
                       f"退回待收尾={pulse['ready_closing']} 就绪读错={pulse['ready_read_errors']} 节点回执读错={pulse.get('attempt_read_errors', 0)} 检查点回执读错={pulse.get('checkpoint_read_errors', 0)} "
                       f"本次累计开工={pulse['starts_committed']}"
                       if "starts_committed" in pulse else f"就绪待开工={pulse['ready_waiting']}")
            print(f"写者 P95/最大秒 {phases} {backlog} "
                  f"最久={pulse.get('oldest_ready_s', 0)}s 读齐到开工={pulse.get('observed_ready_to_start_s') or '—'} "
                  f"集中存盘请求={pulse.get('io_pending', 0)} 占用={pulse.get('io_active', 0)}/{pulse.get('io_slots') or '∞'} "
                  f"处理线程={pulse.get('io_workers', 1)} 让位待核={pulse.get('io_handovers', 0)}")



def ready(unit, state, rev, timeout, token=None):
    until = time.monotonic() + timeout
    first = None
    while time.monotonic() < until:
        props = properties(unit)
        p = load(state / "authority/status.json")
        if props["ActiveState"] == "failed":
            raise ValueError(f"{unit} 启动失败，运行本脚本查看日志")
        if (p.get("protocol") == 2 and p.get("revision") == rev and p.get("pid") == int(props["MainPID"])
                and props["ActiveState"] == "active" and (token is None or p.get("drained") == token)):
            stamp = (p["epoch"], p["seq"])
            if first and first[0] == stamp[0] and stamp[1] > first[1]:
                return p
            first = stamp
        time.sleep(1)
    raise ValueError("等待协调器进展超时。用 status 和日志查看，再次执行本命令可接续")


@contextmanager
def management_lock():
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    fd = os.open(runtime, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def verified_output(output, state):
    closing = load(state / "authority/closing.json")
    if not closing or not output.is_file():
        return None
    opener = gzip.open if output.suffix == ".gz" else open
    with opener(output, "rt", encoding="utf-8") as f:
        result = json.load(f)
    digest = result.pop("sha256", None)
    data = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if (result.get("final") and digest == hashlib.sha256(data.encode()).hexdigest()
            and digest == closing.get("snapshot") and result["plan"]["batch_id"] == closing["batch_id"]):
        return closing["token"]
    return None


def verify_package(package, root):
    with zipfile.ZipFile(package) as z:
        manifest = json.loads(z.read("site-release.json"))
        if z.testzip() is not None or manifest.get("kind") != "program" or manifest.get("coordination") != "mount":
            raise ValueError("需要有效的挂载机累计程序包")
        for path, rec in manifest["files"].items():
            data = z.read("payload/" + path)
            if hashlib.sha256(data).hexdigest() != rec["sha256"]:
                raise ValueError("更新包成员摘要不符 " + path)
    active = load(root / "current/site-release.json")
    if (any(active[k] != manifest[k] for k in ("batch", "implementation", "base"))
            or manifest["revision"] < max(3, active["revision"])
            or active["revision"] == manifest["revision"] and active != manifest):
        raise ValueError("更新包与本批身份或已安装修订不符")
    return active, manifest


def install_tools(root, files):
    """Publish regular files on the batch filesystem while holding the management lock."""
    with tempfile.TemporaryDirectory(dir=root, prefix=".tide-tools-") as staging:
        for name, mode, data in files:
            with (Path(staging) / name).open("xb") as f:
                f.write(data)
                f.flush()
                os.fchmod(f.fileno(), mode)
                os.fsync(f.fileno())
        for name, _, _ in files:
            os.replace(Path(staging) / name, root / name)
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def apply_research(root, command, env, policy):
    """Run the installed operator under its local writer lock, also on an interrupted retry."""
    expected = load(policy)
    proc = subprocess.run([command[0], root / "job.py", "apply", policy, "--json"],
                          check=True, stdout=subprocess.PIPE, env=env)
    result = json.loads(proc.stdout)
    if result["policy_sha256"] != expected["sha256"] or result["steps"] != len(expected["steps"]):
        raise ValueError("累计策略回执不同，请保留程序和账本并检查服务")
    count = sum(len(step.get("add", ())) for step in expected["steps"])
    print(f"POLICY OK tasks={count} workload=r{result['workload_revision']} "
          f"sha256={result['policy_sha256'][:12]} （含已登记项）", flush=True)


def upgrade(unit, root, state, command, env, args, tools):
    active, incoming = verify_package(args.package, root)
    policy = getattr(args, "policy", None)
    if policy:
        body = load(policy)
        if (body.get("batch"), body.get("baseline"), body.get("site")) != (
                incoming["batch"], incoming["base"], load(root / "locations.json").get("site", "site")):
            raise ValueError("更新策略与本站不符")
    revision = incoming["revision"]
    p = load(state / "authority/status.json")
    props = properties(unit)
    current = (active == incoming and p.get("revision") == revision and p.get("protocol") == 2
               and p.get("pid") == int(props["MainPID"]) and props["ActiveState"] == "active")
    if not current:
        if active["revision"] < 3 and any(not load(f).get("stopped") for f in (state / "authority/workers").glob("*.json")):
            raise ValueError("仍有 002 作业在册，待旧协调器处理退出回执后重试")
        ctl("stop", unit)
        try:
            subprocess.run([command[0], args.package, "--root", root], check=True, env=env)
            if policy:
                apply_research(root, command, env, policy)
            subprocess.run([*command, "--install-service"], check=True, env=env)
        finally:
            # The installer activates a validated tree atomically. Also restart the previous
            # installation on pre-activation failure or the new one on an interrupted retry.
            ctl("daemon-reload")
            ctl("enable", "--now", unit)
    elif policy:
        apply_research(root, command, env, policy)
    if tools:
        install_tools(root, tools)
    p = ready(unit, state, revision, args.timeout)
    print(f"READY coordinator rev={revision} pid={p['pid']} seq={p['seq']} root={root}")
    if tools:
        report(unit, root, state)


def manage(args, *, tools=()):
    root = args.root.resolve() if args.root else None
    if args.action in ("logs", "status"):
        unit = select(root)
        if args.action == "logs":
            argv = ["journalctl", "--user-unit", unit, "-n", str(args.lines), "--no-pager"]
            if not args.once:
                argv.append("-f")
            os.execvp(argv[0], argv)
        root = config(unit)[0]
        return report(unit, root, state_dir(root))
    state = state_dir(root)
    batch = load(state / "authority/host.json").get("batch", "")
    if not re.fullmatch("[a-f0-9]{32}", batch):
        raise ValueError("该目录缺少本批挂载机登记")
    unit = f"tide-coordinator-{batch[:16]}.service"
    with management_lock():
        if unit not in units() and args.action == "finish":
            token = verified_output(args.output, state)
            if token and load(state / "authority/status.json").get("drained") == token:
                ctl("daemon-reload")
                print("本批服务已回收，终包已验证", args.output)
                return
        if unit != select(root):
            raise ValueError("unit 对应的安装路径与本批不符")
        installed_root, command, env, file = config(unit)
        expected = Path(os.environ.get("XDG_CONFIG_HOME", Path.home()/".config"))/"systemd/user"/unit
        if file != expected or file.is_symlink() or installed_root.resolve() != root or file.stat().st_uid != os.getuid():
            raise ValueError("只能管理本批原账户生成的 unit 文件 " + str(file))
        if args.action == "upgrade":
            return upgrade(unit, root, state, command, env, args, tools)
        revision = load(root / "current/site-release.json")["revision"]
        if revision < 3:
            raise ValueError("先升级至 003，再执行 finish")
        token = verified_output(args.output, state)
        if not token:
            subprocess.run([command[0], root/"job.py", "seal", "--output", args.output], env=env, check=True)
            token = verified_output(args.output, state)
            if not token:
                raise ValueError("终包回读校验未通过")
        ctl("start", unit)
        ready(unit, state, revision, args.timeout, token)
        ctl("disable", "--now", unit)
        file.unlink(missing_ok=True)
        ctl("daemon-reload")
        print(f"FINISHED {args.output} 已验收，已回收 {unit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    for action in ("logs", "status", "upgrade", "finish"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--root", type=Path, required=action in ("upgrade", "finish"))
        if action == "logs":
            cmd.add_argument("--once", action="store_true")
            cmd.add_argument("-n", "--lines", type=int, default=50)
        if action in ("upgrade", "finish"):
            cmd.add_argument("--timeout", type=int, default=1800, help="等就绪或交卡的秒数")
        if action == "upgrade":
            cmd.add_argument("package", type=Path)
        if action == "finish":
            cmd.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:]
    args = parser.parse_args(argv if argv and argv[0] not in ("--root", "--once", "-n") else ["logs", *argv])
    try:
        manage(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"SERVICE {exc}\n")


if __name__ == "__main__":
    main()
