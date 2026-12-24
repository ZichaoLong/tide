"""安装 Tide 累计程序、服务管理脚本和操作卡到同一目录。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from tide_service import manage, install_tools


def preview(args, files, directory):
    """Run only the portable readers. Never initialize site paths or contact systemd."""
    root = args.root.expanduser().resolve()
    tools = Path(directory) / "remote_site"
    tools.mkdir()
    with zipfile.ZipFile(io.BytesIO(files["program.pyz"])) as program:
        expected = json.loads(program.read("site-release.json"))
        actual = json.loads((root / "current/identity.json").read_bytes())
        if not expected["batch"].startswith("tide-r5-") or any(
            actual[k] != expected[k] for k in ("batch", "base", "implementation")
        ):
            raise ValueError("与已装 R5 批次或底包不符")
        for name in ("panel_table.py", "research_groups.py", "r5_groups.py", "task_codes.py"):
            (tools / name).write_bytes(program.read("payload/" + name))
    if args.view == "now":
        helper = Path(directory) / "tide-now.py"
        helper.write_bytes(files["tide-now.py"])
        subprocess.run([sys.executable, "-B", helper, "--root", root, "--watch", str(args.watch or 0)], check=True)
        return
    try:
        state = root / json.loads((root / "locations.json").read_bytes())["state"]
    except FileNotFoundError:
        state = root / "state"
    sys.path.insert(0, str(tools))
    import research_groups

    if args.view == "oom":
        return research_groups.display_oom(state, args.json)
    if args.view == "probes":
        return research_groups.display_probes(state, args.json)
    if args.view == "long":
        return research_groups.show_long(state, args.json, show_all=args.all, limit=args.limit,
                                         start=args.start or 1, eight=args.eight, running=args.running,
                                         detail=args.detail)
    return research_groups.display(root, state, args.name, args.json)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("view", nargs="?", choices=("now", "groups", "group", "probes", "long", "oom"),
                        help="只读查看已装 R5，不更新程序或服务。省略命令时执行安装或升级")
    parser.add_argument("name", nargs="?", help="group 的组名")
    parser.add_argument("--json", action="store_true", help="只读分组、探针、长任务或 OOM 明细")
    parser.add_argument("--all", action="store_true", help="long 全部")
    parser.add_argument("--limit", type=int, help="long 限制显示行数")
    parser.add_argument("--start", type=int, help="long 从第几项开始")
    parser.add_argument("--running", action="store_true", help="long 只列运行项")
    parser.add_argument("--eight", action="store_true", help="long 只列建议 8 卡但当前不足的任务")
    parser.add_argument("--detail", action="store_true", help="long 展开拒绝原因")
    parser.add_argument("--watch", type=int, help="now 观察步号的间隔秒数")
    parser.add_argument("--root", type=Path, required=True, help="本批独立的安装目录")
    parser.add_argument("--base", type=Path, help="新批次初装时指定 site-base.zip")
    parser.add_argument("--timeout", type=int, default=1800, help="等待协调器就绪的秒数")
    parser.add_argument(
        "--repair-permissions",
        action="store_true",
        help="仅在已装批目录补齐任意 UID 共写权限，可在同区挂载机执行",
    )
    args = parser.parse_args()
    if (args.view == "group") != (args.name is not None):
        parser.error("分组使用 groups 或 group E")
    if args.view != "long" and (args.all or args.limit is not None or args.start is not None
                                or args.running or args.eight or args.detail):
        parser.error("筛选和分页参数仅适用于 long")
    if args.start is not None and args.start < 1:
        parser.error("--start 从 1 开始")
    if args.view and (args.base or args.repair_permissions):
        parser.error("只读查看不能同时安装或修复权限")
    if args.json and args.view in (None, "now"):
        parser.error("--json 用于 groups、group、probes、long 或 oom")
    if args.watch is not None and (args.view != "now" or args.watch < 0):
        parser.error("--watch 仅用于 now，需要非负整数")
    try:
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            names = ("__main__.py", "tide_service.py", "开跑.md", "program.pyz")
            helpers = ("tide-perms.py", "tide-io.py", "tide-now.py", "tide-return.pyz")
            names += tuple(name for name in (*helpers, "research-policy.json") if name in bundle.namelist())
            files = {name: bundle.read(name) for name in names}
            sums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
            if sums != json.loads(bundle.read("sha256.json")):
                raise ValueError("发行文件校验失败，请重新传输安装包")
        tools = (("tide-service.py", 0o755, files["tide_service.py"]), ("开跑.md", 0o644, files["开跑.md"]))
        tools += tuple((name, 0o755, files[name]) for name in helpers if name in files)
        with tempfile.TemporaryDirectory(prefix="tide-r4-install-") as directory:
            if args.view:
                return preview(args, files, directory)
            if args.repair_permissions:
                helper = Path(directory) / "tide-perms.py"
                helper.write_bytes(files["tide-perms.py"])
                subprocess.run(
                    [sys.executable, "-u", str(helper), "--root", str(args.root), "--public", "--apply"],
                    check=True,
                )
                return
            args.action = "upgrade"
            args.package = Path(directory) / "program.pyz"
            args.package.write_bytes(files["program.pyz"])
            if "research-policy.json" in files:
                if args.base:
                    raise ValueError("带有研究策略的更新仅用于已部署的批次，不加 --base")
                args.policy = Path(directory) / "research-policy.json"
                args.policy.write_bytes(files["research-policy.json"])
            if args.base:
                if "tide-return.pyz" not in files:
                    raise ValueError("仅 R5 支持此初装方式")
                if (args.root / "locations.json").exists():
                    raise ValueError("此目录已有运行登记，累计更新不带 --base")
                subprocess.run(
                    [sys.executable, args.package, "--base", args.base, "--root", args.root], check=True
                )
                install_tools(args.root, tools)
                print("已初装，尚未注册服务。请按开跑.md 启动协调器。")
            else:
                manage(args, tools=tools)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{'VIEW' if args.view else 'INSTALL'} {exc}\n")


if __name__ == "__main__":
    main()
