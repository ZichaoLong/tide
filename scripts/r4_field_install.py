"""安装 Tide 累计程序、服务管理脚本和操作卡到同一目录。"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from tide_service import manage, install_tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="本批独立的安装目录")
    parser.add_argument("--base", type=Path, help="新批次初装时指定 site-base.zip")
    parser.add_argument("--timeout", type=int, default=1800, help="等待协调器就绪的秒数")
    parser.add_argument(
        "--repair-permissions",
        action="store_true",
        help="仅在已装批目录补齐任意 UID 共写权限，可在同区挂载机执行",
    )
    args = parser.parse_args()
    try:
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            names = ("__main__.py", "tide_service.py", "开跑.md", "program.pyz")
            helpers = ("tide-perms.py", "tide-io.py", "tide-now.py", "tide-return.pyz")
            names += tuple(name for name in helpers if name in bundle.namelist())
            files = {name: bundle.read(name) for name in names}
            sums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
            if sums != json.loads(bundle.read("sha256.json")):
                raise ValueError("发行文件校验失败，请重新传输安装包")
        tools = (("tide-service.py", 0o755, files["tide_service.py"]), ("开跑.md", 0o644, files["开跑.md"]))
        tools += tuple((name, 0o755, files[name]) for name in helpers if name in files)
        with tempfile.TemporaryDirectory(prefix="tide-r4-install-") as directory:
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
        parser.exit(1, f"INSTALL {exc}\n")


if __name__ == "__main__":
    main()
