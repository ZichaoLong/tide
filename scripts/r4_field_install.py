"""把 R4 累计更新、服务管理脚本和操作卡安装到已有的 job.py 目录。"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from tide_service import manage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="慢机上已有本批 job.py 的目录")
    parser.add_argument("--timeout", type=int, default=1800, help="等待协调器就绪的秒数")
    parser.add_argument("--repair-permissions", action="store_true", help="仅在已装批目录补齐任意 UID 共写权限，可在同区挂载机执行")
    args = parser.parse_args()
    try:
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            names = ("__main__.py", "tide_service.py", "开跑.md", "program.pyz")
            helpers = ("tide-perms.py", "tide-io.py")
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
                subprocess.run([sys.executable, "-u", str(helper), "--root", str(args.root),
                                "--public", "--apply"], check=True)
                return
            args.action = "upgrade"
            args.package = Path(directory) / "program.pyz"
            args.package.write_bytes(files["program.pyz"])
            manage(args, tools=tools)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"INSTALL {exc}\n")


if __name__ == "__main__":
    main()
