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
    args = parser.parse_args()
    try:
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            names = ("__main__.py", "tide_service.py", "开跑.md", "program.pyz")
            if "tide-perms.py" in bundle.namelist():
                names += ("tide-perms.py",)
            files = {name: bundle.read(name) for name in names}
            sums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
            if sums != json.loads(bundle.read("sha256.json")):
                raise ValueError("发行文件校验失败，请重新传输安装包")
        tools = (("tide-service.py", 0o755, files["tide_service.py"]), ("开跑.md", 0o644, files["开跑.md"]))
        if "tide-perms.py" in files:
            tools += (("tide-perms.py", 0o755, files["tide-perms.py"]),)
        with tempfile.TemporaryDirectory(prefix="tide-r4-install-") as directory:
            args.action = "upgrade"
            args.package = Path(directory) / "program.pyz"
            args.package.write_bytes(files["program.pyz"])
            manage(args, tools=tools)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"INSTALL {exc}\n")


if __name__ == "__main__":
    main()
