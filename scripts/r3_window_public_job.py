"""Public R3 job entry. The same file can also be used as a ModelArts code-directory entry."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path)
    args, _ = parser.parse_known_args()
    here = Path(__file__).resolve().parent
    if args.run_dir:
        root = args.run_dir.resolve(strict=True).parents[1]
    elif here.name == "r3-efs-v6" and here.parent.name == "releases":
        root = here.parents[1]
    elif here.name == "r3-job-03":
        root = here.parent
    else:
        root = here
    runtime = root / "r3-job-03/runtime.pyz"
    if not runtime.is_file():
        parser.error("找不到本批运行程序，请先将更新包 03 解到 EFS 运行根，或传 --run-dir 指定该批账本")
    options = sys.argv[1:]
    if options in (["--help"], ["-h"]):
        options = ["--run-dir", str(root / "runs/r3-ab-v6"), *options]
    os.execv(sys.executable, [sys.executable, "-B", "-u", str(runtime), *options])


if __name__ == "__main__":
    main()
