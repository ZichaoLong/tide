"""Pin all ranks of a newly opening generation to one compatible installed release."""

import json
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runq"))
from runqlib.container import read_json
from runqlib.shared_io import atomic_json


def main():
    root = HERE.parents[1]
    incoming = (root / "current").resolve(strict=True)
    identity = read_json(incoming / "identity.json")
    site = read_json(Path(os.environ["RUNQ_WORKLOAD"]) / "site.json")
    if (identity["base"], identity["implementation"]) != (site["base"], site["implementation"]):
        raise ValueError("已安装程序与该工作集不同")
    parts = json.loads(os.environ["RUNQ_PARTICIPANTS"])
    area = Path(os.environ["RUNQ_ATTEMPT_DIR"])
    record = dict(release=incoming.name, implementation=identity["implementation"], revision=identity["revision"],
                  controller_revisions=sorted({str(p["labels"]["program"]) for p in parts}))
    pointer = area / "site-program.json"
    if os.environ.get("RUNQ_COORDINATED") == "1" and int(os.environ["RUNQ_RANK"]) != 0:
        deadline = time.monotonic() + 180
        while not pointer.exists():
            if (area / "abort.json").exists() or time.monotonic() >= deadline:
                raise ValueError("等待 rank 0 发布此代程序超时")
            time.sleep(.15)
        record = read_json(pointer)
    elif not atomic_json(pointer, record, replace=False):
        record = read_json(pointer)
    release = record["release"]
    if not re.fullmatch(r"[a-f0-9]{64}", release):
        raise ValueError("无效的代次程序标识")
    program = root / "programs" / release
    identity = read_json(program / "identity.json")
    if (identity["revision"], identity["base"], identity["implementation"]) != (
            record["revision"], site["base"], site["implementation"]):
        raise ValueError("代次固定程序身份与本批不同")
    os.execv(sys.executable, [sys.executable, "-B", str(program / "rank.py"), *sys.argv[1:]])


if __name__ == "__main__":
    main()
