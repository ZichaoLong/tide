"""Run an isolated R5 restore-check via a release-picking, pre-trial join."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "runq"), str(HERE / "app")]
COMMAND = ["python3", "launch_rank.py", "--restore-check"]


def compatible(labels, program):
    version = labels.get("program", "")
    return (
        isinstance(version, str) and len(version) == 2
        and version.isascii()
        and version.isdecimal()
        and 18 <= int(version) < 25
        and labels.get("release_picker") == labels.get("reception_tiles") == "1"
        and labels.get("implementation") == program["implementation"]
        and bool(labels.get("executor"))
    )


def attach(manager, program):
    from runqlib.work_aux import Bridge
    from r4_dispatch import trial_entry

    manager.bridge = Bridge(
        manager.j, COMMAND, trial_entry(), HERE.name, lambda labels: compatible(labels, program)
    )


def launch():
    from runqlib.work_aux import run_check
    from r4_dispatch import trial_entry

    return run_check(trial_entry(), HERE.name, [sys.executable, "-B", str(HERE / "trial_bridge.py")])


def measure():
    from rank import classify, device_failure
    from runqlib.container import atomic_json
    from trial_rank import measure as restore

    area = Path.cwd()
    token = os.environ["RUNQ_TRIAL_TOKEN"]
    if (
        area != Path(os.environ["RUNQ_HOME"]).resolve() / "resize-trials" / token / "run"
        or area != Path(os.environ["RUNQ_ATTEMPT_DIR"]).resolve()
        or not os.environ["RUNQ_DEVICE"].startswith("npu:")
    ):
        raise ValueError("isolated NPU trial directory required")
    ticket = json.loads((area / "input.json").read_bytes())
    request = ticket["request"]
    program = json.loads((HERE / "identity.json").read_bytes())
    if (
        not compatible(request["labels"], program)
        or request["token"] != token
        or request["bridge_identity"] != HERE.name
    ):
        raise ValueError("trial and receiving environment differ")
    try:
        receipt = restore(ticket["metadata"]["r4"]["case"], HERE.parents[1] / "base/inputs", request)
    except Exception as error:
        failure = classify(str(error))[0].lower()
        reason = (
            "oom"
            if device_failure(str(error))
            else failure
            if failure in ("numeric", "operator")
            else "restore"
        )
        receipt = dict(error=reason, token=token)
    atomic_json(area / ("rank-" + os.environ["RUNQ_RANK"] + ".json"), receipt)


if __name__ == "__main__":
    measure()
