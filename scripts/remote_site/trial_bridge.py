"""Run an isolated R5 restore-check via a release-picking, pre-trial join."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "runq"), str(HERE / "app")]
COMMAND = ["python3", "launch_rank.py", "--restore-check"]


def fallback(labels):
    versions = {"28": "3673c56c12fee96b94cae1dee650a7a5dfc3b1cd",
                "29": "bbd19a93506fe106079b9ee4e457927565c77b1a"}
    return labels.get("program") in versions and versions[labels["program"]] == labels.get("executor")


def compatible(labels, program):
    version = labels.get("program", "")
    return (
        isinstance(version, str) and len(version) == 2
        and version.isascii()
        and version.isdecimal()
        and (18 <= int(version) < 25 or fallback(labels))
        and labels.get("release_picker") == labels.get("reception_tiles") == "1"
        and labels.get("implementation") == program["implementation"]
        and bool(labels.get("executor"))
    )


def verified_predecessors(program, entry):
    # Frozen 026 on this batch uses the same restoration, training, timing and
    # peak measurement. Only completed receipts, never a launch capability.
    if (program.get("revision") == 27 and program.get("batch") == "tide-r5-b5f3c2163a99"
            and program.get("implementation") == "e022c5db4c18893917e1d1bcdbe8fc4ca0847a6b119ce6b8fa710ccbd2405bf9"
            and program.get("application_sha256") == "66a0c0ca8b8354883eee59dd4830f63944c5a11a43ddc81ce8de48d4b341383d"
            and entry == "330457c9dd856ef6d4a2c303d35a71108712e8a0893ea5a51966cd2b1874e250"):
        return ("6ea65523a8805ec0e8ad104b3b9da42099c463cb837bc540522a2edd70030dc5",)
    return ()


def attach(manager, program):
    from runqlib.work_aux import Bridge
    from r4_dispatch import trial_entry

    manager.bridge = Bridge(
        manager.j, COMMAND, trial_entry(), HERE.name, lambda labels: compatible(labels, program),
        verified_predecessors=verified_predecessors(program, trial_entry()), fallback=fallback,
    )


def launch():
    from runqlib.work_aux import run_check
    from r4_dispatch import trial_entry

    from r4_dispatch import expandable
    return run_check(trial_entry(), HERE.name, [sys.executable, "-B", str(HERE / "trial_bridge.py")],
                     eligible=expandable)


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
