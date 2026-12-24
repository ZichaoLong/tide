"""Run an ordinary application in its pinned working directory and retain a short diagnosis."""

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from site_metrics import write
from task_codes import short_code
from result_contract import check_execution, publish_access, read_fields

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "runq"))


def read(path, default=None):
    try:
        return json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return default


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def device_failure(text):
    """Do not spend a capacity tier on a host allocation failure or a generic signal."""
    low = text.lower()
    return bool(re.search(r"out of memory[^\n]*\bnpu\s*\d+", low)) or any(s in low for s in (
        "npu out of memory", "npuoutofmemory", "cuda out of memory",
        "acl_error_rt_memory_allocation", "torch.outofmemoryerror", "torch.accelerator.outofmemoryerror"))


def inspection(env, state, task, generation, area):
    """Only constraints carried by the winning claim can select the diagnostic payload."""
    flag = env.get("RUNQ_INSPECTION")
    if flag is None:
        from runqlib.work_ledger import Journal

        journal = Journal.for_rank(state, task)
        claim = journal.get(task)
        if (claim["generation"] != generation or journal.attempt(claim) != area
                or not journal.same_claim(claim)):
            raise ValueError("execution claim was fenced")
        spec = claim.get("inspection_spec") if claim.get("inspection") else None
        flag = "1" if claim.get("inspection") else "0"
    else:
        spec = json.loads(env.get("RUNQ_INSPECTION_SPEC") or "null")
    if flag == "0" and spec is None:
        return None
    if flag != "1" or not isinstance(spec, dict):
        raise ValueError("missing authoritative inspection parameters")
    for k, maximum in (("seconds", 3600), ("steps", 10000)):
        if type(spec.get(k)) is not int or not 1 <= spec[k] <= maximum:
            raise ValueError("invalid inspection " + k)
    argv = spec.get("argv")
    if argv is not None and (not isinstance(argv, list) or not argv or not all(isinstance(s, str) and s for s in argv)):
        raise ValueError("invalid inspection argv")
    if not isinstance(spec.get("signature"), str) or not spec["signature"]:
        raise ValueError("missing inspection signature")
    return spec


def classify(text):
    low = text.lower()

    def number(pattern):
        m = re.search(pattern, low)
        return re.sub(r"\s+", "", m.group(1)) if m else "?"

    frames = re.findall(r'File "([^"]+)", line (\d+), in ([^\n]+)', text)
    location = next(
        (
            f"{Path(path).name}:{line}"
            for path, line, _ in reversed(frames)
            if "/site-packages/" not in path and not path.startswith("<")
        ),
        "",
    )
    stage = next(
        (
            phase
            for phase in ("backward", "forward", "optimizer", "evaluation")
            if phase in low
        ),
        "application",
    )
    explicit = re.findall(r"^tide_failure_phase=([a-z_]+)$", low, re.M)
    if explicit:
        stage = explicit[-1]
    if "561103" in low or "failed to parsedynamickernels" in low:
        return (
            "OPERATOR",
            "operator_load",
            ("code=561103 " if "561103" in low else "")
            + "op="
            + ("Embedding" if "embedding" in low else "unknown"),
        )
    if any(w in low for w in ("out of memory", "outofmemory", "oom ", "acl_error_rt_memory_allocation")):
        need = number(r"(?:allocate|need=)\s*([\d.]+\s*[kmgt]i?b)")
        free = number(r"([\d.]+\s*[kmgt]i?b)\s+free")
        return (
            "OOM",
            stage if stage != "application" else "allocation",
            f"need={need} free={free} {location}".strip(),
        )
    if any(
        w in low
        for w in (
            "nonfinite",
            "non-finite",
            "floatingpointerror",
            "nan detected",
            "overflowerror", "gradientrangeerror", "arithmeticerror",
        )
    ):
        return (
            "NUMERIC",
            stage,
            next(
                (l.strip()[-120:] for l in reversed(text.splitlines()) if l.strip()), ""
            ),
        )
    if "permission denied" in low or "permissionerror" in low:
        return "PERMISSION", "filesystem", text.strip().splitlines()[-1][-128:]
    if "no explicit physical id" in low or "no granted accelerator" in low:
        return "DEVICE", "discovery", text.strip().splitlines()[-1][-128:]
    return (
        "EXIT",
        "application",
        next(
            (l.strip()[-120:] for l in reversed(text.splitlines()) if l.strip()),
            "empty log",
        ),
    )


def main(argv):
    # A running pre-005 instance can pick this release but its executor does not
    # pass the site flag. As in entry.py, shared_io also checks the actual parent.
    os.environ["RUNQ_SHARED_PUBLIC"] = "1"
    env = dict(os.environ)
    area = Path(env["RUNQ_ATTEMPT_DIR"])
    state = Path(env["RUNQ_WORKLOAD"])
    task = env["RUNQ_TASK"]
    generation = int(env["RUNQ_GENERATION"])
    rank = int(env["RUNQ_RANK"])
    releases = read(HERE / "identity.json")
    site = read(state / "site.json")
    app = HERE / "app"
    config = read(state / "descriptors" / (key(task) + ".json"))["task"]
    meta = config.get("metadata", {})
    if meta.get("runq_auxiliary") == "restore-check-v1":
        from trial_bridge import launch
        if argv != ["--restore-check"]:
            raise ValueError("unknown auxiliary command")
        return launch()
    profile = None
    if config.get("capacity") and meta.get("r4"):
        granted = next(v for v in config["variants"] if v["id"] == env["RUNQ_VARIANT"])
        env["TIDE_EXECUTION"] = granted["env"]["TIDE_EXECUTION"]
        profile = json.loads(env["TIDE_EXECUTION"])
    receipt = area / f"application-r{rank}.json"
    trace = area / f"rank-{rank}.log"
    result = area / f"result-r{rank}.json"
    invalid_claim = None
    try:
        diag = inspection(env, state, task, generation, area)
    except (ValueError, KeyError, TypeError) as error:
        invalid_claim = str(error)
        diag = None
    site_root = HERE.parents[1]
    env.update(
        TIDE_SITE_ROOT=str(site_root),
        TIDE_SITE_NAME=site["site"],
        TIDE_SITE_INPUTS=str(site_root / "base/inputs"),
        TIDE_SITE_STATE=str(state),
        TIDE_SITE_RESULT=str(result),
        TIDE_SITE_REVISION=str(releases["revision"]),
        TIDE_SITE_CHECKPOINTS=str(area / "checkpoints"),
        TIDE_SITE_DIAGNOSTIC="1" if diag else "0",
        TIDE_SITE_ALLOW_YIELD="1" if config.get("allow_yield") and not diag else "0",
        PYTHONPATH=os.pathsep.join(
            [str(HERE), str(HERE / "runq"), str(app), env.get("PYTHONPATH", "")]
        ),
    )
    if diag:
        env["TIDE_SITE_DIAGNOSTIC_STEPS"] = str(diag["steps"])
    else:
        env.pop("TIDE_SITE_DIAGNOSTIC_STEPS", None)
    started = time.monotonic()
    world = int(env["RUNQ_WORLD_SIZE"])
    record = dict(
        task=task,
        generation=generation,
        rank=rank,
        world=world,
        variant=env["RUNQ_VARIANT"],
        revision=releases["revision"],
        release=HERE.name,
        implementation=releases["implementation"],
        resume=env.get("RUNQ_RESUME_MANIFEST"),
        source_sha256=releases["application_sha256"],
        runq_commit=releases["runq"],
        executor_commits=sorted({p["labels"]["executor"] for p in json.loads(env.get("RUNQ_PARTICIPANTS", "[]"))
                                 if p.get("labels", {}).get("executor")}),
        at=time.time(),
        diagnostic=bool(diag or invalid_claim), execution_profile=profile,
    )
    try:
        opened_log = trace.open("xb")
    except FileExistsError:
        print(f"rev={record['revision']} {short_code(task)} g{generation} r{rank} 已有开工日志",
              file=sys.stderr, flush=True)
        return 1
    with opened_log as log:
        from runqlib.shared_io import set_file_mode
        set_file_mode(log.fileno(), trace.parent)
        write(receipt, dict(record, phase="started"))
        try:
            if invalid_claim:
                raise ValueError(invalid_claim)
            command = (diag.get("argv") or argv) if diag else argv
            proc = subprocess.Popen(
                command,
                env=env,
                cwd=app,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=bool(diag),
            )

            def relay(signum, frame):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            if diag:
                signal.signal(signal.SIGTERM, relay)
                signal.signal(signal.SIGINT, relay)
            try:
                rc = proc.wait(timeout=diag["seconds"] if diag else None)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = 124
                log.write(b"\ndiagnostic time budget exhausted\n")
            finally:
                if diag:
                    relay(signal.SIGTERM, None)
        except (OSError, ValueError) as exc:
            log.write(str(exc).encode(errors="replace"))
            rc = 1
    elapsed = time.monotonic() - started
    ack = read(area / "yield-ack.json", {})
    yielded = ack.get("request", {}).get("borrower_generation") == generation
    invalid_result = None
    if not rc and not diag and not yielded:
        try:
            publish_access(result)
            if rank == 0 or meta.get("r4"):
                fields = read_fields(meta, result)
                if profile:
                    check_execution(config, fields, record["variant"], generation, world)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            invalid_result = str(exc)[:180]
            with trace.open("ab") as f:
                f.write(("\n" + invalid_result + "\n").encode())
            rc = 1
    if rc or diag:
        with trace.open("rb") as f:
            f.seek(max(0, trace.stat().st_size - 65536))
            tail = f.read().decode(errors="replace")
            category, phase, fact = classify(tail)
        if invalid_claim:
            category, phase, fact = "DIAGNOSTIC", "admission", invalid_claim
        elif invalid_result:
            category, phase, fact = "RESULT", "acceptance", invalid_result
        if diag and not rc:
            category, phase, fact = (
                "PROBE",
                "completed",
                "representative run did not reproduce",
            )
        short = short_code(task)
        if meta.get("short") and meta["short"] != short:
            short += " " + str(meta["short"])[:24]
        msg = f"rev={record['revision']} {short} {record['variant']} g{generation} r{rank} {phase} {category} {fact}"
        event = dict(
            record,
            category=category,
            phase=phase,
            fact=fact,
            short=msg,
            elapsed=elapsed,
            rc=rc,
        )
        if category == "OOM" and not diag and (not profile or device_failure(tail)):
            try:
                mark = subprocess.run(
                    [env["RUNQ_CLI"], "mark", env["RUNQ_JOB_ID"], "phase", "--data",
                     json.dumps(dict(phase=phase, observation="oom", rank=rank))],
                    env=env, capture_output=True, timeout=5,
                )
                event["scheduler_evidence"] = "reported" if mark.returncode == 0 else "mark_failed"
            except (OSError, KeyError, subprocess.TimeoutExpired):
                event["scheduler_evidence"] = "mark_unavailable"
        from runqlib.shared_io import atomic_json

        write(area / f"error-r{rank}.json", event)
        write(state / "errors" / key(task) / f"{generation}-r{rank}.json", event)
        candidate = None
        if not diag and category in ("NUMERIC", "OOM") and "diagnostic" in meta:
            signature = key(
                json.dumps(
                    [
                        config.get("family", task),
                        record["variant"],
                        record["source_sha256"],
                        category,
                        phase,
                    ],
                    ensure_ascii=False,
                )
            )
            candidate = dict(task=task, generation=generation, signature=signature)
        if env.get("RUNQ_COORDINATED") == "1":
            write(state / "authority/failures" / f"{key(task)}-{generation}-{rank}.json",
                  dict(event=event, candidate=candidate))
        else:
            atomic_json(state / "errors" / key(task) / f"{generation}.json", event, replace=False)
            if candidate:
                write(state / "debug/pending" / f"{key(task)}-{generation}.json", candidate)
        print(msg, flush=True)
    write(receipt, dict(record, phase="yielded" if yielded else "finished", rc=rc, elapsed=elapsed))
    return (rc or 79) if diag else rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
