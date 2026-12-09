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

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "runq"))


def read(path, default=None):
    try:
        return json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return default


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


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
    if "561103" in low or "failed to parsedynamickernels" in low:
        return (
            "OPERATOR",
            "operator_load",
            ("code=561103 " if "561103" in low else "")
            + "op="
            + ("Embedding" if "embedding" in low else "unknown"),
        )
    if any(w in low for w in ("out of memory", "outofmemory", "oom ")):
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
            "overflowerror",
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
    receipt = area / f"application-r{rank}.json"
    trace = area / f"rank-{rank}.log"
    result = area / f"result-r{rank}.json"
    diag = read(state / "debug" / "generations" / key(task) / f"{generation}.json")
    env.update(
        TIDE_SITE_ROOT=site["root"],
        TIDE_SITE_NAME=site["site"],
        TIDE_SITE_INPUTS=str(Path(site["root"]) / "base/inputs"),
        TIDE_SITE_STATE=str(state),
        TIDE_SITE_RESULT=str(result),
        TIDE_SITE_REVISION=str(releases["revision"]),
        TIDE_SITE_CHECKPOINTS=str(area / "checkpoints"),
        TIDE_SITE_DIAGNOSTIC="1" if diag else "0",
        PYTHONPATH=os.pathsep.join(
            [str(HERE), str(HERE / "runq"), str(app), env.get("PYTHONPATH", "")]
        ),
    )
    if diag:
        env["TIDE_SITE_DIAGNOSTIC_STEPS"] = str(diag["steps"])
    started = time.monotonic()
    world = int(env["RUNQ_WORLD_SIZE"])
    record = dict(
        task=task,
        generation=generation,
        rank=rank,
        world=world,
        variant=env["RUNQ_VARIANT"],
        revision=releases["revision"],
        implementation=releases["implementation"],
        resume=env.get("RUNQ_RESUME_MANIFEST"),
        source_sha256=releases["application_sha256"],
        runq_commit=releases["runq"],
        at=time.time(),
        diagnostic=bool(diag),
    )
    write(receipt, dict(record, phase="started"))
    with trace.open("wb") as log:
        try:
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
        except OSError as exc:
            log.write(str(exc).encode(errors="replace"))
            rc = 1
    elapsed = time.monotonic() - started
    if not rc:
        try:
            product = read(result, {})
            if not isinstance(product, dict) or (
                rank == 0
                and any(k not in product for k in meta.get("result_fields", []))
            ):
                raise ValueError("missing required scientific result")
            json.dumps(product, allow_nan=False)
        except (ValueError, TypeError) as exc:
            with trace.open("ab") as f:
                f.write(str(exc).encode())
            rc = 1
    if rc or diag:
        with trace.open("rb") as f:
            f.seek(max(0, trace.stat().st_size - 65536))
            category, phase, fact = classify(f.read().decode(errors="replace"))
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
        from runqlib.container import atomic_json

        # The first failing rank may be any member of the group.
        atomic_json(
            state / "errors" / key(task) / f"{generation}.json", event, replace=False
        )
        write(area / f"error-r{rank}.json", event)
        write(state / "errors" / key(task) / f"{generation}-r{rank}.json", event)
        if not diag and category in ("NUMERIC", "OOM") and meta.get("diagnostic"):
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
            write(
                state / "debug" / "pending" / f"{key(task)}-{generation}.json",
                dict(task=task, generation=generation, signature=signature),
            )
        print(msg, flush=True)
    write(receipt, dict(record, phase="finished", rc=rc, elapsed=elapsed))
    return (rc or 79) if diag else rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
