"""Bind a frozen R3 trajectory to its runq reservation and validate checkpoint handoffs."""

import hashlib
import json
import os
from pathlib import Path
import socket
import resource
import time

from tide_portable import observed_runtime, read, require


def resolve(area, task, *, world, frozen, account=False, cloud=True, cloud_runtime=None):
    """Check resources and actual software before constructing any model or optimizer."""
    import torch
    import runtime_migration3 as migration

    device = os.environ.get("RUNQ_DEVICE")
    require(
        device in ("cpu", "npu:0") and os.environ.get("RUNQ_JOB_ID", "").isdigit(),
        "worker requires a concrete runq allocation",
    )
    backend = device.split(":")[0]
    threads = int(os.environ["RUNQ_THREADS"])
    require(threads > 0 and (backend != "cpu" or world == 1), "unsupported CPU threads or rank count")
    attempt = area.parents[1] / "task.json"
    if os.environ.get("TIDE_R3_SITE"):
        request = read(attempt)
        require(
            request["backend"] == backend and request["threads"] == threads,
            "runq grant differs from the frozen attempt resource request",
        )
    runtime = observed_runtime()
    if os.environ.get("TIDE_SITE_STATE"):
        expected = cloud_runtime or migration.source_runtime(task)
        require(runtime == expected, "site runtime differs from frozen training plan")
        site = os.environ["TIDE_SITE_NAME"]
        allocation = os.environ["RUNQ_JOB_ID"]
        chip = int(os.environ["RUNQ_PHYSICAL_CHIP"]) if backend == "npu" else None
    elif backend == "cpu":
        receipt = read(os.environ["TIDE_EFS_ALLOCATION"])
        site = os.environ["TIDE_R3_SITE"]
        require(
            site == "local-cpu"
            and receipt["site"] == site
            and receipt["name"] == os.environ["MAFLOW_RUN"]
            and receipt["host"] == socket.gethostname()
            and runtime == migration.SOURCE
            and migration.source_runtime(task) == runtime,
            "different local CPU allocation or runtime",
        )
        allocation, chip = receipt["name"], None
    elif account or not cloud:
        require(runtime == migration.SOURCE == migration.source_runtime(task), "different local NPU runtime")
        site, allocation = migration.LOCAL_NPU, os.environ.get("MAFLOW_RUN", migration.LOCAL_NPU)
        chip = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    else:
        receipt = migration.active_allocation()
        require(
            runtime == migration.TARGET and (cloud_runtime is None or runtime == cloud_runtime),
            "different target NPU runtime",
        )
        site, allocation = receipt.get("site", receipt["name"]), receipt["name"]
        chip = int(os.environ["RUNQ_PHYSICAL_CHIP"])
    from pilotlab import worker3 as w

    identity = task["source_identity"]
    declared = {
        **identity,
        "python_version": runtime["python"],
        "runtime_packages": {k: runtime[k] for k in identity["runtime_packages"]},
    }
    w.validate_source_identity({**task, "source_identity": declared}, frozen.directory / "data")
    actual = {**task, "cpu_threads": threads}
    dev = w.initialize(device, actual)
    require(
        torch.get_num_threads() == threads and torch.get_num_interop_threads() == 1,
        "framework thread configuration differs from grant",
    )
    profile = dict(
        backend=backend,
        site=site,
        runtime=runtime,
        requested_threads=threads,
        threads=threads,
        intraop=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        omp=os.environ.get("OMP_NUM_THREADS"),
        mkl=os.environ.get("MKL_NUM_THREADS"),
        openblas=os.environ.get("OPENBLAS_NUM_THREADS"),
    )
    return actual, dev, profile, allocation, chip


def compare_contract(cp, task, w, legacy_backend):
    """First check the producing configuration against the unmodified scientific input."""
    saved = cp.get("execution_profile")
    backend, threads = (
        (saved["backend"], saved["threads"]) if saved else (legacy_backend, task["cpu_threads"])
    )
    require(
        backend in ("cpu", "npu") and type(threads) is int and threads > 0,
        "invalid producing checkpoint configuration",
    )
    source = {**task, "cpu_threads": threads}
    require(
        cp["source_identity"] == task["source_identity"] and cp["contract"] == w.contract(source, backend),
        "checkpoint science contract or producing resource configuration differs",
    )
    if saved:
        require(
            saved["intraop"] == saved["requested_threads"] == threads and saved["interop"] == 1,
            "checkpoint records inconsistent grants",
        )
    return source, backend


def qualified_thread_change(evidence, model, binding, batch, next_batch, runtime, old, new):
    entry = evidence.get("models", {}).get(model, {})
    return (
        evidence.get("schema") == "tide-r3-cpu-profiles/v1"
        and evidence.get("runtime") == runtime
        and evidence.get("comparison", {}).get("reference_threads") == old
        and binding is not None
        and entry.get("binding") == binding
        and entry.get("batch") == batch
        and next_batch in (None, batch)
        and all(entry.get("threads", {}).get(str(n), {}).get("qualified") for n in (old, new))
    )


def admit_restore(
    cp,
    original_task,
    w,
    profile,
    *,
    legacy_backend="npu",
    allow_cpu_parent=False,
    binding=None,
    next_batch=None,
):
    fork = original_task.get("foundation_parent")
    if fork and next_batch is not None and cp["source_identity"] != original_task["source_identity"]:
        # Only the content-addressed development parent may cross the source boundary.
        # The caller has already verified the full file and live state digest. Subsequent
        # rank resumes retain the normal exact source, batch and trajectory checks.
        producer = cp["source_identity"]
        identity = hashlib.sha256(json.dumps(producer, ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        require(identity == fork["source"] and cp["state_sha256"] == fork["state_sha256"]
                and cp["task_id"] == fork.get("task_id", original_task["id"]) and cp["tokens"] == fork["tokens"],
                "different source or state at the foundation fork")
        original_task = {**original_task, "source_identity": producer}
    source, backend = compare_contract(cp, original_task, w, legacy_backend)
    old = source["cpu_threads"]
    if cp.get("execution_profile") and backend == profile["backend"]:
        require(
            cp["execution_profile"]["runtime"] == profile["runtime"],
            "new checkpoint producing runtime differs",
        )
    if backend != profile["backend"]:
        # This one-way fork is the existing CPU-parent replay with explicit destination RNG initialization.
        require(
            allow_cpu_parent
            and backend == "cpu"
            and profile["backend"] == "npu"
            and old == profile["threads"]
            and cp["rng"]["npu"] is None,
            "cross-backend checkpoint continuation is not qualified for this boundary",
        )
    elif old != profile["threads"]:
        require(
            backend == "cpu" and os.environ.get("TIDE_R3_THREAD_TRANSITION") == "1",
            f"restore requires producing width {old} or explicit qualified CPU thread change",
        )
        evidence = read(Path(__file__).resolve().parents[1] / "cpu-profiles.json")
        new = profile["threads"]
        require(
            qualified_thread_change(
                evidence,
                original_task["model_id"],
                binding,
                original_task["batch_size"],
                next_batch,
                profile["runtime"],
                old,
                new,
            ),
            f"unqualified CPU thread transition {old} -> {new} for this model, batch and runtime",
        )
    return source, backend


def cpu_time():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def observed_usage(started, cpu_start):
    elapsed = time.monotonic() - started
    cpu = cpu_time() - cpu_start
    # The training worker and all math-library threads use this process. No data loader subprocesses.
    return dict(
        process_cpu_seconds=cpu, process_wall_seconds=elapsed, mean_cpu_cores=cpu / max(elapsed, 1e-9)
    )
