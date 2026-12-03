"""Admit immutable R3 trajectories on the two qualified Python runtimes.

The submitted plan binds the original task and byte-exact pre-cloud results.
Each run also binds the image from its own maflow allocation and the packages
observed in the worker. Checkpoint and training code see the original task.
This module is also shipped as a standalone file beside tide_portable.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


SOURCE = {"python": "3.12.13", "torch": "2.12.0+cpu", "torch-npu": "2.12.0.post3", "numpy": "2.5.2"}
TARGET = {"python": "3.12.3", "torch": "2.10.0", "torch-npu": "2.10.0.post4", "numpy": "1.26.4"}
IMAGE = "swr.cn-southwest-2.myhuaweicloud.com/lingxi_blue/zlong-ascend-dev:torch2.10-cann9.1-r1"
IMAGE_DIGEST = "sha256:99442d9e494fd9b7c7dd0c666c2598bcd076cf3084429a5f0967d4b6b1472c7f"
REGION = "cn-southwest-2"
LOCAL_CPU = "tide-r3-local-cpu"
LOCAL_NPU = "tide-r3-local-npu"
LOCAL_BACKENDS = {LOCAL_CPU: "cpu", LOCAL_NPU: "npu"}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_runtime(task):
    identity = task["source_identity"]
    return {"python": identity["python_version"], **identity["runtime_packages"]}


EFS_IMAGE = "l00580095-torch2.10-cann9.1-r1-arm64:r1"
EFS_910B_IMAGE = "l00580095-torch2.10-cann9.1-910b-r2-arm64:r2"
EFS_910B_MANIFEST = "sha256:10c9ecfc7d35eaefc474c26d3239c6e7e931813d219066b8f3065e5b04ea99d4"
EFS_910B_CONFIG = "sha256:354a19b4bad2f90c46c9580fd7b0145afbe7ad2f701539a7ee23d4158c0410a3"
EFS_910B_INSTALLER = "f57d48539e4b33033b81396478ffb757a373e9aa0addc4b99f150d477c14e6aa"
EFS_910B_GATHER = "ab92bbc18059bfba004b608f9eabe946ae96ae1630fdff19a1e146547de58a38"
EFS_910B_KERNELS = 96


def approved_efs_image(image, image_digest):
    return (image, image_digest) in ((EFS_IMAGE, IMAGE_DIGEST), (EFS_910B_IMAGE, EFS_910B_MANIFEST))


def active_allocation():
    """Read the deployment receipt from the worker's local environment."""
    if os.environ.get("TIDE_EFS_ALLOCATION"):
        manifest = json.loads(Path(os.environ["TIDE_EFS_ALLOCATION"]).read_bytes())
        return valid_allocation(manifest, os.environ["MAFLOW_RUN"])
    manifest = json.loads((Path(os.environ["MAFLOW_OBS"]) / "inputs/runtime-allocation.json").read_bytes())
    return valid_allocation(manifest.get("manifest", manifest), os.environ["MAFLOW_RUN"])


def valid_allocation(manifest, name):
    if manifest.get("kind") == "efs":
        require(name and manifest["name"] == name and manifest["host"] and manifest["site"]
                and approved_efs_image(manifest["image"], manifest["image_digest"])
                and len(manifest["release"]) == 64 and all(c in "0123456789abcdef" for c in manifest["release"]), "different EFS allocation or image")
        if manifest["image"] == EFS_910B_IMAGE:
            ops = manifest.get("cann_ops") or {}
            require(manifest.get("image_config_digest") == EFS_910B_CONFIG
                    and manifest.get("image_digest_source") == "release_manifest_and_installed_910b_ops"
                    and ops.get("installer_sha256") == EFS_910B_INSTALLER
                    and ops.get("gather_v2_catalog_sha256") == EFS_910B_GATHER
                    and ops.get("verified_binaries") == EFS_910B_KERNELS,
                    "910B allocation lacks its registered image and installed operator evidence")
        return dict(manifest)
    allocation = {k: manifest.get(k) for k in ("name", "region", "image", "image_digest")}
    require(name and allocation == dict(name=name, region=REGION, image=IMAGE, image_digest=IMAGE_DIGEST),
            "runtime migration allocation does not match the submitted job and approved image")
    return allocation


def build_runtime_plan(task_path, *, prior_results=(), reserved_evaluation_tokens=0, local_cpu=False, local_site=None, efs=False):
    """Freeze one task and its ordered signal interruptions, oldest first.

    prior_results accepts result.json paths or {path,sha256} receipts. Its bytes
    are embedded once so the chain survives storage relocation and cold release.
    """
    task_bytes = Path(task_path).read_bytes()
    task = json.loads(task_bytes)
    parents = []
    for reference in prior_results:
        path = Path(reference["path"] if isinstance(reference, dict) else reference)
        data = path.read_bytes()
        sha = digest(data)
        if isinstance(reference, dict):
            require(reference.get("sha256") == sha, "declared predecessor SHA-256 differs")
        parents.append({"path": str(path.absolute()), "sha256": sha, "json": data.decode("utf-8")})
    plan = {"schema": "tide-runtime-migration/v1", "task": task["id"], "fingerprint": digest(task_bytes),
            "backend": task["device"].split(":")[0], "source_runtime": source_runtime(task),
            "target_runtime": dict(TARGET), "image": IMAGE, "image_digest": IMAGE_DIGEST,
            "prior_results": parents, "reserved_evaluation_tokens": reserved_evaluation_tokens}
    if efs:
        require(not local_cpu and not local_site, "conflicting EFS runtime placement")
        plan.update(placement="efs", image=EFS_IMAGE)
    if local_cpu:
        require(local_site in (None, LOCAL_CPU), "conflicting local runtime locations")
        local_site = LOCAL_CPU
    if local_site is not None:
        plan.update(site=local_site, target_runtime=dict(SOURCE), image=None, image_digest=None)
    history = history_for(plan, task, plan["fingerprint"])
    plan["evaluation"] = evaluation_plan(task, history, reserved_evaluation_tokens)
    return plan


def exact_link(task, current, previous):
    cp = previous["checkpoint"]
    train, resume = current["training"], current.get("resume") or {}
    require(resume.get("runtime_override") is True and resume.get("fallback_used") is False
            and resume.get("checkpoint_load", {}).get("status") == "exact"
            and resume.get("source_task_id") == task["id"]
            and resume.get("sha256") == cp["sha256"] and resume.get("state_sha256") == cp["state_sha256"]
            and resume.get("from_steps") == train["from_steps"] == cp["steps"]
            and resume.get("from_tokens") == train["from_tokens"] == cp["tokens"],
            "runtime attempt does not restore its exact predecessor")
    require(train["steps"] - train["from_steps"] == train["segment_steps"] >= 0
            and train["tokens"] - train["from_tokens"] == train["segment_tokens"] >= 0
            and train["tokens"] == train["steps"] * task["batch_size"] * task["sequence_length"]
            and train["tokens"] <= task["target_tokens"], "runtime continuation exposure differs")


def original_stage_start(task, result):
    train, resume = result["training"], result.get("resume") or {}
    initial = task.get("evaluation_start_tokens", 0)
    require(train.get("from_tokens") == initial and not resume.get("runtime_override"),
            "missing first attempt at the original stage start")
    if task.get("resume_checkpoint"):
        require(resume.get("sha256") == task["resume_checkpoint_sha256"] and resume.get("fallback_used") is False
                and resume.get("from_tokens") == initial and resume.get("checkpoint_load", {}).get("status") == "exact",
                "original stage parent differs from its declared checkpoint")
    else:
        require(not resume and initial == 0, "unexpected stage-start checkpoint")


def checkpoint_observation(task, fp, cp, runtime, *, parent, initial, evaluation, cause, origin):
    """Describe a durable generation without representing it as a completed worker."""
    start = parent["tokens"] if parent else task.get("evaluation_start_tokens", 0)
    steps = start // (task["batch_size"] * task["sequence_length"])
    resume = None
    if parent:
        resume = {"sha256": parent["sha256"], "from_tokens": start, "from_steps": steps,
                  "state_sha256": parent["state_sha256"], "source_task_id": task["id"],
                  "fallback_used": False, "runtime_override": True, "checkpoint_load": {"status": "exact"}}
    return {**{k: task[k] for k in ("id", "model_id", "phase", "source_identity")},
            "schema": "tide-r3-resume-observation/v1", "task_sha256": fp, "status": "checkpointed",
            "device": task["device"], "stop_reason": "published_checkpoint", "health": {"blocking_reasons": []},
            "training": {"steps": cp["steps"], "tokens": cp["tokens"], "from_steps": steps, "from_tokens": start,
                         "segment_steps": cp["steps"]-steps, "segment_tokens": cp["tokens"]-start},
            "resume": resume, "checkpoint": cp, "checkpoint_evidence": origin, "execution_runtime": runtime,
            "causality": cause, "validation_initial": initial, "evaluation": evaluation}


def history_for(plan, task, fingerprint):
    site = plan.get("site")
    local = site in LOCAL_BACKENDS
    require(site is None or (local and plan["backend"] == LOCAL_BACKENDS[site]),
            "unapproved execution site or local backend")
    if local:
        image_ok = (plan["image"], plan["image_digest"]) == (None, None)
    elif plan.get("placement") == "efs":
        image_ok = approved_efs_image(plan["image"], plan["image_digest"])
    else:
        image_ok = (plan["image"], plan["image_digest"]) == (IMAGE, IMAGE_DIGEST)
    require(plan["schema"] == "tide-runtime-migration/v1" and (plan["task"], plan["fingerprint"]) == (task["id"], fingerprint)
            and plan["backend"] == task["device"].split(":")[0] and plan["backend"] in ("cpu", "npu")
            and plan["source_runtime"] == source_runtime(task) == SOURCE and plan["target_runtime"] == (SOURCE if local else TARGET)
            and image_ok, "unapproved runtime plan or task identity")
    require(type(plan["reserved_evaluation_tokens"]) is int and plan["reserved_evaluation_tokens"] >= 0,
            "invalid original evaluation reservation")
    history, seen = [], set()
    previous_hashes = []
    allowed = {"declared_training_exposure_not_reached", "evaluation_incomplete", "checkpoint_load_not_verified",
               "causality_not_verified"}
    for reference in plan["prior_results"]:
        sha = digest(reference["json"].encode("utf-8"))
        require(sha == reference["sha256"] and sha not in seen, "predecessor result content or order differs")
        seen.add(sha)
        rec = json.loads(reference["json"])
        observation = rec.get("schema") == "tide-r3-resume-observation/v1"
        require(rec.get("schema") in ("tide-r3-resume-observation/v1", "pilot-r3-worker-result-v1")
                and rec["task_sha256"] == fingerprint
                and all(rec.get(k) == task[k] for k in ("id", "model_id", "phase", "source_identity"))
                and (rec["status"], rec["stop_reason"]) == (("checkpointed", "published_checkpoint") if observation else ("budget_exhausted", "signal"))
                and not rec.get("failure_class") and not (set(rec["health"]["blocking_reasons"]) - allowed),
                "predecessor is not a signal-only interruption of this task")
        cp, train = rec["checkpoint"], rec["training"]
        require(cp.get("sha256") and cp.get("state_sha256") and 0 < cp.get("size_bytes", 0)
                and cp["steps"] == train["steps"] and cp["tokens"] == train["tokens"]
                and cp["tokens"] == cp["steps"] * task["batch_size"] * task["sequence_length"]
                and 0 <= cp["tokens"] <= task["target_tokens"], "predecessor checkpoint exposure differs")
        require(type(rec["evaluation"]["tokens"]) is int and rec["evaluation"]["tokens"] >= 0,
                "invalid observed predecessor evaluation")
        if observation:
            require(plan.get("placement") == "efs" and rec.get("execution_runtime") and rec.get("checkpoint_evidence") in ("live_save", "sealed_crash")
                    and rec.get("validation_initial", {}).get("status") == "completed", "incomplete checkpoint observation")
        if observation and rec["checkpoint_evidence"] == "sealed_crash":
            receipt = rec.get("crash_receipt_sha256", "")
            require(len(receipt) == 64 and all(c in "0123456789abcdef" for c in receipt), "missing sealed crash receipt")
        if (train.get("segment_steps") or rec.get("causality")) and not (observation and rec["checkpoint_evidence"] == "sealed_crash"):
            require(rec.get("causality", {}).get("within_tolerance") is True, "unqualified predecessor causality")
        if history:
            exact_link(task, rec, history[-1])
        else:
            original_stage_start(task, rec)
        if "execution_runtime" in rec:
            verify_execution(rec, plan, previous_hashes, predecessor=True)
            prior = sum(item["evaluation"]["tokens"] for item in history)
            require(rec["evaluation"]["prior_attempt_tokens"] == prior and
                    rec["evaluation"]["cumulative_task_observed_tokens"] == prior + rec["evaluation"]["tokens"],
                    "cloud predecessor accounting disagrees with its ancestry")
        history.append(rec)
        previous_hashes.append(sha)
    return history


def evaluation_plan(task, history, reserved):
    """Reconcile the original reservation, including the existing 32-token causality allowance."""
    count = task.get("eval_tokens", 16384)
    start = task.get("evaluation_start_tokens", 0)
    initial = initial_index = None
    if history:
        for index, rec in enumerate(history):
            obs = rec.get("validation_initial", {})
            if (rec["training"]["from_tokens"] != start or obs.get("status") != "completed"
                    or "inherited_from" in obs):
                continue
            nll = obs.get("nll")
            require(obs.get("split") == "selection" and obs.get("tokens") == obs.get("requested_tokens") == count
                    and isinstance(nll, (float, int)) and not isinstance(nll, bool) and math.isfinite(nll),
                    "original stage evaluation is incomplete or invalid")
            initial, initial_index = obs, index
            break
        start = history[-1]["checkpoint"]["tokens"]
        require(initial is not None or start == task.get("evaluation_start_tokens", 0),
                "cannot re-evaluate the original selection observation at a later exposure")
    interval = task.get("eval_interval_tokens", 1048576)
    middle = max(0, (task["target_tokens"]-1)//interval-start//interval) if interval > 0 else 0
    future = 32 + (1 + middle + (initial is None)) * count
    if task.get("allow_confirmation"):
        future += task.get("confirmation_tokens", 131072)
    prior = sum(r["evaluation"]["tokens"] for r in history)
    return {"initial": initial, "initial_index": initial_index, "prior_observed_tokens": prior, "future_upper_bound": future,
            "additional_reservation": max(0, prior + 32 * len(history) + future - reserved)}


def read_plan(path, expected_sha, task, fingerprint):
    payload = Path(path).read_bytes()
    require(digest(payload) == expected_sha, "runtime plan SHA-256 differs")
    plan = json.loads(payload)
    history = history_for(plan, task, fingerprint)
    require(plan["evaluation"] == evaluation_plan(task, history, plan["reserved_evaluation_tokens"]),
            "runtime plan evaluation accounting differs")
    return plan, history


def inherited_evaluation(plan, task):
    observation = plan["evaluation"]["initial"]
    ref = plan["prior_results"][plan["evaluation"]["initial_index"]]
    return {**observation, "tokens": 0, "seconds": 0.0,
            "original_observed_tokens": observation["tokens"], "original_observed_seconds": observation.get("seconds"),
            "exposure": task.get("evaluation_start_tokens", 0),
            "inherited_from": {"path": ref["path"], "sha256": ref["sha256"], "field": "validation_initial",
                               "task_id": task["id"], "exposure": task.get("evaluation_start_tokens", 0)}}


def verify_execution(result, plan, prior_hashes, *, predecessor=False):
    runtime = result["execution_runtime"]
    local = runtime["run"] in LOCAL_BACKENDS
    if not predecessor:
        require((runtime["run"] if local else None) == plan.get("site"), "attempt ran at a different site")
    require(runtime["schema"] == "tide-runtime-attempt/v1" and runtime["prior_result_hashes"] == prior_hashes
            and runtime["observed"] == (SOURCE if local else TARGET) and runtime["declared"] == plan["source_runtime"]
            and result["device"].split(":")[0] == plan["backend"], "runtime execution receipt differs from plan")
    if local:
        allocation = runtime["allocation"]
        require(allocation.get("name") == runtime["run"] and allocation.get("backend") == plan["backend"] == LOCAL_BACKENDS[runtime["run"]]
                and allocation.get("host") and allocation.get("boot_id") and str(allocation.get("runq_id", "")).isdigit(),
                "local attempt lacks its runq allocation")
        if plan["backend"] == "npu":
            require(type(allocation.get("physical_chip")) is int and allocation["physical_chip"] >= 0
                    and result.get("physical_visibility") == str(allocation["physical_chip"]), "local NPU placement differs")
    else:
        allocation = valid_allocation(runtime["allocation"], runtime["run"])
        if not predecessor:
            require((allocation.get("kind") == "efs") == (plan.get("placement") == "efs"), "different runtime placement")
            require((allocation["image"], allocation["image_digest"]) == (plan["image"], plan["image_digest"]),
                    "attempt ran in a different image from the bound plan")


def verify_result(task, result, plan, history, plan_sha):
    verify_execution(result, plan, [row["sha256"] for row in plan["prior_results"]])
    require(result["execution_runtime"]["runtime_plan_sha256"] == plan_sha and result["task_sha256"] == plan["fingerprint"]
            and all(result.get(k) == task[k] for k in ("id", "model_id", "phase", "source_identity")),
            "cloud result belongs to a different task or runtime plan")
    require(type(result["evaluation"]["tokens"]) is int and 0 <= result["evaluation"]["tokens"] <= plan["evaluation"]["future_upper_bound"] - 32
            and result["evaluation"]["prior_attempt_tokens"] == plan["evaluation"]["prior_observed_tokens"]
            and result["evaluation"]["cumulative_task_observed_tokens"] ==
            plan["evaluation"]["prior_observed_tokens"] + result["evaluation"]["tokens"],
            "migrated evaluation accounting differs")
    if history:
        exact_link(task, result, history[-1])
        if plan["evaluation"]["initial"] is not None:
            require(result["validation_initial"] == inherited_evaluation(plan, task),
                    "migrated attempt changed the stage's original selection loss")
    else:
        original_stage_start(task, result)


def reviewed_result(task, result, entry):
    from .continuation3 import CheckedAttemptResult
    ref = entry["runtime_plan"]
    plan, history = read_plan(ref["path"], ref["sha256"], task, result["task_sha256"])
    verify_result(task, result, plan, history, ref["sha256"])
    checked = CheckedAttemptResult(result)
    origin = history[0] if history else result
    if task.get("resume_checkpoint"):
        origin = {**origin, "resume": {**origin["resume"], "path": task["resume_checkpoint"]}}
    checked.origin = origin
    if entry.get("checkpoint_path"):
        checked.relocated_checkpoint = entry["checkpoint_path"]
    return checked
