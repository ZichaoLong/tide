"""Migration preserves the original learning segment and exact predecessor state."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

from pilotlab.gate3 import read_evidence
from pilotlab.runtime_migration3 import (
    IMAGE, IMAGE_DIGEST, SOURCE, TARGET, build_runtime_plan, inherited_evaluation,
    read_plan, valid_allocation, verify_result,
)


def write(path, data):
    path.write_text(json.dumps(data, indent=2))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(tmp_path):
    identity = {"python_version": SOURCE["python"], "runtime_packages": {k: v for k, v in SOURCE.items() if k != "python"}}
    task = dict(id="one-a2", phase="a2", model_id="one", source_identity=identity, device="cpu",
                resume_checkpoint="/local/parent.pt", resume_checkpoint_sha256="0" * 64, batch_size=2,
                sequence_length=8, evaluation_start_tokens=48, target_tokens=128, eval_tokens=8, eval_interval_tokens=64)
    fp = write(tmp_path / "task", task)
    cp = dict(steps=4, tokens=64, path="/old/end.pt", sha256="a" * 64, state_sha256="b" * 64, size_bytes=20)
    initial = dict(status="completed", tokens=8, requested_tokens=8, nll=4.2, split="selection", seconds=1.2)
    result = {**{k: task[k] for k in ("id", "phase", "model_id", "source_identity")}, "task_sha256": fp,
              "schema": "pilot-r3-worker-result-v1", "status": "budget_exhausted", "stop_reason": "signal",
              "health": {"blocking_reasons": ["evaluation_incomplete"]}, "causality": {"within_tolerance": True},
              "evaluation": {"tokens": 8}, "validation_initial": initial, "checkpoint": cp, "device": "cpu",
              "resume": {"sha256": task["resume_checkpoint_sha256"], "fallback_used": False,
                         "runtime_override": False, "from_tokens": 48, "checkpoint_load": {"status": "exact"}},
              "training": {"from_tokens": 48, "from_steps": 3, "tokens": 64, "steps": 4,
                           "segment_tokens": 16, "segment_steps": 1}}
    old_sha = write(tmp_path / "before", result)
    plan = build_runtime_plan(tmp_path / "task", prior_results=[{"path": tmp_path / "before", "sha256": old_sha}],
                              reserved_evaluation_tokens=72)
    plan_sha = write(tmp_path / "plan", plan)
    allocation = dict(name="allocated-job", region="cn-southwest-2", image=IMAGE, image_digest=IMAGE_DIGEST)
    runtime = dict(schema="tide-runtime-attempt/v1", runtime_plan_sha256=plan_sha, observed=TARGET, declared=SOURCE,
                   allocation=allocation, run="allocated-job", prior_result_hashes=[old_sha])
    current = {**result, "execution_runtime": runtime, "status": "completed", "stop_reason": None,
               "evaluation": dict(tokens=8, prior_attempt_tokens=8, cumulative_task_observed_tokens=16),
               "validation_initial": inherited_evaluation(plan, task),
               "resume": {**result["resume"], "source_task_id": task["id"], "runtime_override": True,
                          "from_tokens": 64, "from_steps": 4, "sha256": cp["sha256"], "state_sha256": cp["state_sha256"]},
               "training": dict(tokens=128, steps=8, from_tokens=64, from_steps=4, segment_steps=4, segment_tokens=64)}
    return task, plan, plan_sha, result, current


def test_migrated_attempt_reopens_with_its_original_stage_parent(tmp_path):
    task, plan, checksum, before, current = inputs(tmp_path)
    assert plan["evaluation"]["future_upper_bound"] == 40 and plan["evaluation"]["additional_reservation"] == 8
    verify_result(task, current, plan, [before], checksum)
    write(tmp_path / "cloud", current)
    entry = {"task_path": str(tmp_path / "task"), "result_path": str(tmp_path / "cloud"),
             "runtime_plan": {"path": str(tmp_path / "plan"), "sha256": checksum}}
    _, result, evidence = read_evidence(entry)
    assert result.origin["training"]["from_tokens"] == 48 and result.origin["resume"]["path"] == task["resume_checkpoint"]
    assert result["training"]["from_tokens"] == 64 and evidence["runtime_plan"] == entry["runtime_plan"]
    with pytest.raises(ValueError, match="must be read together"):
        read_evidence({k: v for k, v in entry.items() if k != "runtime_plan"})


def test_efs_restart_binds_current_image_and_keeps_predecessor_image(tmp_path):
    from pilotlab import runtime_migration3 as m

    task, _, result = zero_step_inputs(tmp_path)
    fp = result["task_sha256"]
    old = build_runtime_plan(tmp_path / "task", efs=True)
    owner = dict(kind="efs", name="old", host="host", site="target", release="c"*64,
                 image=m.EFS_IMAGE, image_digest=m.IMAGE_DIGEST)
    runtime = result["execution_runtime"]
    result["execution_runtime"] = {**runtime, "allocation": owner, "run": "old",
                                   "runtime_plan_sha256": write(tmp_path / "old-plan", old)}
    before = write(tmp_path / "observation", result)
    plan = build_runtime_plan(tmp_path / "task", efs=True, prior_results=[tmp_path / "observation"])
    plan.update(image=m.EFS_910B_IMAGE, image_digest=m.EFS_910B_MANIFEST)
    plan, history = m.read_plan(tmp_path / "new-plan", write(tmp_path / "new-plan", plan), task, fp)
    assert history[0]["execution_runtime"]["allocation"] == owner
    with pytest.raises(ValueError, match="different image"):
        m.verify_execution(result, plan, [])
    updated = {**owner, "name": "new", "image": plan["image"], "image_digest": plan["image_digest"],
               "image_config_digest": m.EFS_910B_CONFIG, "image_digest_source": "release_manifest_and_installed_910b_ops",
               "cann_ops": dict(installer_sha256=m.EFS_910B_INSTALLER, gather_v2_catalog_sha256=m.EFS_910B_GATHER,
                               verified_binaries=m.EFS_910B_KERNELS)}
    replay = {**result, "execution_runtime": {**runtime, "run": "new", "allocation": updated, "prior_result_hashes": [before]}}
    m.verify_execution(replay, plan, [before])


def zero_step_inputs(tmp_path):
    task, _, _, before, current = inputs(tmp_path)
    task.update(id="one-a1", phase="a1", seed=7, evaluation_start_tokens=0)
    del task["resume_checkpoint"], task["resume_checkpoint_sha256"]
    fp = write(tmp_path / "task", task)
    original_plan = build_runtime_plan(tmp_path / "task")
    plan_sha = write(tmp_path / "original-plan", original_plan)
    raw = {**before, "id": task["id"], "phase":"a1", "task_sha256": fp, "resume": None,
           "training": dict.fromkeys(("tokens","steps","from_tokens","from_steps","segment_tokens","segment_steps"),0),
           "checkpoint": {**before["checkpoint"], "tokens":0, "steps":0},
           "validation_initial":{"status":"budget_exhausted","tokens":4,"requested_tokens":8},
           "evaluation":{"tokens":4,"prior_attempt_tokens":0,"cumulative_task_observed_tokens":4},
           "execution_runtime":{**current["execution_runtime"],"runtime_plan_sha256":plan_sha,
                                "adapter_sha256":"a"*64,"prior_result_hashes":[]}}
    return task, original_plan, raw


def test_preupdate_cpu_handoff_preserves_the_checkpoint_and_charges_partial_validation(tmp_path):
    task, original_plan, raw = zero_step_inputs(tmp_path)
    plan_sha = raw["execution_runtime"]["runtime_plan_sha256"]
    write(tmp_path / "cloud-start", raw)
    verify_result(task, raw, original_plan, [], plan_sha)
    local = build_runtime_plan(tmp_path / "task", prior_results=[tmp_path / "cloud-start"], local_cpu=True,
                               reserved_evaluation_tokens=original_plan["evaluation"]["future_upper_bound"])
    assert local["evaluation"]["initial"] is None
    assert local["evaluation"]["prior_observed_tokens"] == 4
    assert local["evaluation"]["additional_reservation"] == 4 + 32
    raw["failure_class"] = "capacity_error"
    write(tmp_path / "cloud-start", raw)
    with pytest.raises(ValueError, match="signal-only"):
        build_runtime_plan(tmp_path / "task", prior_results=[tmp_path / "cloud-start"], local_cpu=True)


def test_fresh_zero_step_dispatch_works_without_a_checkpoint_transfer(tmp_path):
    if not shutil.which("maflow") and not (Path.home()/".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    from tide_cloud_results import ingest
    task, plan, raw = zero_step_inputs(tmp_path)
    a = tmp_path/"attempts"/"old"
    a.mkdir(parents=True)
    (tmp_path/"payload").mkdir()
    (tmp_path/"cpu-handoff").mkdir()
    fp = raw["task_sha256"]
    write(a/"runtime-plan.json",plan)
    write(tmp_path/"payload/production.json",{"runq_commit":"release","files":{"runtime_migration3.py":"a"*64}})
    write(tmp_path/"cpu-handoff/plan.json",{"attempts":{"old":{"job":"allocated-job","fingerprint":fp,"east_checkpoint":None}}})
    write(tmp_path/"cpu-handoff/allocated-job-signals.json",{"old":{"pid":7,"requested":"save_and_exit"}})
    verdict = {"status":"failed","task":task["id"],"fingerprint":fp,"worker_pid":7,"execution_runtime":raw["execution_runtime"]}
    products = {}
    for name, body in (("result.json",raw),("project-verdict.json",verdict)):
        h = write(a/name,body)
        products[name] = {"path":"products/attempts/old/"+name,"sha256":h,"size":(a/name).stat().st_size}
    products["checkpoint.pt"] = {"path":"products/attempts/old/checkpoint.pt","sha256":"a"*64,"size":20}
    common = {"attempt":"old","job":"allocated-job","task":task["id"],"fingerprint":fp}
    write(a/"receipt.json",{**common,"descriptor_sha256":"d","runq":"release","status":"failed","finished":9,"artifacts":products})
    class MetadataOnly:
        def get_bytes(self, key, *, expected):
            assert key.endswith("/result.json") and expected == products["result.json"]["sha256"]
            return (a/"result.json").read_bytes()
        def put_file(self, key, source, **kwargs):
            assert not key.endswith(".pt")
    claim = {**common,"digest":"d","backend":"cpu","reserved_evaluation_tokens":100,
             "row":{"path":str(tmp_path/"task"),"prior_results":[]}}
    state = {"retries":{},"accepted":{}}
    ingest(tmp_path,tmp_path/"cache",MetadataOnly(),MetadataOnly(),"regional",claim,state)
    assert claim["rollback"]["restart_origin"] == "frozen_seed" and claim["rollback"]["seed"] == task["seed"]
    retry = state["retries"][fp]
    assert retry["prior_results"] == [] and not retry.get("resume")
    assert retry["reserved_evaluation_tokens"] == 100-4-32
    assert not (tmp_path/"regional-objects").exists()


def test_migration_rejects_changed_bytes_state_image_and_repeated_evaluation(tmp_path):
    task, plan, checksum, before, actual = inputs(tmp_path)
    for changed in ({"resume": {**actual["resume"], "state_sha256": "changed"}},
                    {"execution_runtime": {**actual["execution_runtime"], "observed": SOURCE}},
                    {"validation_initial": before["validation_initial"]},
                    {"evaluation": dict(tokens=16, prior_attempt_tokens=8, cumulative_task_observed_tokens=24)}):
        with pytest.raises(ValueError):
            verify_result(task, {**actual, **changed}, plan, [before], checksum)
    with pytest.raises(ValueError):
        valid_allocation(actual["execution_runtime"]["allocation"], "another-job")
    old_ref = plan["prior_results"][0]
    old_ref["json"] += "\n"
    with pytest.raises(ValueError, match="predecessor"):
        read_plan(tmp_path / "plan", write(tmp_path / "plan", plan), task, actual["task_sha256"])


def test_account_cpu_requires_local_allocation_and_preserves_original_initial_eval(tmp_path):
    from pilotlab.runtime_migration3 import LOCAL_CPU
    task, _, _, before, current = inputs(tmp_path)
    local = build_runtime_plan(tmp_path / "task", prior_results=[tmp_path / "before"], local_cpu=True)
    checksum = write(tmp_path / "local-plan", local)
    owner = dict(name=LOCAL_CPU, backend="cpu", host="host", boot_id="boot", runq_id=12)
    rt = dict(current["execution_runtime"], runtime_plan_sha256=checksum, observed=SOURCE, run=LOCAL_CPU, allocation=owner)
    result = {**current, "execution_runtime":rt}
    verify_result(task, result, local, [before], checksum)
    with pytest.raises(ValueError):
        verify_result(task, {**result, "execution_runtime":{**rt,"observed":TARGET}}, local, [before], checksum)
    cloud = build_runtime_plan(tmp_path / "task", prior_results=[tmp_path / "before"])
    with pytest.raises(ValueError, match="different site"):
        verify_result(task, result, cloud, [before], checksum)
    write(tmp_path / "npu", {**task, "device":"npu:0"})
    with pytest.raises(ValueError, match="backend"):
        build_runtime_plan(tmp_path / "npu", local_cpu=True)


def test_local_cpu_can_consume_a_qualified_cloud_interruption(tmp_path):
    from pilotlab.runtime_migration3 import history_for
    task, plan, checksum, before, current = inputs(tmp_path)
    middle = {**current, "status":"budget_exhausted","stop_reason":"signal",
              "training":dict(tokens=96,steps=6,from_tokens=64,from_steps=4,segment_steps=2,segment_tokens=32),
              "checkpoint":{**before["checkpoint"],"steps":6,"tokens":96}}
    write(tmp_path/"middle", middle)
    back = build_runtime_plan(tmp_path/"task",prior_results=[tmp_path/"before",tmp_path/"middle"],local_cpu=True)
    assert history_for(back,task,plan["fingerprint"])[-1]["execution_runtime"]["observed"] == TARGET
    assert back["evaluation"]["initial"] == before["validation_initial"]


def test_local_npu_resumes_cloud_npu_and_binds_its_chip(tmp_path):
    from pilotlab.runtime_migration3 import LOCAL_NPU
    task, _, _, before, result = inputs(tmp_path)
    task["device"] = "npu:0"
    fp = write(tmp_path/"task", task)
    before.update(device="npu:0", task_sha256=fp, execution_runtime={
        **result["execution_runtime"], "prior_result_hashes":[]}, evaluation={
        "tokens":8, "prior_attempt_tokens":0, "cumulative_task_observed_tokens":8})
    old = write(tmp_path/"before", before)
    plan = build_runtime_plan(tmp_path/"task", prior_results=[tmp_path/"before"], local_site=LOCAL_NPU)
    checksum = write(tmp_path/"plan", plan)
    owner = dict(name=LOCAL_NPU, backend="npu", host="host", boot_id="boot", physical_chip=5, runq_id=12)
    result.update(device="npu:0", physical_visibility="5", task_sha256=fp,
                  execution_runtime={**result["execution_runtime"], "runtime_plan_sha256":checksum,
                                     "observed":SOURCE, "run":LOCAL_NPU, "allocation":owner,
                                     "prior_result_hashes":[old]},
                  validation_initial=inherited_evaluation(plan, task))
    verify_result(task, result, plan, [before], checksum)
    with pytest.raises(ValueError, match="placement"):
        verify_result(task, {**result, "physical_visibility":"7"}, plan, [before], checksum)
