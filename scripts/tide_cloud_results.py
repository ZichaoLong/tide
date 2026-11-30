"""Read native TIDE evidence and replicate the verified cloud output objects to East OBS."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

from tide_cloud_allocation import PREFIX, PROJECT, wire
from tide_cloud_dispatch import object_key
from tide_portable import read, require, sha, write
from pilotlab.runtime_migration3 import TARGET, valid_allocation, verify_result, history_for


def resumed_first_update(area, region, prefix, claim):
    a = claim["attempt"]
    key = prefix + "/products/first-update/" + a + ".json"
    path = area / "attempts" / a / "first-update.json"
    if not path.exists():
        if not region.head(key):
            return
        region.download(key, path)
    proof = read(path)
    plan_path = area / "attempts" / a / "runtime-plan.json"
    origin = claim["row"]["resume"]
    require(proof["task"] == claim["task"] and proof["fingerprint"] == claim["fingerprint"]
            and proof["runtime_plan_sha256"] == sha(plan_path) and proof["runtime"] == TARGET
            and proof["status"] == "passed" and proof["from_steps"] == origin["steps"]
            and proof["steps"] == origin["steps"] + 1 and proof["restored"]["checkpoint_sha256"] == origin["sha256"]
            and proof["checkpoint_load"]["status"] == "exact" and proof["checkpoint_load"]["state_sha256"] == proof["state_sha256"]
            and all(math.isfinite(proof[k]) for k in ("loss", "grad_norm")), "invalid first update for " + a)
    valid_allocation(proof["allocation"], claim["job"])
    return {"at": time.time(), "job": claim["job"], "attempt": a, "from_steps":origin["steps"],
            "parent_sha256":origin["sha256"],
            "sha256":sha(path), "steps":proof["steps"], "state_sha256":proof["state_sha256"]}


def canary(area, state, region, prefix, claim):
    old = str(claim["row"]["legacy_id"])
    if old not in state["canaries"]:
        proof = resumed_first_update(area, region, prefix, claim)
        if proof:
            state["canaries"][old] = proof


def readback(region, key, h, size, node):
    before = region.head(key)
    require(before and before["size"] == size and before.get("sha256") in {None, h},
            "regional object metadata differs from native evidence")
    if node:
        from tide_cloud_submit import verify_object
        try:
            proof = verify_object(node, region, key, h, size)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
        else:
            require(proof == {"sha256":h, "size":size}, "allocated node returned a different readback")
            after = region.head(key)
            require(after and (after["size"], after["etag"], after.get("version")) ==
                    (size, before["etag"], before.get("version")), "regional object changed during node readback")
            return {**after, "verified_on":"guiyang/" + node["id"]}
    return {**region.stream(key, expected=h, etag=before["etag"]), "verified_on":"client"}


def checkpoint_object(region, key, target, artifact, node):
    h, size = artifact["sha256"], artifact["size"]
    if region.head(target):
        return
    src = region.head(key)
    require(src and src["size"] == size and src.get("sha256") in (None,h), "published checkpoint metadata differs")
    if src.get("sha256") == h or src["etag"].lower() == artifact["content_md5"].lower():
        region.copy_verified(key, target, h, size, content_md5=artifact["content_md5"])
        return
    source = readback(region, key, h, size, node)
    try:
        region.copy_verified(key, target, None, size, service={
            "store":region.side, "etag":source["etag"], "version":source.get("version"),
            "operation":"tide-native-checkpoint-" + h})
    except FileExistsError:
        # Another attempt can publish identical weights. The caller verifies the actual destination body.
        if not region.head(target):
            raise


def ingest(area, cache, region, east, prefix, claim, state, *, reader=None):
    a, fp = claim["attempt"], claim["fingerprint"]
    out = area / "attempts" / a
    canonical = "products/receipts/" + a + ".json"
    selected = claim.get("receipt_key", canonical)
    require(selected in {canonical, "products/reconciled/" + a + ".json"}, "invalid receipt recovery scope")
    receipt = out / ("receipt.json" if selected == canonical else "receipt-reconciled.json")
    location_suffix = ".location.json" if selected == canonical else ".reconciled.location.json"
    expected = claim.get("receipt_sha256")
    staged = area / "consolidation/native-files" / a
    if reader and expected and selected == canonical and (staged / "receipt.json").is_file() and not receipt.exists():
        require(sha(staged / "receipt.json") == expected, "staged receipt differs from the release")
        try:
            os.link(staged / "receipt.json", receipt)
        except FileExistsError:
            pass
    if not receipt.exists():
        region.download(prefix + "/" + selected, receipt, sha256=expected)
    if expected:
        require(sha(receipt) == expected, "recovered receipt does not match the node's publication")
    rec = read(receipt)
    frozen = read(area / "payload/production.json")
    require(rec["fingerprint"] == fp and rec["attempt"] == a and rec["task"] == claim["task"] and
            rec["job"] == claim["job"] and rec["descriptor_sha256"] == claim["digest"]
            and rec["runq"] == frozen["runq_commit"], "mismatched cloud receipt")
    east.put_file(PREFIX + "/attempts/" + a + "/" + receipt.name, receipt)
    platform = area / "allocations" / claim["job"] / "submitted.json"
    node = reader or ({"id":read(platform)["id"], "name":claim["job"]} if platform.is_file() else None)
    handoff = area / "cpu-handoff/plan.json"
    intent = read(handoff)["attempts"].get(a) if handoff.exists() else None
    anchor = intent.get("east_checkpoint") if intent else None
    discard = False
    if intent and rec["status"] in {"interrupted","failed"} and "result.json" in rec["artifacts"]:
        require(intent["job"] == claim["job"] and intent["fingerprint"] == fp and claim["backend"] == "cpu",
                "CPU rollback owner differs")
        ref = rec["artifacts"]["result.json"]
        require(ref["path"] == "products/attempts/" + a + "/result.json", "invalid retirement evidence scope")
        body = region.get_bytes(prefix + "/" + ref["path"], expected=ref["sha256"])
        import json
        raw = json.loads(body)
        discard = (raw.get("task_sha256") == fp and raw.get("stop_reason") == "signal" and
                   not raw.get("failure_class") and raw.get("status") == "budget_exhausted" and
                   (anchor is not None or (raw.get("phase") == "a1" and raw["training"]["steps"] == 0)))
    results = {}
    for name, artifact in rec["artifacts"].items():
        key = prefix + "/" + artifact["path"]
        require(artifact["path"] == "products/attempts/" + a + "/" + name and Path(name).name == name,
                "attempt published an artifact outside its scope")
        h, size = artifact["sha256"], artifact["size"]
        require(len(h) == 64 and all(c in "0123456789abcdef" for c in h), "invalid output digest")
        if discard and name == "checkpoint.pt":
            continue
        if name.endswith(".pt"):
            target = object_key(h)
            path = cache / h
            location = out / (name + location_suffix)
            if not location.exists():
                checkpoint_object(region, key, target, artifact, node)
                observed = readback(region, target, h, size, node)
                require(observed["size"] == size, "regional checkpoint body length differs")
                record = {"schema":"tide-cloud-checkpoint/v1", "key": target, "sha256": h, "size": size,
                          "path": str(path), "uri": region.uri(target), "etag":observed["etag"], "version":observed.get("version"),
                          "verified_sha256":h, "verified_unix": time.time(), "verified_on":observed["verified_on"],
                          "producer":{"job":claim["job"], "attempt":a, "fingerprint":fp,
                                      "receipt_sha256":sha(receipt)}}
                write(location, record)
            record = read(location)
            require(record["sha256"] == h and record["producer"]["receipt_sha256"] == sha(receipt),
                    "checkpoint readback belongs to different evidence")
            east.put_file(PREFIX + "/attempts/" + a + "/" + location.name, location)
            write(area / "regional-objects" / (h + ".json"), record)
        else:
            path = out / name
            if reader and (staged / name).is_file() and not path.exists():
                require(sha(staged / name) == h, "staged native evidence differs from the receipt")
                try:
                    os.link(staged / name, path)
                except FileExistsError:
                    pass
            if not path.exists():
                region.download(key, path, sha256=h)
            require(sha(path) == h, "native evidence changed")
            east.put_file(PREFIX + "/attempts/" + a + "/" + name, path, sha256=h)
        results[name] = str(path)
    if discard:
        native=read(results["result.json"])
        old=claim["row"]
        task=read(old["path"])
        original=(old.get("resume") or {}).get("sha256") or task.get("resume_checkpoint_sha256")
        require((anchor or {}).get("sha256") == original and native["id"] == claim["task"] and
                native["execution_runtime"]["adapter_sha256"] == frozen["files"]["runtime_migration3.py"],
                "retired CPU attempt does not match the verified East origin")
        if not anchor:
            # A fresh A1 has no optimizer work to migrate. Charge validation that
            # already happened and allow runq to start again at the frozen seed.
            plan_path = out / "runtime-plan.json"
            plan = read(plan_path)
            verdict = read(results["project-verdict.json"])
            signals = read(area / "cpu-handoff" / (claim["job"]+"-signals.json"))
            require(signals[a]["requested"] == "save_and_exit" and signals[a]["pid"] == verdict["worker_pid"]
                    and not plan["prior_results"] and not old.get("resume") and not task.get("resume_checkpoint")
                    and task["phase"] == "a1" and verdict["status"] == rec["status"] and verdict["task"] == task["id"]
                    and verdict["fingerprint"] == fp and verdict["execution_runtime"] == native["execution_runtime"]
                    and all(native["training"].get(k) == 0 for k in
                            ("from_steps","from_tokens","steps","tokens","segment_steps","segment_tokens"))
                    and not (set(native["health"]["blocking_reasons"]) - {"declared_training_exposure_not_reached",
                            "evaluation_incomplete","checkpoint_load_not_verified","causality_not_verified"}),
                    "unverified pre-update CPU handoff")
            verify_result(task, native, plan, [], sha(plan_path))
        observed=native["evaluation"]["tokens"]
        require(type(observed) is int and 0 <= observed <= read(out/"runtime-plan.json")["evaluation"]["future_upper_bound"],
                "invalid discarded attempt exposure")
        # Keep the cost of its evaluated tokens and its causality check. Only the
        # unspent part of the existing reservation can cover the new attempt.
        reserved=old.get("reserved_evaluation_tokens",0)+claim["reserved_evaluation_tokens"]
        credit=max(0,reserved-observed-32)
        proof={"attempt":a,"fingerprint":fp,"result_sha256":sha(results["result.json"]),"receipt_sha256":sha(receipt),
               "east_checkpoint":anchor,"discarded_train_tokens":native["training"]["segment_tokens"],
               "observed_evaluation_tokens":observed,"carried_reservation":credit}
        if not anchor:
            proof.update(restart_origin="frozen_seed", seed=task["seed"], signal=signals[a])
        write(out/"rollback.json",proof)
        east.put_file(PREFIX+"/attempts/"+a+"/rollback.json",out/"rollback.json")
        claim.update(status="interrupted",rollback=proof,finished=rec["finished"])
        state["retries"][fp]={**old,"reserved_evaluation_tokens":credit}
        return
    admit_result(claim, state, results, rec, receipt, location_suffix, frozen["files"]["runtime_migration3.py"])


def admit_result(claim, state, results, rec, receipt, location_suffix, adapter_sha):
    out, fp = receipt.parent, claim["fingerprint"]
    status = rec["status"]
    require(status in ("completed", "interrupted", "failed"), "unrecognized project verdict")
    if "project-verdict.json" in results:
        verdict = read(results["project-verdict.json"])
        require(verdict["fingerprint"] == fp and verdict["task"] == claim["task"] and verdict["status"] == status,
                "transport does not match native project verdict")
    if status == "failed" and not {"result.json", "project-verdict.json"}.issubset(results):
        claim.update(status="failed", needs_relay=True,
                     reason=rec.get("error") or "worker exited without a native result")
        return
    native = read(results["result.json"])
    require(native["execution_runtime"]["adapter_sha256"] == adapter_sha,
            "result was produced by a different runtime adapter")
    path = out / "runtime-plan.json"
    task = read(claim["row"]["path"])
    plan = read(path)
    if status in ("completed", "interrupted"):
        require("checkpoint.pt" in results and native["checkpoint"]["sha256"] == Path(results["checkpoint.pt"]).name,
                "native result missing the exact terminal checkpoint")
        verify_result(task, native, plan, history_for(plan, task, fp), sha(path))
    evidence = {"result_path": results["result.json"], "verdict_path": results["project-verdict.json"],
                "runtime_plan_path": str(path), "receipt_path": str(receipt), "checkpoint_path": results.get("checkpoint.pt"),
                "task_path": claim["row"]["path"], "runq_status": status}
    if "checkpoint.pt" in results:
        location = out / ("checkpoint.pt" + location_suffix)
        evidence["checkpoint_receipt"] = {"path": str(location), "sha256": sha(location)}
    if status == "interrupted":
        record_interruption(claim, state, native, evidence["result_path"])
    else:
        # The native campaign can consume qualified negative recipe/capacity observations too.
        state["accepted"][fp] = evidence
        claim["status"] = "accepted" if status == "completed" else "failed"
        if status == "failed":
            claim["reason"] = native.get("failure_class") or native.get("stop_reason") or "failed native verdict"
    claim["finished"] = rec.get("finished")


def record_interruption(claim, state, native, result_path):
    claim["status"] = "interrupted"
    # A new owner must bind its own execution environment and prove its immediate parent.
    old = {k:v for k,v in claim["row"].items() if k not in ("cpu_thread_policy","thread_restart_from")}
    cp = native["checkpoint"]
    state["retries"][claim["fingerprint"]] = {
        **old, "prior_results":[*old["prior_results"], result_path],
        "reserved_evaluation_tokens":old.get("reserved_evaluation_tokens", 0) + claim["reserved_evaluation_tokens"],
        "resume":{"sha256":cp["sha256"], "size":cp["size_bytes"], "steps":cp["steps"]}}


def archive_outputs(area, east):
    import ma_oms
    from concurrent.futures import ThreadPoolExecutor
    source = area / "regional-objects"
    archive = area / "east-objects"
    archive.mkdir(parents=True, exist_ok=True)
    records = {p.stem: read(p) for p in source.glob("*.json") if not (archive / p.name).is_file()}
    if not records:
        return
    # Journal the exact membership before submit. New arrivals cannot change an OMS retry.
    pending = area / "output-transfers"
    pending.mkdir(parents=True, exist_ok=True)
    assigned = set()
    groups = []
    for path in sorted(pending.glob("*.json")):
        hashes = read(path)["hashes"]
        assigned.update(hashes)
        if any(h in records for h in hashes):
            groups.append((path.stem, hashes))
    fresh = []
    for h in sorted(set(records) - assigned):
        key = object_key(h)
        previous = east.head(key)
        if previous:
            verified = east.stream(key, expected=h, etag=previous["etag"])
            require(verified["size"] == records[h]["size"], "existing authority object size differs")
            write(archive / (h + ".json"), {"uri": east.uri(key), "sha256":h, "size":verified["size"],
                                             "verified":time.time(), "source":"existing_east_readback"})
        else:
            fresh.append(h)
    for index in range(0, len(fresh), 16):
        hashes = fresh[index:index+16]
        name = "tide-r3-out-" + hashlib.sha256(wire(hashes)).hexdigest()[:36]
        write(pending / (name + ".json"), {"hashes": hashes})
        groups.append((name, hashes))
    def transfer(item):
        name, hashes = item
        keys = [object_key(h) for h in hashes]
        receipt = ma_oms.submit("guiyang", "east", keys, project=PROJECT, operation_id=name,
                                hashes=dict(zip(keys, hashes)))
        verified = ma_oms.wait(receipt, timeout=60)
        for row in verified["objects"]:
            h = row["sha256"]
            write(archive / (h + ".json"), {"uri": east.uri(row["destination_key"]), "sha256": h,
                  "size": row["size"], "verified": verified["verified_at"], "oms": verified["task_id"]})
    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in [pool.submit(transfer, g) for g in groups[:3]]:
            try:
                task.result()
            except TimeoutError:
                pass
