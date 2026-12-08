"""Export an R3 EFS evidence bundle on a mounted client with just Python's standard library."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import tempfile
from functools import lru_cache

from r3_efs.capacity import FOLLOW, SCREEN, validate_exclusion, validate_local_watch, validate_review, validate_target_oom
from r3_efs.sites import (CPU as CPU_SITE, LOCAL, TARGET as NPU_SITE, SITE_FINAL, SITE_SEAL,
                          assignment as task_assignment, field_transfer, independent_scope, model_seal, seal_hashes)

def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SITES = {CPU_SITE, NPU_SITE, LOCAL}


def hashed(value):
    return sha(wire(value))


def policy_revision(value):
    """Resource policy ID carried by each execution reservation."""
    return sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def fingerprint(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class Evidence:
    """Verify immutable cross-site records from the release, without a mount or tensor library."""

    def __init__(self, release, release_hash, owners, models, native):
        self.release, self.release_hash, self.owners, self.models = release, release_hash, owners, models
        check(owners.keys() == models.keys() and set(owners.values()) <= {CPU_SITE, NPU_SITE}, "跨站初始模型归属不全")
        self.bindings = {b: m for m, row in models.items() for b in (row["binding"], row.get("development_binding", row["binding"]))}
        self.extra_specs = {}
        self.native = native
        catalog = json.loads((release / "release.json").read_bytes())
        self.require_state_digest = catalog["schema"] == "tide-r3-efs/v6"
        files = catalog["files"]
        self.capacity_protocol = "r3_efs/capacity.py" in files
        default = (release / "execution-policy.json").read_bytes()
        check(sha(default) == files["execution-policy.json"]["sha256"], "发布的默认资源策略摘要不符")
        self.default_policy = policy_revision(json.loads(default))
        self.seal_hashes = seal_hashes(files)
        self.spec = lru_cache(maxsize=None)(self._spec)
        self.plan = lru_cache(maxsize=None)(self._plan)

    def _spec(self, binding):
        check(binding in self.bindings, "未知冻结模型绑定")
        if binding in self.extra_specs:
            return self.extra_specs[binding]
        data = (self.release / "specs" / (binding + ".json")).read_bytes()
        check(sha(data) == binding, "冻结模型绑定摘要不符")
        return json.loads(data)

    def _plan(self, binding):
        # Reconstruct the exact small manifest emitted by tide_calibration_node.prepare.
        spec = self.spec(binding)
        path = self.release / "payload/bases" / spec["source"] / "base.json"
        body = path.read_bytes()
        check(sha(body) == spec["source_manifest"], "冻结源码清单摘要不符")
        base = json.loads(body)
        files, tasks = dict(base["files"]), {}
        for task, row in spec["tasks"].items():
            path = "tasks/" + task + ".json"
            h = hashed(row)
            files[path] = dict(sha256=h, size=len(wire(row)))
            tasks[task] = dict(path=path, fingerprint=h)
        freeze = {**base, "schema": "tide-portable/v1", "files": files, "tasks": tasks}
        return hashed({**spec, "tasks": {k: t["fingerprint"] for k, t in tasks.items()}, "freeze_sha256": hashed(freeze)})

    def foundation(self, fork, frozen, catalog):
        from r3_window_recovery_proof import verify_receipt

        model, binding = fork["model"], fork["binding"]
        row = self.models[model]
        spec = self.spec(binding)
        seeds = spec["seed_order"][:2]
        check(fork["schema"] == "tide-r3-foundation-fork/v1" and fork["producer_release"] == catalog["source_release"]
              and binding == row.get("development_binding", row["binding"]) == row["binding"]
              and fork["source"] == spec["source"] and fork["old_source"] != fork["source"]
              and fingerprint(fork["old_binding"]) and fork["old_binding"] != binding
              and fingerprint(fork["validation_release"]) and len(seeds) == len(set(seeds)) == 2
              and set(fork["parents"]) == set(map(str, seeds)), "基座资格证据与本批模型、来源或双种子不符")
        original = json.loads(frozen(f"specs/{fork['old_binding']}.json"))
        check(hashed(original) == fork["old_binding"] and original["source"] == fork["old_source"]
              and original["model"] == model and original["seed_order"][:2] == seeds,
              "迁移的原始基座、模型或配对种子不符")
        base_bytes = frozen(f"payload/bases/{fork['source']}/base.json")
        origin_bytes = frozen(f"payload/bases/{fork['old_source']}/base.json")
        base, origin = json.loads(base_bytes), json.loads(origin_bytes)
        check(sha(origin_bytes) == original["source_manifest"] and sha(base_bytes) == spec["source_manifest"]
              and origin["identity"] == fork["old_source"] and origin["files"].keys() == base["files"].keys()
              and all(base[k] == origin[k] for k in ("paths", "roots", "schema"))
              and {p for p, r in base["files"].items() if r != origin["files"][p]} == set(fork["changed_files"]),
              "新旧基座的实际差异与所登记的移植文件不符")
        check(base["identity"] == fork["source"] and fork["changed_files"] and
              all(base["files"][p]["sha256"] == h for p, h in fork["changed_files"].items()), "基座变更文件不符")
        for i, seed in enumerate(seeds):
            parent = fork["parents"][str(seed)]
            src = json.loads(frozen("window/results/" + parent["receipt"] + ".json"))
            point = src["checkpoints"][0]
            check(fingerprint(parent["receipt"]) and hashed(src) == parent["receipt"]
                  and src["status"] == "completed" and src["mode"] == "prefix" and src["model"] == model
                  and src["binding"] == fork["old_binding"] and src["release"] == fork["producer_release"]
                  and src["tokens"] == 1048576 and src["case"] == f"s{i}-prefix" and src["seed"] == seed
                  and point["sha256"] == parent["checkpoint"] and point["state_sha256"] == parent["state"]
                  and all(fingerprint(parent[k]) for k in ("receipt", "checkpoint", "state")),
                  "旧基座的原始父权重或状态回执不符")
        hashes = fork["local_screen_results"]
        check(len(hashes) == len(set(hashes)) == 2 and all(fingerprint(h) for h in hashes)
              and {"window/foundation/" + h + ".json" for h in hashes} ==
              {n for n in catalog["files"] if n.startswith("window/foundation/")}, "基座窗口原始回执不全")
        measured, restarts = set(), 0
        for h in hashes:
            v = json.loads(frozen("window/foundation/" + h + ".json"))
            j = v["work_order"]
            s = seeds.index(j["seed"])
            c = spec["cases"][j["case"]]
            parent = fork["parents"][str(j["seed"])]
            selection = v["records"][f"selection-{SCREEN}.json"]
            resume, ep = v["records"]["resume.json"], v["endpoint"]
            check(hashed(v) == h and hashed(j) == v["task_sha256"] and v["task"] == j["id"]
                  and v["status"] == "completed" and v["mode"] == j["mode"] == "screen"
                  and v["release"] == fork["validation_release"] and v["binding"] == j["binding"] == binding
                  and v["model"] == j["model"] == model and v["case"] == j["case"] == f"s{s}-g64r4"
                  and v["batch"] == c["batch"] == 64 and v["ranks"] == c["ranks"] == 4 and v["seed"] == j["seed"]
                  and j["start_tokens"] == c["start"] == 1048576 and j["target_tokens"] == v["tokens"] == SCREEN
                  and c["parent"]["sha256"] == v["parent"] == parent["checkpoint"]
                  and c["parent"]["state_sha256"] == parent["state"]
                  and v["plan"] == v["execution_plan"] == self.plan(binding) == ep["plan"] == resume["plan"]
                  and ep["case"] == resume["case"] == v["case"]
                  and ep["seed"] == j["seed"] and ep["tokens"] == resume["tokens"] == selection["tokens"] == SCREEN
                  and selection["selection"]["nll"] == ep["nll"] and math.isfinite(ep["nll"])
                  and ep["coverage"] == resume["coverage"] == selection["coverage"] and fingerprint(ep["coverage"])
                  and ep["checkpoints"] == resume["ranks"] and len(v["checkpoints"]) == len(ep["checkpoints"]) == 4,
                  "新版基座本机双种子初筛身份或实测不符")
            for i, (body, part) in enumerate(zip(v["checkpoints"], resume["ranks"])):
                check(body["rank"] == i and body["sha256"] == part["sha256"] and body["state_sha256"] == part["state_sha256"]
                      and fingerprint(body["sha256"]) and fingerprint(body["state_sha256"])
                      and part["generation"] == v["run_generation"] and part["task_id"] == c["task"]
                      and part["coverage"] == ep["coverage"], "新版基座实测的各 rank 回执不符")
            measurements = v["measurements"]
            check(measurements["site"] == "local-window-npu" and measurements["runtime"] == spec["cloud_runtime"]
                  and measurements["train_tokens"] == 131072 and math.isfinite(measurements["train_tps"])
                  and measurements["train_seconds"] > 0
                  and measurements["train_tps"] == measurements["train_tokens"] / measurements["train_seconds"],
                  "新版基座本机校准的站点或训练计时不符")
            if j.get("verify_restart_after_updates"):
                check(s == 0 and j["verify_restart_after_updates"] == 4, "恢复边界或种子不符")
                verify_receipt(fork["restart_proof"], j, v, fork, spec)
                restarts += 1
            measured.add(j["seed"])
        check(measured == set(seeds) and restarts == 1, "新版基座缺少配对实测或跨代恢复")

    def transfers(self, history):
        """Validate all ancestry from genesis; no heartbeat or wall clock grants ownership."""
        current = {mid: (site, 0) for mid, site in self.owners.items()}
        for row in sorted(history, key=lambda x: (x["model"], x["epoch"])):
            mid = row["model"]
            check(mid in current, "改派模型不在本批")
            site, epoch = current[mid]
            target = row["target"]
            allowed = row == field_transfer() if self.require_state_digest else {target, site} == {CPU_SITE, NPU_SITE}
            check(allowed and row == dict(model=mid, source=site, target=target, epoch=epoch + 1,
                              release=self.release_hash), "跨站改派来源、代次或发布不符 " + mid)
            current[mid] = row["target"], row["epoch"]
        return current

    def recipe_ready(self, recipe, endpoints):
        """A recipe can arrive before its development receipts in an incremental transfer."""
        spec = self.spec(recipe["development_binding"])
        baseline = (spec["original_batch"], 1)
        choice = recipe["batch"], recipe["ranks"]
        rows = recipe["pairs"]
        basis = recipe["basis"]
        limit = recipe["calibration_endpoint"]
        candidates = set(map(tuple, spec["candidates"]))
        excluded = {}
        for row in recipe.get("capacity_exclusions", []):
            validate_exclusion(row, release=self.release_hash, binding=recipe["development_binding"],
                               model=self.bindings[recipe["development_binding"]], candidates=candidates)
            arm = row["batch"], row["ranks"]
            check(arm not in excluded and (limit is None or row["limit"] <= limit),
                  "重复排除或用后续阶段的证据更改此前选方")
            excluded[arm] = row["limit"]
        complete = True
        if basis == "audited_original_no_feasible_paired_alternative":
            check(choice == baseline and limit is None and excluded.keys() == candidates,
                  "不可用候选回退缺少冻结范围证明")
        else:
            check(limit in (SCREEN, FOLLOW) and rows and choice not in excluded, "选方缺少可用候选的配对证据")
        keys, timing_sites = set(), set()

        # A deferred/failed candidate never supplies a fake score or replaces baseline evidence.
        # Even with no remaining candidate, both baseline measurements must reach the target screen.
        if candidates and (self.capacity_protocol or excluded):
            stop = limit or SCREEN
            required = (candidates - excluded.keys()) | {baseline}
            for b, r in required:
                for seed in range(2):
                    ep = endpoints.get(f"s{seed}-g{b}r{r}@{stop}")
                    if ep is None:
                        complete = False
                    else:
                        timing_sites.add(ep["efs_timing"][0]["site"])
                        check(len(timing_sites) == 1, "候选与基线必须来自同一个计时站点")
        for pair in rows:
            b, r = pair["batch"], pair["ranks"]
            token = pair["tokens"]
            seed = spec["seed_order"].index(pair["seed"])
            check(seed in (0, 1) and (b, r) in map(tuple, spec["candidates"]) and (not limit or token == limit)
                  and (seed, b, r) not in keys, "选方配对种子或候选无效")
            check((b, r) not in excluded or token < excluded[b, r], "配对数值来自已排除阶段的候选")
            check(all(math.isfinite(pair[k]) for k in ("baseline_nll", "candidate_nll", "delta_nll",
                  "baseline_rate", "candidate_rate", "chip_hours", "hbm_mib"))
                  and pair["delta_nll"] == pair["candidate_nll"] - pair["baseline_nll"], "选方配对数值无效")
            keys.add((seed, b, r))
            a = endpoints.get(f"s{seed}-g{baseline[0]}r1@{token}")
            c = endpoints.get(f"s{seed}-g{b}r{r}@{token}")
            if a is None or c is None:
                complete = False
                continue
            timing_sites.update((a["efs_timing"][0]["site"], c["efs_timing"][0]["site"]))
            check(len(timing_sites) == 1, "选方的基线和候选必须来自同一个计时站点")
            check(all(a[k] == c[k] for k in ("seed", "model", "parent", "coverage", "stream_rng", "tokens", "selection_tokens", "plan"))
                  and pair["baseline_nll"] == a["nll"] and pair["candidate_nll"] == c["nll"]
                  and pair["delta_nll"] == c["nll"] - a["nll"] and pair["baseline_rate"] == a["rate"]
                  and pair["candidate_rate"] == c["rate"] and pair["chip_hours"] == c["chip_hours"]
                  and pair["hbm_mib"] == c["peak_mib"], "选方配对与开发原始端点不符")
        if basis == "paired_seed_spread_and_faster_on_both":
            check(keys == {(s, *choice) for s in (0, 1)} and all(p["candidate_rate"] > p["baseline_rate"] for p in rows)
                  and max(p["delta_nll"] for p in rows) <= abs(rows[0]["baseline_nll"] - rows[1]["baseline_nll"]),
                  "选中的加速配方不满足双种子质量和速度门禁")
        elif basis == "native_batch_after_paired_review":
            check(choice == baseline and {p[0] for p in keys} == {0, 1}, "双种子回退未选原配方")
            if self.capacity_protocol or excluded:
                check(keys == {(s, b, r) for s in (0, 1) for b, r in candidates - excluded.keys()},
                      "双种子回退缺少仍可用的候选配对")
        else:
            check(basis == "audited_original_no_feasible_paired_alternative", "未知选方依据")
        return complete

    def seal(self, value, scope=None):
        members = self.models.keys()
        if scope:
            check(scope == independent_scope(self.release_hash, scope["site"], self.models) and value.get("scope") == scope,
                  "封存的独立站点或职责范围不符")
            members = set(scope["models"])
        check(value["models"].keys() == members and value["schema"] == (SITE_SEAL if scope else "tide-segmented-confirmation-list/v1")
              and value["stage_a_status"] == "passed" and value["relation_count"] == 1032 and value["repeat_status"] == "cancelled"
              and value["matched_controls"] == 122 and all(value[k] == h for k,h in self.seal_hashes.items()),
              "封存名单的版本或范围不符")
        for mid, entry in value["models"].items():
            b = self.models[mid]["binding"]
            spec = self.spec(b)
            c = spec["cases"][entry["case"]]
            check(entry["binding"] == b and entry["plan"] == self.plan(b) and c["kind"] == "formal" and entry["seed"] == 2026112011
                  and entry["tokens"] == c["target"] == 12 * 2**20 and entry["old_formal_sha256"] == spec["formal_sha256"]
                  and fingerprint(entry["decision_sha256"]) and len(entry["checkpoint_sha256"]) == c["ranks"]
                  and all(fingerprint(h) for h in entry["checkpoint_sha256"])
                  and math.isfinite(entry["selection_nll"]) and entry["selection_nll"] >= 0, "正式封存条目与发布不符 " + mid)

    def parent_ready(self, binding, endpoint, endpoints):
        case = self.spec(binding)["cases"][endpoint["case"]]
        if case.get("prefix_case"):
            p = endpoints.get(case["prefix_case"] + "@1048576")
            if not p:
                return False
            parent = p["checkpoints"][0]["sha256"]
        else:
            parent = (case.get("parent") or {}).get("sha256")
        check(endpoint["parent"] == parent, "正式端点不来自冻结的前缀权重")
        return True

    def event(self, event, source, assignments, *, scope=None, confirmation_attempt=None):
        kind, mid, name, value = (event[k] for k in ("kind", "model", "id", "value"))
        check(event["source"] == source and source in SITES, "记录来源与站点不符")
        if kind == "seal":
            check(name == "cohort" and mid is None and source == NPU_SITE and event["epoch"] == 0
                  and value["models"].keys() == self.models.keys(),
                  "封存名单的发布站或模型不符")
            self.seal(value)
            return
        check(mid in self.models, "记录模型不在冻结清单")
        if scope:
            check(source == scope["site"] and mid in scope["models"] and assignments[mid][0] == source,
                  "独立站点的记录来自职责范围之外")
        row = self.models[mid]
        if kind == "recipe":
            binding = row["binding"]
            spec = self.spec(binding)
            choice = f"s2-g{value['batch']}r{value['ranks']}"
            signer = assignments[mid] if scope else (NPU_SITE, 0)
            check(name == "recipe/" + binding and (source, event["epoch"]) == signer and value["model"] == mid
                  and value["model_binding"] == binding and value["old_formal_sha256"] == spec["formal_sha256"]
                  and value["development_binding"] == row.get("development_binding", binding)
                  and choice in spec["cases"] and spec["cases"][choice]["kind"] == "formal", "选方来源或候选配方不符 " + mid)
            self.recipe_ready(value, {})
            return
        check(kind == "accepted", "未知跨站回执类型")
        owner, decision = value["owner"], value["decision"]
        check(owner["task"] == name and type(owner["generation"]) is int and owner["generation"] > 0
              and isinstance(owner["owner"], str) and owner["owner"] and Path(owner["owner"]).name == owner["owner"]
              and all(owner[k] == decision[k] for k in ("owner", "generation", "task")) and decision["status"] == "completed",
              "回执与获胜裁决不符 " + name)
        product = decision["product"]
        launch = product["execution"]
        check(value["assignment"] == {**owner, "release": self.release_hash, "site": source, "epoch": event["epoch"],
                                      "policy_revision": launch["policy_revision"]},
              "回执来源、策略或代次与开工认领不符 " + name)
        check(launch["site"] == source and launch["ownership_epoch"] == event["epoch"]
              and type(launch["threads"]) is int and launch["threads"] > 0 and fingerprint(launch["policy_revision"]),
              "结果资源配置与认领站点或策略不符")
        attempt = f"{sha(name.encode())}-g{owner['generation']}-{owner['owner']}"
        old = self.native.get(mid, {})
        if name == old.get("task"):
            result = json.loads(value["native_result"])
            verdict = json.loads(value["native_verdict"])
            check(source == NPU_SITE and event["epoch"] == 0 and product["attempt"] == attempt
                  and product["fingerprint"] == old["fingerprint"] == result["task_sha256"] == verdict["fingerprint"]
                  and product["result"] == sha(value["native_result"].encode()) and result["id"] == verdict["task"] == name
                  and result["model_id"] == mid and result["status"] == verdict["status"] == "completed"
                  and result["training"]["tokens"] == 12 * 2**20 and result["validation_final"]["tokens"] == 16384
                  and result["validation_final"]["nll"] == product["nll"] and result["checkpoint"]["sha256"] == product["checkpoint"],
                  "原配方回执与源结果不符 " + mid)
            return
        if name == "held/" + mid:
            ev = product["confirmation"]
            check((source, event["epoch"]) == assignments[mid] and product["queue_key"] == (confirmation_attempt or attempt)
                  and product["model"] == mid and product["binding"] == row["binding"]
                  and product["execution_profile"]["backend"] == ("cpu" if source == CPU_SITE else "npu")
                  and product["execution_profile"]["threads"] == launch["threads"]
                  and (source != LOCAL or product["execution_profile"]["site"] == LOCAL)
                  and product["plan"] == self.plan(row["binding"]) and product["seed"] == 2026112011
                  and fingerprint(product["seal"]) and fingerprint(product["parent"]) and fingerprint(product["coverage"])
                  and product["training_tokens"] == 0 and product["finite_parameters"] and product["causality"]["within_tolerance"]
                  and ev["tokens"] == 131072 and ev["status"] == "completed" and ev["split"] == "confirmation"
                  and math.isfinite(ev["nll"]) and ev["nll"] >= 0, "独立确认的站点或科学证据不符 " + mid)
            return
        ep = product["endpoint"]
        case, limit = ep["case"], ep["tokens"]
        formal = case.startswith("s2-")
        site, epoch = task_assignment(assignments[mid], formal)
        binding = row["binding"] if formal else row.get("development_binding", row["binding"])
        spec = self.spec(binding)
        c = spec["cases"][case]
        world = c["ranks"]
        records = product["records"]
        done_names = [f"done-{i}.json" if limit == c["target"] else f"done-{limit}-{i}.json" for i in range(world)]
        expected = {"resume.json", f"selection-{limit}.json", *done_names}
        if c["kind"] == "prefix":
            expected.add("prefix.json")
        check(records.keys() == expected, "分段回执的证据文件与任务类型不符 " + name)
        resume, selection = records["resume.json"], records[f"selection-{limit}.json"]
        ranks = ep["checkpoints"]
        check(name == f"seg/{binding}/{case}@{limit}" and ep["model"] == mid and (source, event["epoch"]) == (site, epoch)
              and (site != CPU_SITE or world == 1) and product["attempt"] == attempt and limit in c["milestones"]
              and ep["plan"] == self.plan(binding) and ep["world"] == world and ep["batch"] == c["batch"]
              and ep["seed"] == spec["tasks"][c["task"]]["seed"] and ep["selection_tokens"] == c["eval_tokens"]
              and selection["selection"]["nll"] == ep["nll"] and math.isfinite(ep["nll"]) and ep["nll"] >= 0
              and selection["selection"]["tokens"] == ep["selection_tokens"] and selection["selection"]["split"] == "selection"
              and selection["selection"]["status"] == "completed" and selection["rank"] == 0
              and fingerprint(ep["stream_rng"]) and fingerprint(ep["coverage"])
              and len(ep["execution_profiles"]) == world and selection["execution_profile"] == ep["execution_profiles"][0]
              and all(selection[k] == ep[k] for k in ("case", "plan", "batch", "world", "seed", "tokens", "steps", "parent", "coverage", "stream_rng"))
              and all(resume[k] == ep[k] for k in ("case", "plan", "tokens", "coverage"))
              and len(ranks) == world and resume["ranks"] == ranks, "分段回执的站点、代次或科学合同不符 " + name)
        for i, part in enumerate(ranks):
            done = records[done_names[i]]
            profile = done["execution_profile"]
            backend = "cpu" if source == CPU_SITE else "npu"
            check(part["generation"] == owner["generation"] and part["task_id"] == c["task"] and fingerprint(part["sha256"])
                  and (not self.require_state_digest or fingerprint(part.get("state_sha256")))
                  and part["tokens"] == limit and part["coverage"] == ep["coverage"] and fingerprint(part["parameters"])
                  and part["parameters"] == ranks[0]["parameters"] and done["rank"] == i
                  and ep["backend"] == profile["backend"] == backend and ep["execution_profiles"][i] == profile == part["execution_profile"]
                  and profile["threads"] == launch["threads"]
                  and (source != LOCAL or profile["site"] == LOCAL)
                  and profile["threads"] == profile["requested_threads"] == profile["intraop"]
                  and all(done[k] == selection[k] for k in ("plan", "case", "world", "batch", "seed", "steps", "tokens", "parent", "allocation")),
                  "各 rank 端点与获胜代次不符 " + name)
        if c["kind"] == "development":
            samples = launch["runq"]["rank_observations"]
            check(launch["chip_mode"] == "exclusive" and len(samples) == world and {v["rank"] for v in samples} == set(range(world))
                  and len({v["physical_chip"] for v in samples}) == world
                  and all(type(v["physical_chip"]) is int and v["physical_chip"] == records[done_names[v["rank"]]]["chip"]
                          and not v["external_seen"] and v["max_queue_peers"] == 0 and v["samples"] > v["missing_process_samples"]
                          for v in samples), "配方比较缺少同芯片独占的有效采样")
            timing = ep["efs_timing"]
            check((source != LOCAL or timing and timing[0]["site"] == LOCAL)
                  and timing == [records[n]["efs_timing"] for n in done_names]
                  and len(timing) == world and all(v["end"] == v["measured_to"] == limit and v["begin"] == limit - 131072
                  and v["site"] == timing[0]["site"] == profile["site"] and math.isfinite(v["seconds"]) and v["seconds"] > 0
                  for v, profile in zip(timing, ep["execution_profiles"]))
                  and ep["rate"] == 131072 / max(v["seconds"] for v in timing), "开发计时窗不符 " + name)
        if c["kind"] == "prefix":
            prefix = records["prefix.json"]
            check(prefix["plan"] == ep["plan"] and prefix["tokens"] == limit and prefix["checkpoint"]["sha256"] == ranks[0]["sha256"],
                  "前缀权重与端点不符 " + name)


def archive_bytes(archive, name, data):
    if archive is None:
        return
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o600
    archive.addfile(entry, io.BytesIO(data))


def archive_json(archive, path, name):
    data = path.read_bytes()
    value = json.loads(data)
    archive_bytes(archive, name, data)
    return value


def accepted_attempts(archive, state, results, states, blocked, snapshot_policy=None, capacity=None, trial=None,
                      withheld=()):
    for folder in sorted(trial.folders() if trial else (state / "tasks").glob("*")):
        # A partial return before the site seal may be shared while training is still in progress.
        if folder.name in withheld:
            continue
        generation = 1
        while (folder / str(generation) / "owner.json").is_file():
            src = folder / str(generation)
            dest = "state/" + src.relative_to(state).as_posix() + "/"
            owner = archive_json(archive, src / "owner.json", dest + "owner.json")
            assignment = archive_json(archive, src / "site.json", dest + "site.json") if (src / "site.json").is_file() else None
            if assignment and snapshot_policy:
                snapshot_policy(assignment["policy_revision"])
            task = owner["task"]
            check(owner["generation"] == generation and sha(task.encode()) == folder.name
                  and Path(owner["owner"]).name == owner["owner"], "认领身份不符 " + dest)
            if not (src / "decision.json").is_file():
                states["claimed"] += 1
                break
            rec = archive_json(archive, src / "decision.json", dest + "decision.json")
            check(all(rec[k] == owner[k] for k in ("task", "owner", "generation")), "裁决身份不符 " + dest)
            status = rec["status"]
            states[status] += 1
            if "capacity_oom" in rec:
                check(capacity is not None, "容量裁决缺少对应的验证协议")
                capacity(rec, owner, assignment)
            supplement = src / "capacity-review.json"
            if supplement.is_file():
                check(capacity is not None, "容量复核缺少对应的验证协议")
                review = archive_json(archive, supplement, dest + supplement.name)
                validate_review(review, rec)
                capacity(review, owner, assignment)
            if status == "blocked":
                permit = src / "retry.json"
                if not permit.is_file():
                    if not supplement.is_file():
                        blocked[task] = rec["reason"]
                    break
                value = archive_json(archive, permit, dest + "retry.json")
                check(value == dict(task=task, generation=generation, blocked_sha256=sha(wire(rec))),
                      "人工重试授权与阻塞裁决不符 " + task)
                generation += 1
                continue
            if status != "completed":
                check(status in ("released", "retry", "fenced"), "未知裁决 " + status)
                generation += 1
                continue
            product = rec["product"]
            receipt = dict(task=task, generation=generation, product=product)
            cached = (trial.accepted_dir(task) if trial else results) / "accepted" / (folder.name + ".json")
            if archive is None:
                check(cached.is_file(), "返回包缺少接受回执 " + task)
            if cached.is_file():
                check(json.loads(cached.read_bytes()) == receipt, "接受回执与裁决不符 " + task)
            archive_bytes(archive, "results/" + cached.relative_to(results).as_posix(), wire(receipt))
            attempt = f"{folder.name}-g{generation}-{owner['owner']}"
            if "confirmation_review" in rec:
                from r3_efs.confirmations import reviewed_attempt
                check(generation > 1 and task.startswith("held/"), "复核缺少原始确认代次")
                prior = folder / str(generation - 1)
                previous = json.loads((prior / "decision.json").read_bytes())
                site = json.loads((prior / "site.json").read_bytes())
                allocation = json.loads((results / "sessions" / previous["owner"] / "allocation.json").read_bytes())
                attempt = reviewed_attempt(owner, rec, assignment, previous, site, allocation)
            yield task, product, attempt, owner, rec, assignment
            break


def verify_final(final, cohort, models, recipes, originals, formals, held):
    check(cohort and final["cohort"] == sha(wire(cohort)) and cohort["models"].keys() == models
          and held.keys() == models and formals.keys() == models and recipes.keys() == models,
          "终态与扫描到的必做证据不全，请核对挂载目录后重新导出")
    is_v1 = final["schema"] == "tide-r3-efs-final/v1"
    check(is_v1 or final["schema"] in (SITE_FINAL, "tide-r3-efs-final/v2", "tide-r3-efs-final/v3", "tide-r3-efs-final/v4", "tide-r3-efs-final/v5", "tide-r3-efs-final/v6"), "未知终态格式")
    final_rows = final["comparisons"] if is_v1 else final["models"]
    check(final_rows.keys() == models, "终态模型名单不一致")
    if is_v1:
        check(originals.keys() == models, "v1 终态缺少原配方结果")
    for mid, entry in final_rows.items():
        seal = cohort["models"][mid]
        check(entry["selected_nll"] == seal["selection_nll"] == formals[mid]
              and entry["confirmation"] == held[mid]
              and entry["decision"] == seal["decision_sha256"] == sha(wire(recipes[mid])),
              "终态数值或配方与逐项证据不符 " + mid)
        if is_v1:
            check(entry["original_nll"] == originals[mid]["nll"] and entry["original"] == originals[mid]["fingerprint"]
                  and entry["delta"] == formals[mid] - originals[mid]["nll"], "v1 配对结果不一致 " + mid)


def collect(archive, run, release, state, checkpoints, results, *, detached=None, merge_data=None):
    started = now()
    run_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(run_bytes)
    release_bytes = (release / "release.json").read_bytes()
    catalog = json.loads(release_bytes)
    versions = {"tide-r3-efs-run/" + v: "tide-r3-efs/" + v for v in ("v1", "v2", "v3", "v4", "v5", "v6")}
    check(manifest["schema"] in versions and versions[manifest["schema"]] == catalog["schema"]
          and manifest["release"] == sha(release_bytes) and manifest["production"] == catalog["production"],
          "运行目录与发布版本不匹配")
    archive_bytes(archive, "run/manifest.json", run_bytes)
    archive_bytes(archive, "release/release.json", release_bytes)

    def frozen(name):
        data = (release / name).read_bytes()
        check(sha(data) == catalog["files"][name]["sha256"], "发布文件校验失败 " + name)
        return data

    layout_file = run / "locations.json"
    if layout_file.exists():
        layout = archive_json(archive, layout_file, "run/locations.json")
        check(layout["release"] == manifest["release"], "运行布局绑定错误")
        if detached is None:
            for role, folder in (("state", state), ("checkpoints", checkpoints), ("results", results)):
                marker = json.loads((folder / ".tide-efs-root.json").read_bytes())
                check(marker == dict(role=role, id=layout["roots"][role], release=manifest["release"]),
                      "请核对共享目录 --" + ("checkpoint" if role == "checkpoints" else role) + "-dir")
    else:
        check(not any((p / f).exists() for p, f in ((state, "tasks"), (results, "accepted"), (results, "final.json"))),
              "已有运行记录但缺少绑定的 locations.json")

    study_bytes = frozen("study.json")
    study = json.loads(study_bytes)
    hybrid = catalog["schema"] in ("tide-r3-efs/v5", "tide-r3-efs/v6")
    check(study["deadline"] == manifest["deadline"] and
          (catalog["schema"] not in ("tide-r3-efs/v4", "tide-r3-efs/v5", "tide-r3-efs/v6") or manifest["deadline"] is None), "运行截止与发布不一致")
    archive_bytes(archive, "release/study.json", study_bytes)
    static = ["campaign/campaign/" + n + ".json" for n in ("model-manifest", "control-catalog", "stage-a-report")]
    static.extend(n for n in sorted(catalog["files"]) if n.startswith("specs/") and n.endswith(".json"))
    if "policy.json" in catalog["files"]:
        static.append("policy.json")
    if hybrid:
        static.extend(("owners.json", "execution-policy.json"))
        static.extend(n for n in catalog["files"] if n.startswith("payload/bases/") and n.endswith("/base.json"))
    fork = None
    if catalog["schema"]=="tide-r3-efs/v6":
        static.extend(n for n in catalog["files"] if n in ("window-plan.json", "window-handoff.json", "window-measurements.json")
                      or n.startswith("window/results/"))
        if "r3_efs/capacity.py" in catalog["files"]:
            static.extend(("results.py", "r3_efs/capacity.py"))
        if "r3_efs/sites.py" in catalog["files"]:
            static.append("r3_efs/sites.py")
        if "foundation-fork.json" in catalog["files"]:
            fork = json.loads(frozen("foundation-fork.json"))
            static.extend(("foundation-fork.json", "r3_window_recovery_proof.py"))
            static.extend(n for n in catalog["files"] if n.startswith("window/foundation/"))
        else:
            check(not any(n.startswith("window/foundation/") for n in catalog["files"]), "缺少本机基座资格清单")
    for name in static:
        archive_bytes(archive, "release/" + name, frozen(name))
    if catalog["schema"] == "tide-r3-efs/v6":
        local_watch = study.get("capacity_watch", [])
        seen_watches = set()
        for row in local_watch:
            validate_local_watch(row)
            arm = row["model"], row["batch"], row["ranks"]
            check(arm not in seen_watches and arm[0] in study["models"], "容量提示模型冲突")
            model = study["models"][arm[0]]
            binding = model.get("development_binding", model["binding"])
            spec = json.loads(frozen(f"specs/{binding}.json"))
            check(list(arm[1:]) in spec["candidates"], "容量提示配方不在当前冻结范围")
            seen_watches.add(arm)
        handoff = json.loads(frozen("window-handoff.json"))
        check(handoff["source_release"] == catalog["source_release"], "本机窗口来源与冻结发布不符")
        for item in handoff["tasks"]:
            if item["status"] != "admitted":
                continue
            data = frozen(item["source_result"])
            receipt = json.loads(data)
            check(sha(data) == item["sha256"] and receipt["task"] == item["task"]
                  and item["accepted_generation"] == receipt["run_generation"], "本机移入点与原始验收不符")
            b, c = receipt["binding"], receipt["case"]
            if item["mode"] == "prefix":
                if item.get("transfer_as") == "foundation_parent":
                    check(fork and b == fork["old_binding"] and receipt["model"] == fork["model"]
                          and item["sha256"] == fork["parents"][str(receipt["seed"])]["receipt"],
                          "迁移父权重与原窗口验收摘要不符")
                else:
                    check(study["endpoints"][b][c + "@1048576"] == {"endpoint": receipt["endpoint"], "records": receipt["records"]},
                          "本机前缀与原始验收不符")
            else:
                check(item["mode"] == "anchor" and study["warm_starts"][b + "/" + c] == {
                    "screen_ancestry": receipt["screen_ancestry"], "resume": receipt["records"]["resume.json"],
                    "result_sha256": item["sha256"]}, "本机锚点与其各 rank 前件不符")

    # Read the batch gate first. New decisions may appear while scanning a live batch.
    scope_file = state / "exchange/independent.json"
    scope = archive_json(archive, scope_file, "state/exchange/independent.json") if scope_file.is_file() else None
    final_name, seal_name = ("site-final.json", "site-cohort.json") if scope else ("final.json", "cohort.json")
    trial = None
    final_root = results
    if (state / 'k1-005/enrollment.json').is_file() and (not scope or scope['site'] == NPU_SITE):
        from r3_efs.k1_trial import MODEL as K1, OLD, SPACE, Trial
        trial = Trial(release, state, results, study['models'])
        final_root = trial.final_dir()
        archive_bytes(archive, f'state/{SPACE}/enrollment.json', wire(trial.enrollment))
        if trial.fallback:
            archive_bytes(archive, f'state/{SPACE}/fallback.json', wire(trial.fallback))
        if trial.revised:
            study['models'][K1] = trial.revised_row
    def final_record(name):
        path = final_root / name
        return archive_json(archive, path, 'results/' + path.relative_to(results).as_posix()) if path.is_file() else None
    final, cohort = final_record(final_name), final_record(seal_name)
    cohort_digest = sha(wire(cohort)) if cohort else None
    remote = {}
    source = None
    proof = None
    known_policies = set()

    def snapshot_policy(revision):
        check(fingerprint(revision), "认领中的资源策略摘要无效")
        if revision in known_policies:
            return
        location = Path("execution-policies") / (revision + ".json")
        path = state / location
        check(path.is_file(), "缺少本次认领使用的资源策略快照 " + revision)
        value = archive_json(archive, path, "state/" + str(location))
        check(policy_revision(value) == revision, "资源策略快照摘要不符 " + revision)
        known_policies.add(revision)

    if hybrid:
        proof = Evidence(release, manifest["release"], json.loads(frozen("owners.json")), study["models"], study["native"])
        if trial:
            proof.extra_specs[trial.binding] = trial.spec
        if fork:
            proof.foundation(fork, frozen, catalog)
        known_policies.add(proof.default_policy)
        current_policy = proof.default_policy
        if (state / "execution-policy.json").is_file():
            active_policy = archive_json(archive, state / "execution-policy.json", "state/execution-policy.json")
            current_policy = policy_revision(active_policy)
            snapshot_policy(current_policy)
        for path in sorted((state / "execution-policies").glob("*.json")):
            snapshot_policy(path.stem)
        root = state / "exchange"
        marker = root / "site.json"
        if marker.is_file():
            identity = archive_json(archive, marker, "state/exchange/site.json")
            source = identity["site"]
            check(source in SITES and identity == dict(site=source, owners=hashed(proof.owners), release=manifest["release"]),
                  "跨站站点身份不符")
        else:
            check(not (state / "tasks").exists() and not root.exists(), "跨站账本缺少站点身份")
        transfers = []
        for path in sorted((root / "transfers").glob("*/*.json")):
            row = archive_json(archive, path, "state/exchange/" + str(path.relative_to(root)))
            check(path.parent.name == sha(row["model"].encode()) and path.stem == str(row["epoch"]), "改派回执名称不符")
            transfers.append(row)
        assignments = proof.transfers(transfers)
        if scope:
            check(scope == independent_scope(manifest["release"], source, study["models"])
                  and set(scope["models"]) == {m for m,(s,_) in assignments.items() if s == source},
                  "独立结果包站点、分工或冻结发布不符")
        for path in sorted((root / "events").glob("*.json")):
            if scope:
                # Imported early screens from update 01 remain in the site's old ledger.
                # Independent decisions and their return archives use only owner evidence.
                continue
            row = archive_json(archive, path, "state/exchange/events/" + path.name)
            check(source and path.stem == sha(row["id"].encode()) and row["source"] in SITES - {source},
                  "回传的跨站来源不符")
            proof.event(row, row["source"], assignments)
            if row["kind"] == "accepted":
                snapshot_policy(row["value"]["assignment"]["policy_revision"])
            remote[row["id"]] = row
        if not scope and source != NPU_SITE and cohort:
            check(remote.get("cohort", {}).get("value") == cohort, "本机封存与目标站原件不符")
    for path, dest in ((run / "shards.json", "run/shards.json"), (state / "site.json", "state/site.json")):
        if path.is_file():
            archive_json(archive, path, dest)
    if (state / "strategy.json").is_file():
        current = archive_json(archive, state / "strategy.json", "state/strategy.json")
        check((state / "strategies" / (sha(wire(current)) + ".json")).is_file(), "当前派发策略缺少记录")
    strategies, allocations = {}, {}

    def strategy_snapshot(name):
        if name not in strategies:
            path = state / "strategies" / (name + ".json")
            value = archive_json(archive, path, "state/strategies/" + path.name)
            check(name == hashed(value), "派发策略摘要不符")
            strategies[name] = value
        return strategies[name]

    def allocation_snapshot(name):
        if name not in allocations:
            path = results / "sessions" / name / "allocation.json"
            allocations[name] = archive_json(archive, path, "results/sessions/" + name + "/allocation.json")
            allocation = allocations[name]
            if "cann_ops" in allocation or (allocation.get("backend") == NPU_SITE
                                            and allocation.get("device_runtime", {}).get("target_910b_ops")):
                import runtime_migration3 as migration
                check(allocation.get("image") == migration.EFS_910B_IMAGE and allocation["name"].endswith("-" + name)
                      and allocation["release"] == manifest["release"], "目标会话的 910B 镜像回执不符")
                migration.valid_allocation(allocation, allocation["name"])
        return allocations[name]

    for path in sorted((state / "strategies").glob("*.json")):
        strategy_snapshot(path.stem)
    for path in sorted((results / "sessions").glob("*/allocation.json")):
        allocation_snapshot(path.parent.name)
        sample = path.with_name("status.json")
        if sample.is_file():
            archive_json(archive, sample, "results/sessions/" + path.parent.name + "/status.json")
    for path in sorted((state / "sessions").glob("*.json")):
        archive_json(archive, path, "state/sessions/" + path.name)

    recipes = {}
    for path in sorted(trial.decisions() if trial else (state / "decisions").glob("*.json")):
        recipe = archive_json(archive, path, 'state/' + path.relative_to(state).as_posix())
        mid = recipe["model"]
        check(mid not in recipes and path.stem == recipe["model_binding"] == study["models"][mid]["binding"],
              "选方绑定错误 " + path.name)
        recipes[mid] = recipe
        if proof:
            proof.event(dict(kind="recipe", model=mid, value=recipe, id="recipe/" + path.stem,
                             source=source, epoch=assignments[mid][1] if scope else 0), source, assignments, scope=scope)
    for row in remote.values():
        if row["kind"] == "recipe":
            check(row["model"] not in recipes, "另一站重复签发选方")
            recipes[row["model"]] = row["value"]

    # Collect original B from the audited source and the *accepted* onsite attempt only.
    originals = {}

    def native(mid, record, body, verdict_bytes, task):
        result, verdict = json.loads(body), json.loads(verdict_bytes)
        fp = record["fingerprint"]
        check(sha(body) == record["result"] and result["task_sha256"] == fp == verdict["fingerprint"]
              and result["model_id"] == mid and result["id"] == task == verdict["task"]
              and result["status"] == verdict["status"] == "completed"
              and result["training"]["tokens"] == 12 * 2**20 and result["validation_final"]["tokens"] == 16384
              and result["checkpoint"]["sha256"] == record["checkpoint"]
              and result["validation_final"]["nll"] == record["nll"], "原配方结果或验收记录不符 " + mid)
        check(mid not in originals, "原配方结果重复 " + mid)
        archive_bytes(archive, "native/" + fp + "/result.json", body)
        archive_bytes(archive, "native/" + fp + "/project-verdict.json", verdict_bytes)
        originals[mid] = record

    verdicts = {}
    if detached is None:
        paths = json.loads(frozen("audit/paths.json"))
        for name, h in paths.items():
            if name.endswith("/result.json"):
                verdict = paths.get(name.removesuffix("result.json") + "project-verdict.json")
                if verdict:
                    verdicts[h] = verdict
    for mid, record in study["completed"].items():
        h = record["result"]
        if detached is None:
            body, verdict = frozen("audit/by-sha/" + h), frozen("audit/by-sha/" + verdicts[h])
        else:
            out = detached / "native" / record["fingerprint"]
            body, verdict = (out / "result.json").read_bytes(), (out / "project-verdict.json").read_bytes()
        native(mid, record, body, verdict, json.loads(body)["id"])

    native_ids = {row["task"]: mid for mid, row in study["native"].items()}
    stages, states = Counter(), Counter()
    formals, held, blocked, formal_endpoints, held_coverage = {}, {}, {}, {}, {}
    model_seal_digests = {}
    dev_endpoints = {b: {point: p["endpoint"] for point, p in group.items() if p["endpoint"]["case"].endswith("-prefix")}
                     for b, group in study["endpoints"].items()}
    execution_sites = {}
    capacity_decisions = {}

    def capacity_decision(rec, owner, assignment, *, archived_probe=False):
        raw = rec["capacity_oom"]
        validate_target_oom(raw)
        mid, binding = raw["model"], raw["binding"]
        check(proof and source == NPU_SITE and rec["status"] in ("retry", "reviewed")
              and all(raw[k] == owner[k] for k in ("task", "owner", "generation"))
              and assignment and all(assignment[k] == owner[k] for k in ("task", "owner", "generation"))
              and assignment["site"] == NPU_SITE and assignment["epoch"] == 0
              and assignment["release"] == raw["release"] == manifest["release"]
              and (archived_probe or proof.bindings.get(binding) == mid), "容量回执不属于目标站的开发认领")
        model = study["models"][mid]
        authorized = (trial and trial.fallback and binding == trial.binding and raw['task'] == trial.probe
                      if archived_probe else binding == model.get("development_binding", model["binding"]))
        spec = trial.spec if archived_probe else proof.spec(binding)
        check(authorized and [raw["batch"], raw["ranks"]] in spec["candidates"],
              "容量回执与本批开发配方不符")
        identity = allocation_snapshot(owner["owner"])
        check(identity["release"] == raw["release"] and identity["image_digest"] == raw["profile"]["image_digest"]
              and identity["runtime"] == raw["profile"]["runtime"], "容量裁决与实际运行栈不符")
        if archived_probe:
            check(int((identity.get('device_runtime') or {}).get('program_revision',0)) >= 5,
                  '回退证据的实例未使用分块程序')
        else:
            capacity_decisions[owner["task"], owner["generation"]] = rec

    k1_history = None
    if trial:
        from r3_efs.k1_trial import archive_history
        k1_history = archive_history(trial, archive, archive_json, proof, assignments, scope, capacity_decision, release)

    def evidence_rows():
        seen = set()
        withheld = {sha(("held/" + m).encode()) for m in scope["models"]} if scope and not cohort else set()
        for task, p, attempt, owner, dec, assignment in accepted_attempts(
                archive, state, results, states, blocked, snapshot_policy if proof else None, capacity_decision, trial,
                withheld):
            seen.add(task)
            if proof:
                mid = native_ids[task] if task in native_ids else (p["model"] if task.startswith("held/") else p["endpoint"]["model"])
                value = dict(owner=owner, decision=dec, assignment=assignment)
                if task in native_ids:
                    folder = (checkpoints / "attempts" / attempt / "output" if detached is None
                              else detached / "native" / p["fingerprint"])
                    value.update(native_result=(folder / "result.json").read_bytes().decode(),
                                 native_verdict=(folder / "project-verdict.json").read_bytes().decode())
                _, epoch = task_assignment(assignments[mid], task.startswith("held/") or "/s2-" in task)
                reviewed = "confirmation_review" in dec
                if "model_seal" in p:
                    launch = allocation_snapshot(owner["owner"])
                    check(task == "held/" + mid and scope and source == NPU_SITE and not reviewed
                          and int((launch.get("device_runtime") or {}).get("program_revision") or 0) >= 8
                          and launch["backend"] == NPU_SITE and launch["release"] == manifest["release"]
                          and launch["name"] == p["job"], "逐模型确认缺少 008 或更高版本目标会话的回执")
                if reviewed:
                    check(scope, "退出码复核需要独立站点封存")
                    sealed = (cohort or final_record(seal_name))["models"][mid]
                    work = dec["confirmation_review"]["work"]
                    check(work["case"] == sealed["case"] and work["limit"] == sealed["tokens"]
                          and p["formal"] == sealed["old_formal_sha256"]
                          and p["confirmation"]["requested_tokens"] == 131072, "退出码复核与封存配方不符")
                proof.event(dict(kind="accepted", model=mid, source=source, id=task, value=value,
                                 epoch=epoch), source, assignments, scope=scope,
                            confirmation_attempt=attempt if reviewed else None)
            if trial and task == trial.probe:
                from r3_efs.k1_trial import verify_probe
                from r3_efs.ledger import Claim
                verify_probe(p, Claim(**owner), trial.spec)
                allocation = allocation_snapshot(owner['owner'])
                hardware = p['execution']['capacity_profile']
                check(int((allocation.get('device_runtime') or {}).get('program_revision',0)) >= 5
                      and allocation['release'] == manifest['release'] and allocation['runtime'] == hardware['runtime']
                      and allocation['image_digest'] == hardware['image_digest'], 'K1 首测硬件、镜像或会话归属不符')
            yield task, p, attempt, None, source
        for task, row in remote.items():
            if row["kind"] != "accepted" or (task.startswith("held/") and not cohort):
                continue
            check(task not in seen, "两站同时接受同一任务 " + task)
            evidence = row["value"]
            owner, decision = evidence["owner"], evidence["decision"]
            p = decision["product"]
            receipt = dict(task=task, generation=owner["generation"], product=p)
            name = sha(task.encode()) + ".json"
            if detached is not None:
                check(json.loads((results / "accepted" / name).read_bytes()) == receipt, "返回包的跨站接受回执不符 " + task)
            archive_bytes(archive, "results/accepted/" + name, wire(receipt))
            yield task, p, f"{sha(task.encode())}-g{owner['generation']}-{owner['owner']}", evidence, row["source"]

    for task, product, attempt, imported, role in evidence_rows():
        if task in native_ids:
            mid = native_ids[task]
            check(product["attempt"] == attempt and product["fingerprint"] == study["native"][mid]["fingerprint"],
                  "原配方尝试与裁决不符 " + task)
            if imported:
                original, verdict = imported["native_result"].encode(), imported["native_verdict"].encode()
                if detached is not None:
                    out = detached / "native" / product["fingerprint"]
                    check((out / "result.json").read_bytes() == original and (out / "project-verdict.json").read_bytes() == verdict,
                          "跨站原配方原件与归档证据不符")
            else:
                out = (checkpoints / "attempts" / attempt / "output" if detached is None
                       else detached / "native" / product["fingerprint"])
                original, verdict = (out / "result.json").read_bytes(), (out / "project-verdict.json").read_bytes()
            native(mid, product, original, verdict, task)
            stages["original_b"] += 1
        elif task.startswith("held/"):
            mid = product["model"]
            if cohort is None:
                cohort = final_record(seal_name)
                cohort_digest = sha(wire(cohort))
            entry = cohort["models"][mid]
            ev = product["confirmation"]
            expected_seal = cohort_digest
            if "model_seal" in product:
                # Preserve the digest actually passed to the evaluator. Verify all rank identities
                # against the 007-compatible final site roster, including the selected decision.
                early = model_seal(scope, proof.seal_hashes, mid, entry)
                check(early == product["model_seal"] and product["formal"] == entry["old_formal_sha256"]
                      and ev["requested_tokens"] == 131072, "逐模型封存与整站封存条目不符 " + mid)
                expected_seal = hashed(early)
                model_seal_digests[mid] = expected_seal
            check(mid in study["models"] and task == "held/" + mid and cohort
                  and product["seal"] == expected_seal and product["queue_key"] == attempt
                  and product["binding"] == entry["binding"] == study["models"][mid]["binding"]
                  and product["plan"] == entry["plan"] and product["seed"] == entry["seed"] == 2026112011
                  and product["parent"] == entry["checkpoint_sha256"][0]
                  and product["training_tokens"] == 0 and product["finite_parameters"] and product["causality"]["within_tolerance"]
                  and ev["split"] == "confirmation" and ev["status"] == "completed" and ev["tokens"] == 131072
                  and math.isfinite(ev["nll"]) and ev["nll"] >= 0, "确认与封存名单不符 " + task)
            held[mid] = ev["nll"]
            if hybrid:
                held_coverage[mid] = product["coverage"]
            stages["confirmation"] += 1
        else:
            ep = product["endpoint"]
            _, binding, point = task.split("/")
            model = study["models"][ep["model"]]
            expected = model["binding"] if ep["case"].startswith("s2-") else model.get("development_binding", model["binding"])
            check(product["attempt"] == attempt and task.startswith("seg/") and binding == expected
                  and point == f"{ep['case']}@{ep['tokens']}", "分段回执身份不符 " + task)
            if ep["case"].startswith("s2-") and ep["tokens"] == 12 * 2**20:
                check(binding == model["binding"] and ep["model"] not in formals, "正式绑定不符 " + task)
                formals[ep["model"]] = ep["nll"]
                formal_endpoints[ep["model"]] = ep
                execution_sites[ep["model"]] = role
                stages["new_b"] += 1
            else:
                stages["calibration_or_prefix"] += 1
                dev_endpoints.setdefault(binding, {})[point] = ep
    if proof:
        for recipe in recipes.values():
            if not scope and source != NPU_SITE:
                # Imported recipe events already carry the target's immutable decision and raw observations.
                continue
            for exclusion in recipe.get("capacity_exclusions", []):
                rec = exclusion["proof"]
                if exclusion["kind"] == "capacity_oom":
                    check(capacity_decisions.get((rec["task"], rec["generation"])) == rec,
                          "配方中的容量证明与实际获胜的任务代次裁决不符")
                else:
                    path = state / "strategies" / (hashed(rec) + ".json")
                    check(path.is_file() and strategy_snapshot(path.stem) == rec, "未测候选缺少当时登记的策略")
        pending = {mid for mid, d in recipes.items() if not proof.recipe_ready(d, dev_endpoints.get(d["development_binding"], {}))}
        check(not pending or not cohort, "封存所依据的开发证据尚不完整")
        recipes = {m: d for m, d in recipes.items() if m not in pending}
    if cohort:
        for mid, ep in formal_endpoints.items():
            entry = cohort["models"][mid]
            check(ep["case"] == entry["case"] and ep["plan"] == entry["plan"]
                  and ep["seed"] == entry["seed"] == 2026112011 and ep["tokens"] == entry["tokens"]
                  and ep["selection_tokens"] == 16384 and ep["nll"] == entry["selection_nll"]
                  and ep["world"] == len(entry["checkpoint_sha256"])
                  and [r["sha256"] for r in ep["checkpoints"]] == entry["checkpoint_sha256"],
                  "正式各 rank 端点与封存名单不符 " + mid)
    if final is not None:
        check(final["schema"] == SITE_FINAL if scope else final["schema"].rsplit("/", 1)[-1] == catalog["schema"].rsplit("/", 1)[-1], "终态发布版本不符")
        verify_final(final, cohort, set(scope["models"]) if scope else study["models"].keys(), recipes, originals, formals, held)
    comparisons = {}
    for mid, row in study["models"].items():
        orig = originals.get(mid)
        selection = formals.get(mid)
        comparisons[mid] = dict(binding=row["binding"], original_nll=orig["nll"] if orig else None,
                                original_result=orig["result"] if orig else None, selected_nll=selection,
                                delta=selection - orig["nll"] if selection is not None and orig else None,
                                confirmation_nll=held.get(mid))
        if hybrid:
            comparisons[mid]["formal_site"] = execution_sites.get(mid)
        if mid in model_seal_digests:
            comparisons[mid]["confirmation_model_seal_sha256"] = model_seal_digests[mid]
    archive_bytes(archive, "comparisons.json", wire(comparisons))
    summary = dict(schema="tide-r3-results/v1", status="final" if final is not None else "partial",
                   started_utc=started, ended_utc=now(), release=manifest["release"], models=len(comparisons),
                   imported_originals=len(study["completed"]), imported_endpoints=sum(map(len, study["endpoints"].values())),
                   onsite_accepted=dict(stages), originals=len(originals), recipes=len(recipes), new_b=len(formals),
                   confirmations=len(held), paired=sum(r["delta"] is not None for r in comparisons.values()),
                   generations=dict(states), blocked=blocked)
    if model_seal_digests:
        summary["model_sealed_confirmations"] = len(model_seal_digests)
    if trial:
        if trial.revised and (recipes.get(K1) or cohort):
            check(trial.screens.issubset(dev_endpoints.get(trial.binding, {})), '分块正式链缺少同源六项配对初筛')
        if trial.fallback and K1 in recipes:
            check((recipes[K1]['batch'],recipes[K1]['ranks']) in ((4,1),(8,2)), '回退后的正式配方超出 K1 小配方范围')
        summary['k1_trial'] = dict(enrollment_sha256=hashed(trial.enrollment), authoritative_binding=study['models'][K1]['binding'],
                                   history=k1_history, fallback_sha256=hashed(trial.fallback) if trial.fallback else None)
    if hybrid:
        if fork:
            restart = fork["restart_proof"]
            summary["foundation_qualification"] = dict(model=fork["model"], binding=fork["binding"],
                revision=fork["revision"], source=fork["source"], local_screen_results=fork["local_screen_results"],
                boundary_tokens=restart["boundary_tokens"], recovered_generations=[r["generation"] for r in restart["generations"]])
        if proof.capacity_protocol or capacity_decisions:
            capacity_summary = dict(
                local_risks=[dict(model=r["model"], batch=r["batch"], ranks=r["ranks"],
                                  local_ooms=len(r.get("attempts", []))) for r in study.get("capacity_watch", [])],
                target_ooms=[dict(task=r["task"], generation=r["generation"], model=r["capacity_oom"]["model"],
                                  profile=r["capacity_oom"]["profile"], decision_sha256=hashed(r))
                             for _, r in sorted(capacity_decisions.items())],
                exclusions={mid: [{**{k: row[k] for k in ("batch", "ranks", "limit", "kind")},
                                   "proof_sha256": hashed(row["proof"])} for row in d["capacity_exclusions"]]
                            for mid, d in sorted(recipes.items()) if d.get("capacity_exclusions")},
            )
            archive_bytes(archive, "capacity.json", wire(capacity_summary))
            if detached is not None:
                check(json.loads((detached / "capacity.json").read_bytes()) == capacity_summary, "容量摘要与逐项证据不符")
            summary["target_capacity_failures"] = len(capacity_summary["target_ooms"])
            summary["recipes_with_exclusions"] = len(capacity_summary["exclusions"])
        summary.update(detached_site=source, cross_site_events=len(remote), active_execution_policy=current_policy,
                       execution_policy_revisions=sorted(known_policies))
        model_manifest = json.loads(frozen("campaign/campaign/model-manifest.json"))
        controls = json.loads(frozen("campaign/campaign/control-catalog.json"))
        subjects = {m["id"] for m in model_manifest["subjects"]}
        control_ids = {m["id"] for m in controls["models"]}
        relations = controls["matches"]
        keys = {(r["subject_id"], r["kind"]) for r in relations}
        check(len(subjects) == 344 and not subjects & control_ids and subjects | control_ids == study["models"].keys()
              and len(study["models"]) == 466 and len(relations) == 1032 and keys == {
                  (mid, kind) for mid in subjects for kind in ("dense_total", "dense_active", "moe_joint")}
              and {r["control_id"] for r in relations} == control_ids, "跨站匹配清单不完整")
        if cohort:
            proof.seal(cohort, scope)
            check(json.loads(frozen("campaign/campaign/stage-a-report.json"))["status"] == "passed"
                  and cohort["relation_count"] == len(relations) and cohort["matched_controls"] == len(control_ids),
                  "封存没有绑定阶段 A 或完整匹配名单")
            check(all(mid in formal_endpoints and formal_endpoints[mid]["coverage"] == coverage
                      for mid, coverage in held_coverage.items()), "独立确认与正式权重的训练覆盖摘要不符")
            check(all(proof.parent_ready(study["models"][mid]["binding"], ep,
                                         dev_endpoints.get(study["models"][mid]["binding"], {}))
                      for mid, ep in formal_endpoints.items()), "封存缺少正式前缀回执")
        matched = []
        for row in relations:
            a, b = row["subject_id"], row["control_id"]
            matched.append(dict(subject=a, control=b, kind=row["kind"],
                                selection_delta=formals[a] - formals[b] if a in formals and b in formals else None,
                                confirmation_delta=held[a] - held[b] if a in held and b in held else None))
        summary["matching_relations"] = len(matched)
        summary["confirmed_relations"] = sum(r["confirmation_delta"] is not None for r in matched)
        archive_bytes(archive, "matches.json", wire(matched))
        if detached is not None:
            check(json.loads((detached / "matches.json").read_bytes()) == matched, "匹配关系与重算结果不符")
    if scope:
        summary.update(protocol=scope["schema"], site_models=len(scope["models"]),
                       site_scope_sha256=hashed(scope), status="site_final" if final else "partial")
        if merge_data is not None and final:
            merge_data.update(scope=scope, seal=cohort_digest, models={m: comparisons[m] for m in scope["models"]},
                              endpoints=dev_endpoints, decisions={d["model_binding"]: d for d in recipes.values()},
                              extra_specs={trial.binding:trial.spec} if trial and trial.revised else {})
    archive_bytes(archive, "summary.json", wire(summary))
    if detached is not None:
        stored = json.loads((detached / "summary.json").read_bytes())
        check(all(value == stored[k] for k, value in summary.items() if k not in ("started_utc", "ended_utc")),
              "回传摘要与逐项证据不符")
        check(json.loads((detached / "comparisons.json").read_bytes()) == comparisons, "回传配对表与逐项证据不符")
        check(('k1_trial' in stored) == bool(trial), '登记摘要与逐项证据不符')
        receipt_dirs = {results / 'accepted', final_root / 'accepted'}
        check(sum(1 for d in receipt_dirs for _ in d.glob('*.json')) == sum(stages.values()),
              "返回包包含缺少裁决的接受回执")
        return stored
    return summary


def export(run, release, state, checkpoints, results, output, *, field_entry=None, require_site_final=False):
    output = output.absolute()
    sidecar = output.with_name(output.name + ".sha256")
    check(not any(c in output.name for c in "\n\r\\"), "请选择常规的输出文件名")
    check(not output.exists() and not sidecar.exists(), "输出已存在，请给本次快照取新文件名")
    with tempfile.TemporaryDirectory(prefix=".r3-results-", dir=output.parent) as tmp:
        staged = Path(tmp) / "archive"
        with tarfile.open(staged, "w:gz", compresslevel=6) as archive:
            summary = collect(archive, run, release, state, checkpoints, results)
            check(not require_site_final or summary["status"] == "site_final", "本站仍有正式端点或独立确认待完成")
            if field_entry:
                archive_bytes(archive, "field.pyz", field_entry.read_bytes())
        h = hashlib.sha256()
        with staged.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                h.update(block)
        # Exclusive names also work on mounts without hard links; the checksum is published last.
        with output.open("xb"):
            pass
        try:
            os.replace(staged, output)
            with sidecar.open("x", encoding="utf-8") as f:
                f.write(f"{h.hexdigest()}  {output.name}\n")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return dict(**summary, archive=str(output), bytes=output.stat().st_size, sha256=h.hexdigest())


def main(*, field_entry=None):
    parser = argparse.ArgumentParser(description="在挂载 EFS 的客户机上导出 R3 结果、配方和验收记录。")
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--run-dir", type=Path)
    op.add_argument("--check-dir", type=Path, help="在接收端从解包的逐项证据重算汇总及配对表")
    parser.add_argument("--require-final", action="store_true", help="接收端要求全批正式终态")
    parser.add_argument("--require-site-final", action="store_true", help="独立站导出或回读时要求本站全部确认完成")
    parser.add_argument("--release-dir", type=Path, help="默认在相邻 releases/ 中按运行清单摘要选择")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--output", type=Path, help="本次快照的新文件，例如 r3-results.tar.gz")
    args = parser.parse_args()
    try:
        if args.check_dir:
            root = args.check_dir.resolve(strict=True)
            if args.release_dir:
                check(sha((root / "release/release.json").read_bytes()) == sha((args.release_dir / "release.json").read_bytes()),
                      "带回的结果与指定发布不匹配")
            value = collect(None, root / "run", root / "release", root / "state", None, root / "results", detached=root)
            check(not args.require_final or value["status"] == "final", "逐项核对通过，目前只到中期")
            check(not args.require_site_final or value["status"] == "site_final", "尚未取得独立站点终态")
            print(json.dumps(value, ensure_ascii=False))
            return
        if not args.output or args.require_final:
            parser.error("导出需要 --output，--require-final 仅用于 --check-dir")
        run = args.run_dir.resolve()
        release = args.release_dir
        if not release:
            expected = json.loads((run / "manifest.json").read_bytes())["release"]
            release = next((p.parent for p in (run.parents[1] / "releases").glob("*/release.json")
                            if sha(p.read_bytes()) == expected), None)
            check(release is not None, "未找到匹配的发布，请指定 --release-dir")
        value = export(run, release, args.state_dir or run / "state", args.checkpoint_dir or run / "checkpoints",
                       args.results_dir or run / "results", args.output, field_entry=field_entry,
                       require_site_final=args.require_site_final)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"结果导出失败：{exc}\n")
    print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()
