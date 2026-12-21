"""Synthetic site receipts with explicit known effects, separate from scientific measurements."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

from pilotlab.r4_campaign import digest, following, task
from scripts.r4_report import IMPORT, SNAPSHOT, build_report


ROOT = Path(__file__).resolve().parents[1]


def seal(body):
    return dict(body, sha256=digest({k: v for k, v in body.items() if k != "sha256"}))


def research():
    rows = {k: dict(family=family, source="fixture", backbone=p, width=128)
            for k, family, p in (("t", "tide", 200), ("dp", "transformer", 200), ("da", "transformer", 100), ("m", "moe", 202))}
    for k in ("local", "rewired"):
        rows[k] = dict(rows["t"], locality=k, topology="timed", n=8, k=1, budget_mode="fixed", memory="X")
    for name, model in rows.items():
        model["model_sha256"] = digest(["fixture-spec", name])
    p = dict(schema="tide.r4.research.v1", rows=rows, design=dict(fixed_groups={"anchor": ["t"]}, development_pools=[],
             budget_edges=[10], crossover=["t"], bridge=["t"], core=["anchor"]), datasets=dict(fineweb="固定", wikitext="wt"),
             data_seed=12, exploration_seed=130, formal_seeds=[131, 132, 133], dev_seeds=[101, 102], default_lr=.0003,
             default_update_tokens=2048, sequence_length=128, training_backend="npu", eval_tokens=32, confirmation_tokens=32,
             stages=dict(exploration24=4096, long96=8192, continue128=12288, formal96=8192, formal128=12288,
                         batch12=2048, batch48=8192, bridge12=2048), matching=dict(parameter_relative=.1, ratio_absolute=.02))
    return dict(p, batch="tide-r4-" + digest(p)[:12])


class Station:
    def __init__(self):
        self.plan = research()
        self.body = dict(schema=SNAPSHOT, site="local-test", baseline="frozen-test-baseline", implementation="0"*64,
                         plan=dict(revision=2), final=False, batch=self.plan["batch"], members={}, tasks={}, decisions={})

    def accept(self, desc, *, bias=0, traffic=None):
        key = desc["id"]
        meta = desc["metadata"]["r4"]
        c, model = meta["case"], meta["model_id"]
        p = self.plan["rows"][model]["backbone"]
        a = p/2 if meta["family"] != "transformer" else p
        token = c["target_tokens"]
        loss = .9 + .001*c["seed"] + bias
        groups = [dict(group=i, tokens=2, nll_sum=2*(loss + .01*i)) for i in range(16)]
        loss = sum(g["nll_sum"] for g in groups)/32
        ev = dict(unit="natural_log_per_supervised_next_token", document_groups="frozen_split_document_index_mod_16",
                  status="completed", split=c["evaluation_split"], tokens=32, nll_sum=32*loss, nll=loss,
                  coverage_sha256=digest([c["corpus"], c["evaluation_split"]]), groups=groups)
        cp = dict(generation=1, step=token//c["update_tokens"], manifest_sha256=digest(["test", key]))
        parent = None if not c["parent_task"] else self.body["tasks"][c["parent_task"]]["fields"]
        segment_steps = (token-c["start_tokens"])//c["update_tokens"]
        f = dict(seed=c["seed"], model_id=model, family=meta["family"], corpus=c["corpus"], dataset_id=self.plan["datasets"][c["corpus"]],
                 tokens=token, steps=cp["step"], optimizer_steps=cp["step"], segment_steps=segment_steps, plan_sha256=digest(c),
                 activity=dict(qualified=True, measured_tokens=32, backbone_parameters=p, active_backbone_parameters=a, active_ratio=a/p),
                 checkpoint=cp, parent=dict(kind="parent", task=c["parent_task"], **parent["checkpoint"]) if parent else dict(kind="fresh"),
                 evaluation=ev, resources=dict(update_tokens=c["update_tokens"], world=1, backend="npu", precision="fp32",
                                              train_seconds=cp["step"], chip_seconds=cp["step"], effective_train_tokens=token, ranks=[{}],
                                              model_source_sha256="9"*64, model_sha256=self.plan["rows"][model]["model_sha256"],
                                              training_stream="document-order-v1", data_seed=c["data_seed"], sequence_length=c["sequence_length"]),
                 work=dict(tide_edge_traffic=traffic, sampled_effective_tokens=32, physical_forward_counts={"candidate_slots": 32}))
        self.body["tasks"][key] = dict(generation=1, fields=f, variant="npu1", ranks=1, implementation=self.body["implementation"],
                                       wall_seconds=4, training_seconds=segment_steps, previous_attempt_seconds=0,
                                       previous_attempt_time_missing=False, previous_accepted_training_seconds=0)
        self.body["members"][key] = dict(state="accepted", generation=1, control="active",
                                         contract=dict(r4=meta, variants={"npu1":1}))
        return desc

    def anchor(self):
        members, evidence, tasks = [], {}, []
        for idx, (role, model) in enumerate(zip(("tide", "dense_P", "dense_A", "moe_joint"), ("t", "dp", "da", "m"))):
            bias = idx/10
            d = self.accept(task(self.plan, "exploration24", model), bias=bias)
            f = self.body["tasks"][d["id"]]["fields"]
            e, a = f["evaluation"], f["activity"]
            members.append(dict(role=role, model=model, lr=self.plan["default_lr"]))
            evidence[d["id"]] = dict(task=d["id"], generation=1, model=model, seed=f["seed"], lr=self.plan["default_lr"],
                                     nll=e["nll"], coverage=e["coverage_sha256"], p=a["backbone_parameters"],
                                     a=a["active_backbone_parameters"], ratio=a["active_ratio"])
            for seed in self.plan["formal_seeds"]:
                f96 = self.accept(task(self.plan, "formal96", model, seed=seed), bias=bias)
                confirm = self.accept(following(self.plan, f96, "confirmation", confirm=True,
                                                target=self.plan["stages"]["formal96"]), bias=bias)
                tasks.extend((f96["id"], confirm["id"]))
        self.body["decisions"]["anchor.json"] = dict(schema="tide.r4.decision.v1", key="anchor", kind="strict_pair",
                stage="long96", status="qualified", members=members, tasks=tasks, evidence=evidence, details=dict(missing_roles=[]))


def test_offline_strict_matches_parent_cost_and_portable_cli(tmp_path):
    site = Station()
    site.anchor()
    report = build_report(site.plan, seal(site.body))
    group = report["groups"]["anchor"]
    assert group["development_matching"]["moe_joint"]["within_tolerance"]
    full = group["endpoints"]["formal96"]
    assert full["status"] == "confirmed_tide_advantage" and full["missing"] == []
    assert group["endpoints"]["formal128"]["status"] == "incomplete"
    assert full["control_minus_tide_nll"]["dense_P"]["positive_seeds"] == 3
    assert full["control_minus_tide_nll"]["dense_P"]["interval95"] == pytest.approx([.1, .1])
    assert full["heldout_activity_differences"]["moe_joint"]["131"]["a_relative"] == pytest.approx(.01)
    assert report["costs"]["known_sum"]["accepted_segment_train_chip_seconds"] == 4*2 + 4*3*4
    assert all(r["accepted_segment_train_chip_seconds"] == 0 for k, r in report["costs"]["by_task"].items()
               if k.startswith("confirmation"))
    merged = dict(schema=IMPORT, batch=site.body["batch"], baseline=site.body["baseline"],
                  implementation=site.body["implementation"], tasks=site.body["tasks"], imports={},
                  sites={"local-test": {k: site.body[k] for k in ("plan", "final", "decisions", "members")}})
    plan_path = tmp_path / "research.json"
    plan_path.write_text(json.dumps(site.plan))
    with gzip.open(tmp_path / "import.json.gz", "wt") as f:
        json.dump(seal(merged), f)
    output = tmp_path / "science.json.gz"
    cmd = [sys.executable, "-I", ROOT / "scripts/r4_report.py", "--research", plan_path, "--input", tmp_path/"import.json.gz",
           "--output", output]
    reading = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
    assert "确认集全对照优势" in reading.stdout
    with gzip.open(output, "rt") as f:
        assert json.load(f)["groups"]["anchor"] == group
    merged["sites"]["other-site"] = merged["sites"]["local-test"]
    with pytest.raises(ValueError, match="重复登记"):
        build_report(site.plan, seal(merged))


def test_partial_or_mismatched_confirmation_never_yields_claim():
    site = Station()
    site.anchor()
    candidates = [k for k, r in site.body["tasks"].items()
                  if k.startswith("confirmation") and r["fields"]["model_id"] == "dp"]
    removed = candidates[0]
    body = deepcopy(site.body)
    body["members"][removed]["control"] = "withdrawn"
    group = build_report(site.plan, seal(body))["groups"]["anchor"]["endpoints"]["formal96"]
    assert group["status"] == "incomplete" and len(group["missing"]) == 1
    assert group["control_minus_tide_nll"]["dense_P"]["interval95"] is None
    body = deepcopy(site.body)
    parent = body["tasks"][removed]["fields"]["parent"]["task"]
    body["policies"] = [dict(add=[dict(id=parent)]), dict(priorities={removed:20})]
    changed = build_report(site.plan, seal(body))
    assert changed["accepted_tasks"][removed]["policy_additions"][0]["task"] == parent
    assert changed["groups"]["anchor"]["endpoints"]["formal96"]["status"] == "incomplete"
    body = deepcopy(site.body)
    body["tasks"][removed]["fields"]["evaluation"]["coverage_sha256"] = "0"*64
    group = build_report(site.plan, seal(body))["groups"]["anchor"]["endpoints"]["formal96"]
    assert any("覆盖" in issue for issue in group["issues"]) and "dense_P" not in group["control_minus_tide_nll"]
    body = deepcopy(site.body)
    parent = body["tasks"][removed]["fields"]["parent"]["task"]
    del body["members"][parent]
    del body["tasks"][parent]
    report = build_report(site.plan, seal(body))
    assert report["accepted_tasks"][removed]["missing_ancestry"] == [parent]
    assert report["costs"]["by_task"][removed]["accepted_segment_train_seconds"] is None
    assert report["groups"]["anchor"]["endpoints"]["formal96"]["status"] == "incomplete"


def test_tampering_with_hash_case_generation_group_or_parent_is_rejected():
    site = Station()
    site.anchor()
    with pytest.raises(ValueError, match="回执摘要"):
        build_report(site.plan, dict(seal(site.body), final=True))
    with pytest.raises(ValueError, match="研究计划"):
        build_report(dict(site.plan, sequence_length=64), seal(site.body))
    key = next(k for k in site.body["tasks"] if k.startswith("confirmation"))
    for mutation, msg in (
        (lambda t: t.update(generation=2), "接受代次"),
        (lambda t: t["fields"].update(plan_sha256="b"*64), "配方摘要"),
        (lambda t: t["fields"]["resources"].update(model_sha256="a"*64), "实际加载"),
        (lambda t: t["fields"]["evaluation"]["groups"][1].update(tokens=1), "文档分组"),
        (lambda t: t["fields"]["parent"].update(manifest_sha256="a"*64), "父检查点"),
    ):
        body = deepcopy(site.body)
        mutation(body["tasks"][key])
        with pytest.raises(ValueError, match=msg):
            build_report(site.plan, seal(body))


def test_equal_updates_fixed_tokens_locality_and_corpus_bridge():
    site = Station()
    p = site.plan
    for update in (512, 2048):
        first = site.accept(task(p, "batch12", "t", seed=101, update=update))
        site.accept(following(p, first, "batch48"))
    site.accept(task(p, "bridge12", "t", corpus="wikitext"))
    for name in ("local", "rewired"):
        traffic = dict(graph=dict(degree_sha256="1"*64, edges_sha256=digest(name)), by_layer_and_distance={
            "0>1/zero": dict(edges=2, observed_slots=32, positive_messages=12, received_mass=1.5)})
        site.accept(task(p, "exploration24", name), traffic=traffic)
    report = build_report(p, seal(site.body))
    paired = [r for r in report["batch_crossover"] if r["status"] == "paired"]
    assert len(paired) == 3
    equal_steps = next(r for r in paired if r["comparison"] == "equal_optimizer_updates")
    assert equal_steps["training_tokens"] == [2048, 8192] and equal_steps["optimizer_steps"] == [4, 4]
    spatial, = report["locality_and_scale"]
    assert spatial["status"] == "matched_rewire" and spatial["memory"] == "X"
    assert spatial["arms"]["local"]["traffic_by_distance"]["zero"]["positive_messages"] == 12
    assert report["scale_series"][0]["arms"]["local"][0]["k"] == 1
    assert len(report["bridge"]["by_model"]["t"]["fineweb_at_equal_training_tokens"]) == 2
    assert len(report["bridge"]["by_model"]["t"]["wikitext"]) == 1
    key = next(k for k, r in site.body["tasks"].items() if r["fields"]["model_id"] == "rewired")
    site.body["tasks"][key]["fields"]["work"]["tide_edge_traffic"]["graph"]["edges_sha256"] = digest("local")
    assert build_report(p, seal(site.body))["locality_and_scale"][0]["status"] == "same_edges"


def test_budget_winners_replay_both_development_rankings_separately_from_strict_matches():
    site = Station()
    p = site.plan
    p.pop("batch")
    families = {"tide": "t", "transformer": "dp", "moe": "m"}
    p["rates"] = [.0003, .0006]
    p["stages"].update(tune4=2048, tune24=4096)
    p["design"].update(fixed_groups={}, core=["best-b0"], budget_edges=[0, 999],
                       bins={"b0-" + fam: [m] for fam, m in families.items()})
    p["batch"] = "tide-r4-" + digest(p)[:12]
    site.body["batch"] = p["batch"]
    winners, best_evidence, formal_ids = [], {}, []

    def observation(d):
        r = site.body["tasks"][d["id"]]["fields"]
        e, a = r["evaluation"], r["activity"]
        return dict(task=d["id"], generation=1, model=r["model_id"], seed=r["seed"], lr=d["metadata"]["r4"]["case"]["lr"],
                    nll=e["nll"], coverage=e["coverage_sha256"], p=a["backbone_parameters"],
                    a=a["active_backbone_parameters"], ratio=a["active_ratio"])

    for role, model in families.items():
        shortlisted, evidence, tasks = [], {}, []
        for idx, lr in enumerate(p["rates"]):
            selection, tuned = [], []
            for seed in p["dev_seeds"]:
                first = site.accept(task(p, "tune4", model, seed=seed, lr=lr), bias=idx)
                more = site.accept(following(p, first, "tune24"), bias=idx)
                early, late = observation(first), observation(more)
                selection.append(early["nll"])
                tuned.append(late["nll"])
                evidence[first["id"]] = early
                best_evidence[more["id"]] = late
                tasks.append(more["id"])
            shortlisted.append(dict(role="development", model=model, lr=lr, mean_nll=sum(selection)/2))
            if idx == 0:
                winners.append(dict(role=role, model=model, lr=lr, mean_nll=sum(tuned)/2))
        key = "tune-b0-" + role
        site.body["decisions"][key + ".json"] = dict(schema="tide.r4.decision.v1", key=key, kind="tuning",
                stage="tune24", status="qualified", members=shortlisted, tasks=tasks, evidence=evidence, details={})
        for seed in p["formal_seeds"]:
            f96 = site.accept(task(p, "formal96", model, seed=seed))
            check = site.accept(following(p, f96, "confirmation", confirm=True, target=p["stages"]["formal96"]),
                                bias=.4 if role != "tide" else 0)
            formal_ids.extend((f96["id"], check["id"]))
    site.body["decisions"]["best-b0.json"] = dict(schema="tide.r4.decision.v1", key="best-b0", kind="budget_best",
            stage="long96", status="qualified", members=winners, tasks=formal_ids, evidence=best_evidence,
            details=dict(capacity_band="b0", missing_roles=[]))
    group = build_report(p, seal(site.body))["groups"]["best-b0"]
    assert group["selection_issues"] == [] and group["development_matching"] == {}
    formal = group["endpoints"]["formal96"]
    assert formal["status"] == "measured"
    assert formal["control_minus_tide_nll"]["transformer"]["interval95"] == pytest.approx([.4, .4])
    site.body["decisions"]["tune-b0-moe.json"]["members"].reverse()
    changed = build_report(p, seal(site.body))["groups"]["best-b0"]
    assert any("排序" in reason for reason in changed["selection_issues"])
    assert changed["endpoints"]["formal96"]["status"] == "incomplete"


@pytest.mark.parametrize("compressed", [True, False])
def test_standalone_small_return(tmp_path, monkeypatch, compressed):
    import hashlib
    from scripts import r4_small as small

    site = Station()
    site.anchor()
    body = site.body
    body.update(sampled_at=1.5, coverage={"exploration24": {"accepted": 4, "total": 4}})
    pending = next(k for k in body["tasks"] if k.startswith("confirmation"))
    body["members"][pending].update(state="running", reason="/site/private")
    del body["tasks"][pending]
    for row in body["tasks"].values():
        row.update(batches=[dict(first=1, last=2, batch=16, ranks=1)])
    src = tmp_path / ("r4.json.gz" if compressed else "r4.json")
    raw = json.dumps(seal(body)).encode()
    src.write_bytes(gzip.compress(raw) if compressed else raw)
    original = src.read_bytes()
    monkeypatch.setattr(small, "CHUNK", 13)
    data, batch_bytes, total = small.load_snapshot(src)
    assert 0 < batch_bytes < total and all("batches" not in row for row in data["tasks"].values())
    with pytest.raises(ValueError, match="本轮 R4"):
        small.compact(data)
    monkeypatch.setattr(small, "FIELD_BATCH", body["batch"])
    with pytest.raises(ValueError, match="模型清单"):
        small.compact(data)
    monkeypatch.setattr(small, "CATALOG", hashlib.sha256(b"da\ndp\nm\nt").hexdigest())
    summary, tiny = small.compact(data), small.compact(data, tiny=True)
    assert tiny["results"] == [r[:len(tiny["columns"])] for r in summary["results"]]
    assert len(summary["pending"]) == 1 and summary["pending"][0][-1] == "running"
    assert summary["groups"][0][0] == "anchor"
    assert "/site/private" not in json.dumps(summary) and pending not in json.dumps(summary)
    ids = {i: k for i, k in enumerate(sorted(body["members"]), 1)}
    assert len(summary["results"]) == len(body["tasks"])
    for row in summary["results"]:
        r = dict(zip(summary["columns"], row))
        f = body["tasks"][ids[r["task"]]]["fields"]
        assert r["nll"] == f["evaluation"]["nll"] and len(r["blocks"]) == 16
        assert r["optimizer_steps"] == f["optimizer_steps"]
        if r["stage"] == "confirmation":
            assert ids[r["parent"]] == f["parent"]["task"]
    out = tmp_path / "small.json.gz"
    small.save(out, summary)
    with pytest.raises(FileExistsError):
        small.save(out, tiny)
    assert json.loads(gzip.decompress(out.read_bytes())) == summary and src.read_bytes() == original
    corrupted = tmp_path / "bad.json"
    corrupted.write_bytes(raw.replace(b'"batch": 16', b'"batch": 17'))
    with pytest.raises(ValueError, match="校验未通过"):
        small.load_snapshot(corrupted)
