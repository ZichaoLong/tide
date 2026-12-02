from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from r3_efs.ledger import wire
from r3_window_worker import digest, file_sha, plan_identity
from r3_window_recovery_proof import _hash, verify_receipt, verify_restart


def write(folder, name, value):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire(value))
    return file_sha(path)


def make_window(root, *, skip_restart=False):
    import numpy as np
    import torch
    from pilotlab import worker3

    rel, run = root / "release", root / "run"
    identity = {"schema": "test-source", "build": 2}
    source = _hash(identity)
    base = rel / "payload/bases" / source
    (base / "foundation/src").mkdir(parents=True)
    files = {}
    for n in ("__init__.py", "worker.py", "worker3.py", "io.py"):
        name = "source/pilotlab/" + n
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "pilotlab" / n, base / name)
        files[name] = dict(sha256=file_sha(base / name), size=(base / name).stat().st_size)
    base_sha = write(base, "base.json", dict(identity=source, files=files))
    parent = "7" * 64
    start, case, seed = 2**20, "s0-g64r4", 2026112001
    task = dict(id="m-seed", seed=seed, sequence_length=128, stream_chunks=4, batch_size=8, source_identity=identity)
    c = dict(start=start, parent=dict(sha256=parent), task=task["id"])
    spec = dict(source=source, source_manifest=base_sha, cases={case: c}, model="m", tasks={task["id"]: task})
    b = digest(spec)
    write(rel, f"specs/{b}.json", spec)
    job = dict(mode="screen", model="m", binding=b, id="screen-example-s0-g64r4", ranks=4, batch=64,
               start_tokens=start, target_tokens=start + 131072, verify_restart_after_updates=4, seed=seed, case=case)
    plan, body = plan_identity(job, spec, rel)
    fork = dict(binding=b, model="m", source=source, old_source="0" * 64, parents={str(seed): dict(checkpoint=parent)})
    write(rel, "foundation-fork.json", fork)
    release = write(rel, "release.json", {"test": 1})
    write(root, "window.json", dict(tasks=[job], source_release=release))
    directory = run / "jobs" / job["id"]
    for empty in ("1", "4"):
        (directory / "generations" / empty).mkdir(parents=True)
    predecessors = [parent] * 4
    for g, u in ((2, 4), (3, 8), (5, 16)):
        area = directory / "generations" / str(g) / "models" / b
        write(area, "plan.json", body)
        write(area, "spec.json", spec)
        out = area / "out" / case
        (out / "checkpoints").mkdir(parents=True)
        tokens, steps = start + u * 64 * 128, 1024 + u
        block = np.arange(64 * 513, dtype=np.int32).reshape(64, 513)
        coverage = hashlib.sha256(str(tokens).encode()).hexdigest()
        if u == 4:
            chain = bytes(32)
            for data in block:
                chain = hashlib.sha256(chain + data.tobytes()).digest()
            coverage = chain.hex()
        ranks = []
        for i in range(4):
            path = out / "checkpoints" / f"g{g}-t{tokens}-r{i}.pt"
            cp = dict(schema=worker3.SCHEMA, task_id=task["id"], source_identity=identity,
                      tokens=tokens, steps=steps, model={"w": torch.tensor([u])}, optimizer={"step": u},
                      private_state={"rank": i}, rng={"seed": i}, stream={"rng": {"exposure": u}, "block": block, "cursor": 512},
                      execution_profile={"site": "local-window-npu"},
                      predecessor_sha256=parent if skip_restart else predecessors[i])
            cp["state_sha256"] = worker3.digest_tree(worker3._state(cp))
            torch.save(cp, path)
            part = dict(generation=g, path=str(path), sha256=file_sha(path), tokens=tokens, task_id=task["id"],
                        parameters=worker3.digest_tree(cp["model"]), state_sha256=cp["state_sha256"], coverage=coverage,
                        execution_profile=cp["execution_profile"], window_usage={"task": job["id"], "end": tokens})
            ranks.append(part)
        row = dict(case=case, plan=plan, tokens=tokens, coverage=coverage, ranks=ranks)
        write(out, "resume.json", row)
        predecessors = [p["sha256"] for p in ranks]
    final = dict(work_order=job, case=case, task=job["id"], seed=seed, binding=b, plan=plan, execution_plan=plan,
                 model="m", status="completed", parent=parent, release=release, run_generation=g, tokens=tokens,
                 checkpoints=[dict(rank=i, sha256=p["sha256"], state_sha256=p["state_sha256"]) for i,p in enumerate(ranks)],
                 records={"resume.json": row, f"selection-{tokens}.json":
                          dict(steps=steps, stream_rng=worker3.digest_tree(cp["stream"]["rng"]), coverage=coverage)})
    write(directory, "result.json", final)
    return job, final, fork, spec


def test_recovery_proof_replays_rank_ancestry_in_an_isolated_process(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    job, final, fork, spec = make_window(tmp_path)
    receipt = verify_restart(tmp_path, job, final)
    assert [g["generation"] for g in receipt["generations"]] == [2, 3, 5]
    assert receipt["boundary_tokens"] == 2**20 + 32768
    assert verify_receipt(receipt, job, final, fork, spec) == receipt
    for change in (lambda r: r["generations"][1]["ranks"][2].update(predecessor_sha256="b" * 64),
                   lambda r: r["generations"][0].update(tokens=2**20 + 16384),
                   lambda r: r["generations"][0].update(coverage="2" * 64),
                   lambda r: r.update(source="a" * 64),
                   lambda r: r["generations"][-1].update(coverage="0" * 64)):
        broken = deepcopy(receipt)
        change(broken)
        with pytest.raises(ValueError):
            verify_receipt(broken, job, final, fork, spec)
    body = next((tmp_path / "run/jobs" / job["id"] / "generations/2").rglob("*-r3.pt"))
    with body.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        verify_restart(tmp_path, job, final)


def test_early_checkpoint_without_a_later_consumer_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    job, final, _, _ = make_window(tmp_path, skip_restart=True)
    with pytest.raises(ValueError, match="跨代恢复"):
        verify_restart(tmp_path, job, final)


def test_detached_foundation_links_both_producers_and_both_screen_receipts(tmp_path, monkeypatch):
    from tide_efs_results import Evidence
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    job, final, fork, spec = make_window(tmp_path)
    restart = verify_restart(tmp_path, job, final)
    b = job["binding"]
    producer = "a" * 64
    spec["seed_order"] = [job["seed"], job["seed"] + 1, 2026112011]
    spec["cloud_runtime"] = {"torch": "fixture"}
    op = "foundation/src/op.py"
    original_base = dict(identity=fork["old_source"], files={op: {"sha256": "a" * 64}},
                         schema="tide-base/v1", paths={}, roots={})
    new_base = dict(original_base, identity=fork["source"], files={op: {"sha256": "c" * 64}})
    spec["source_manifest"] = digest(new_base)
    original_spec = dict(model="m", source=fork["old_source"], seed_order=spec["seed_order"],
                         source_manifest=digest(original_base))
    fork.update(schema="tide-r3-foundation-fork/v1", validation_release=final["release"], producer_release=producer,
                old_binding=digest(original_spec), changed_files={op: "c" * 64}, restart_proof=restart,
                local_screen_results=[])
    files = {f"payload/bases/{fork['source']}/base.json": wire(new_base),
             f"payload/bases/{fork['old_source']}/base.json": wire(original_base),
             f"specs/{fork['old_binding']}.json": wire(original_spec)}
    for i, seed in enumerate(spec["seed_order"][:2]):
        parent = fork["parents"][str(job["seed"])]["checkpoint"] if i == 0 else "6" * 64
        old_state = digest("state" + str(seed))
        prefix = dict(mode="prefix", status="completed", model="m", tokens=2**20, seed=seed, case=f"s{i}-prefix",
                      binding=fork["old_binding"], release=producer, checkpoints=[dict(sha256=parent, state_sha256=old_state)])
        original = digest(prefix)
        files[f"window/results/{original}.json"] = wire(prefix)
        fork["parents"][str(seed)] = dict(checkpoint=parent, state=old_state, receipt=original)
        v = deepcopy(final)
        j = v["work_order"]
        if i:
            j.pop("verify_restart_after_updates")
            j.update(case="s1-g64r4", seed=seed, id="screen-example-s1-g64r4")
        # A local receipt always retains its independent work order and its frozen development parent.
        j["input_checkpoints"] = [parent]
        c = dict(start=2**20, batch=64, ranks=4, parent=dict(sha256=parent, state_sha256=old_state),
                 task="m-seed" + (str(i) if i else ""))
        spec["cases"][j["case"]] = c
        spec["tasks"][c["task"]] = {**spec["tasks"]["m-seed"], "seed": seed, "id": c["task"]}
        v.update(task=j["id"], case=j["case"], mode="screen", seed=seed, batch=64, ranks=4, parent=parent,
                 task_sha256=digest(j), measurements=dict(site="local-window-npu", runtime=spec["cloud_runtime"],
                                                         train_tokens=131072, train_seconds=500., train_tps=262.144))
        resume = v["records"]["resume.json"]
        resume["case"] = j["case"]
        for p in resume["ranks"]:
            p["task_id"] = c["task"]
        v["endpoint"] = dict(case=j["case"], plan=v["plan"], seed=seed, tokens=v["tokens"],
                             coverage=resume["coverage"], nll=2.3, checkpoints=resume["ranks"])
        v["records"][f"selection-{v['tokens']}.json"].update(tokens=v["tokens"], selection=dict(nll=2.3))
        h = digest(v)
        files[f"window/foundation/{h}.json"] = wire(v)
        fork["local_screen_results"].append(h)
    evidence = Evidence.__new__(Evidence)
    evidence.models = {"m": {"binding": b}}
    evidence.spec = lambda _: spec
    evidence.plan = lambda _: final["plan"]
    catalog = {"source_release": producer, "files": dict.fromkeys(files)}
    evidence.foundation(fork, files.__getitem__, catalog)
    with pytest.raises(ValueError, match="实际差异"):
        evidence.foundation({**fork, "changed_files": {}}, files.__getitem__, catalog)
    edited = deepcopy(fork)
    edited["parents"][str(spec["seed_order"][1])]["checkpoint"] = "f" * 64
    with pytest.raises(ValueError, match="父权重"):
        evidence.foundation(edited, files.__getitem__, catalog)
    edited = deepcopy(fork)
    edited["restart_proof"]["generations"][-1]["ranks"][2]["predecessor_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="前件"):
        evidence.foundation(edited, files.__getitem__, catalog)
