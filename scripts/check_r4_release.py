#!/usr/bin/env python3
"""Exercise the shipped R4 program on a distinct miniature CPU batch with real optimizer steps."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilotlab.r4_campaign import task, write, digest


@contextmanager
def coordinator(mount, env, enabled):
    if not enabled:
        yield
        return
    proc = subprocess.Popen([sys.executable, mount / "job.py", "coordinator"], env=env)
    try:
        until = time.monotonic() + 60
        while not (mount / "state/authority/status.json").exists():
            if proc.poll() is not None or time.monotonic() >= until:
                raise RuntimeError("mini batch coordinator did not start")
            time.sleep(0.2)
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def run(update, runtime, directory):
    import numpy as np
    from pilotlab.catalog3 import exact_parameter_counts

    dest = directory.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    project = dest / "app"
    inputs = dest / "inputs"
    inputs.mkdir()
    package = dest / "package"
    mount = dest / "mount"
    with zipfile.ZipFile(update) as z:
        release = json.loads(z.read("site-release.json"))
        for k in release["files"]:
            if k.startswith("app/"):
                p = project / k[4:]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read("payload/" + k))
    sys.path.insert(0, str(project))
    corpus = inputs / "data/fineweb"
    corpus.mkdir(parents=True)
    g = np.random.default_rng(1931)
    splits = {}
    for name in ("train", "selection", "confirmation"):
        g.integers(1, 63, size=272, dtype="<u2").tofile(corpus / (name + ".bin"))
        idx = np.arange(0, 272, 17)
        np.save(corpus / (name + ".npy"), np.column_stack((idx, idx + 17)))
        splits[name] = dict(
            tokens=name + ".bin",
            documents=name + ".npy",
            document_count=16,
            effective_tokens=256,
            token_count=272,
        )
    write(
        corpus / "manifest.json",
        dict(vocab_size=64, dataset_id="r4-cpu-fixture-1931", token_dtype="<u2", splits=splits),
    )
    models = {
        "dense": dict(family="transformer", d=16, heads=1, layers=1, ffn_width=32, window=16),
        "moe": dict(
            family="moe",
            d=16,
            heads=1,
            layers=1,
            ffn_width=32,
            window=16,
            experts=2,
            top_k=1,
            router_gate="full-softmax-selected",
        ),
        "tide": dict(
            family="tide",
            config=dict(d=64, memory="S", budget=1, topology=dict(kind="lattice", n=2, depth=1)),
        ),
    }
    r5 = (project / "pilotlab/r5_campaign.py").is_file()
    sampling = (project / "pilotlab/r5_sampling.py").is_file()
    groups = r5 and release["revision"] >= 12
    if r5:
        models["moe"].update(experts=8, top_k=2, router_gate="selected-softmax", local="memory", group_size=4)
        models["tide"]["config"].update(scoring="private", residual="local")
    rows = {
        k: dict(
            family=s["family"],
            source="cpu-acceptance",
            model_sha256=digest(s),
            backbone=1 if r5 else exact_parameter_counts(s, 64)["backbone_total_parameters"],
        )
        for k, s in models.items()
    }
    plan = dict(
        schema="tide.r4.research.v1",
        rows=rows,
        design=dict(
            budget_edges=[0],
            bins={},
            core=[],
            crossover=[],
            bridge=[],
            fixed_groups={"anchor-1": ["tide"]},
            development_pools=[],
        ),
        datasets={"fineweb": "r4-cpu-fixture-1931"},
        stages=dict(exploration24=32, long96=64, continue128=96),
        training_backend="cpu",
        sequence_length=8,
        default_update_tokens=16,
        eval_tokens=16,
        confirmation_tokens=24,
        warmup_tokens=16,
        exploration_seed=23,
        dev_seeds=[24, 25],
        formal_seeds=[30, 31, 32],
        data_seed=26,
        default_lr=0.0003,
        matching={"parameter_relative": 0.1, "ratio_absolute": 0.02},
    )
    plan["batch"] = "tide-r4-" + digest(plan)[:12]
    if r5:
        from pilotlab.r5_models import describe

        for key, specification in models.items():
            rows[key].update(describe(specification, 64))
            rows[key].update(window=8, cohort="C", seeds=1)
        plan.update(
            schema="tide.r5.research.v1",
            formal_seeds=[30],
            replicate_seed=32,
            milestones_mi=[16 / 2**20, 32 / 2**20, 64 / 2**20],
        )
        plan["stages"].update(formal96=64)
        if groups:
            plan["stages"].update(probe=16, restore=32)
            plan["design"]["groups"] = {"C": list(models)}
        if sampling:
            from pilotlab.r4_train_data import Corpus
            from pilotlab.r5_sampling import ARMS, audit
            plan["stages"]["batch96"] = 256
            plan["design"]["crossover"] = ["dense"]
            plan["design"]["sampling"] = dict(arms=ARMS, seeds=[23], update_tokens=16, block=256,
                expected=audit(Corpus(corpus), 26, 8, 16, 256))
        plan["design"].update(core=["panel-C"], match={}, fixed_groups={"panel-C": ["tide"]})
        plan["batch"] = "tide-r5-" + digest(plan)[:12]
    write(inputs / "research.json", plan)
    write(inputs / "models.json", models)
    tasks = [task(plan, "exploration24", k) for k in models]
    if sampling:
        tasks.extend(task(plan, "batch96", "dense", sampling_arm=arm) for arm in ARMS)
    spec = dest / "spec.json"
    write(
        spec,
        dict(
            schema="runq.workload.v1",
            rolling=True,
            id=plan["batch"],
            tasks=tasks,
        ),
    )
    env = dict(
        os.environ,
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        RUNQ_DISABLE_NPU="1",
        RUNQ_AUTHORITY_HOME=str(dest / "private-host"),
    )
    sys.path.insert(0, str(ROOT / "scripts/remote_site"))
    from remote_site.snapshots import load_return

    def cmd(*args, limit=120):
        subprocess.run(list(map(str, args)), check=True, env=env, timeout=limit)

    cmd(
        sys.executable,
        ROOT / "scripts/pack_site.py",
        *(["--coordinated"] if release.get("coordination") == "mount" else []),
        "--spec",
        spec,
        "--project",
        project,
        "--inputs",
        inputs,
        "--runq-manifest",
        runtime,
        "--output",
        package,
        "--revision",
        str(release["revision"]) if r5 else "1",
    )
    cmd(
        sys.executable,
        package / (f"site-update-{release['revision']:03d}.pyz" if r5 else "site-update-001.pyz"),
        "--base",
        package / "site-base.zip",
        "--root",
        mount,
    )
    snap = dest / "mini.json.gz"
    with coordinator(mount, env, release.get("coordination") == "mount"):
        if groups:
            from scripts.r5_policy import build as policy
            from scripts.r5_return import read

            helper = ROOT / "scripts/r5_return.py"
            cmd(sys.executable, mount / "job.py", "snapshot", "--output", dest / "initial.json.gz")
            cmd(
                sys.executable,
                helper,
                "export",
                dest / "initial.json.gz",
                "--output",
                dest / "initial-small.json.gz",
            )
            before = read(dest / "initial-small.json.gz")
            batch = dict(
                group="X",
                models=[
                    dict(model_id="extra-a", spec=models["dense"]),
                    dict(model_id="extra-b", spec=dict(models["dense"], ffn_width=48)),
                ],
                promote=dict(top=1, continue128=True),
            )
            first = policy(plan, before, "append", {}, embedded=batch)
            second = policy(
                plan,
                before,
                "worksets",
                {},
                embedded={
                    "both": [dict(cohort=["C", "X"], stage="exploration24")],
                    "new": [dict(cohort="X")],
                },
                previous=first,
            )
            package_policy = policy(plan, before, "priority", dict(cohort=["both"]), 52, previous=second)
            write(dest / "panel.json", package_policy)
            for _ in range(2):
                cmd(sys.executable, mount / "job.py", "apply", dest / "panel.json")
            cmd(sys.executable, mount / "job.py", "probes")
        cmd(sys.executable, mount / "job.py", "run", "--cpu-only", "--idle-seconds", "12", limit=360)
        if groups:
            cmd(sys.executable, mount / "job.py", "probes")
        cmd(sys.executable, mount / "job.py", "seal", "--output", snap)
    manifest = load_return(snap)
    assert manifest["final"] and len(manifest["tasks"]) >= 7
    from collections import Counter

    stats = Counter(m["contract"]["r4"]["stage"] for m in manifest["members"].values())
    assert stats["confirmation"] >= (1 if r5 else 2) and stats["exploration24"] == (5 if groups else 3)
    if groups:
        assert len(manifest["tasks"]) == (18 if sampling else 15)
        if sampling:
            assert stats["batch96"] == 3
        assert manifest["decisions"]["append-X.json"]["status"] == "qualified"
        assert len(manifest["decisions"]["append-X.json"]["tasks"]) == 2
    moved = dest / "new-mount"
    mount.rename(moved)
    cmd(sys.executable, moved / "job.py", "status", "--brief")
    cmd(sys.executable, moved / "job.py", "import", snap, "--output", dest / "imported.json.gz")
    if r5:
        cmd(sys.executable, moved / "job.py", "group", "C")
        tool = ROOT / "scripts/r5_return.py"
        small = dest / "compact.json.gz"
        cmd(sys.executable, tool, "export", snap, "--output", small)
        for _ in range(2):
            cmd(sys.executable, tool, "import", small, "--output", dest / "checked.json.gz")
        if groups:
            sections = [("X", 8), ("both", 5), ("C", 10 if sampling else 7)]
            if sampling:
                cmd(sys.executable, moved / "job.py", "group", "mix")
                sections.append(("mix", 3))
            for group, total in sections:
                section = dest / (group + ".json.gz")
                cmd(
                    sys.executable,
                    tool,
                    "export",
                    snap,
                    "--group",
                    group,
                    "--only",
                    "--through",
                    "batch96" if group == "mix" else "exploration24",
                    "--output",
                    section,
                )
                assert len(read(section)["tasks"]) == total
                cmd(sys.executable, tool, "import", section, "--output", dest / "mixed.json.gz")
            assert len(read(dest / "mixed.json.gz")["tasks"]) == (18 if sampling else 15)
            assert read(dest / "mixed.json.gz")["partial"]
            cmd(sys.executable, tool, "import", small, "--output", dest / "mixed.json.gz")
            assert read(dest / "mixed.json.gz") == read(small)
        assert any(len(row["fields"]["work"]["quality_curve"]) == 3 for row in manifest["tasks"].values())
        print("R5 mini success", stats, small.stat().st_size)
        return
    cmd(
        sys.executable,
        moved / "current/app/r4_report.py",
        "--research",
        inputs / "research.json",
        "--input",
        dest / "imported.json.gz",
        "--output",
        dest / "research-report.json.gz",
    )
    cmd(sys.executable, moved / "current/app/r4_time.py", snap, "--cards", 8)
    print(
        json.dumps(
            dict(
                program=release["application_sha256"],
                runq=release["runq"],
                ranks="CPU",
                accepted=stats,
                compressed_result_bytes=snap.stat().st_size,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("update", type=Path)
    p.add_argument("--runq-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.update, a.runq_manifest, a.output)
