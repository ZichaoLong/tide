"""Exercise two pinned controller processes on a shared ledger with synthetic endpoints and tensor results."""
from contextlib import ExitStack
import os
from pathlib import Path
import select
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LAST = "tide-1"


def load_program(programs):
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent / "pilotlab"), str(SCRIPTS.parent)]
    if programs:
        sys.path.insert(0, str(programs))
        import controller
        import results
        from r3_efs import execution, offline, study
        sys.modules["tide_efs"] = controller
        sys.modules["tide_efs_results"] = results
    import test_r3_efs_exchange as fixture
    if programs:
        # The source fixtures insert the checkout in sys.path. Keep later imports pinned too.
        sys.path.insert(0, str(programs))
        for module in (controller, results, execution, offline, study, sys.modules["tide_calibration_rules"]):
            assert Path(module.__file__).parent in (programs, programs / "r3_efs")
    return fixture


def evaluate_one(f, ctl, work, revision, after_dispatch=None):
    from r3_efs import execution
    from r3_efs.ledger import execution_receipt
    from tide_efs import main
    mid, binding = work["model"], work["binding"]
    run = ctl.directory.parent
    work = dict(work, site=f.NPU_SITE, threads=3, policy_revision=f.current_revision(ctl))
    claim, _ = ctl.exchange.acquire(work, lambda _: None)
    name = "fixture-" + claim.owner
    f.bind(ctl.results / "sessions" / claim.owner / "allocation.json",
           dict(name=name, release=ctl.exchange.scope["release"], backend=f.NPU_SITE,
                device_runtime=dict(program_revision=f"{revision:03d}")))
    engine = execution.Execution.__new__(execution.Execution)
    engine.study, engine.release, engine.static = ctl, ctl.release, False
    engine.checkpoints, engine.cache = run / "checkpoints", run / "cache"
    engine.entrypoint, engine.data_inputs = ctl.release / "job.py", {}
    engine.blob = lambda fingerprint: run / "tensor-stand-in" / fingerprint
    template = engine.cache / binding
    template.mkdir(parents=True, exist_ok=True)
    f.bind(template / "spec.json", ctl.spec(binding))
    f.bind(template / "plan.json", {})
    with patch.object(execution, "prepare", return_value=template):
        argv, = engine.commands(work, claim, None)
    if after_dispatch:
        after_dispatch()

    def evaluate(area, entry, model, seal, token, out, *, formal_tokens, evaluation_tokens, **options):
        assert (model, token, formal_tokens, evaluation_tokens) == (mid, claim.token, f.FORMAL, 131072)
        ep = ctl.products[binding, work["case"] + "@" + str(f.FORMAL)]["endpoint"]
        f.bind(out, dict(model=mid, binding=binding, formal=entry["old_formal_sha256"], plan=entry["plan"],
                         parent=entry["checkpoint_sha256"][0], seed=entry["seed"], seal=seal, queue_key=token,
                         job=name, coverage=ep["coverage"], training_tokens=0, finite_parameters=True,
                         execution_profile=ep["execution_profiles"][0], causality=dict(within_tolerance=True),
                         confirmation=dict(nll=2.8123456789, requested_tokens=131072, tokens=131072,
                                           split="confirmation", status="completed")))
    evaluator = SimpleNamespace(__file__=ctl.release / "worker/tide_calibration_products.py", confirm_endpoint=evaluate)
    with patch.dict(sys.modules, tide_calibration_products=evaluator), patch.dict(os.environ, TIDE_R3_SITE=f.NPU_SITE), \
            patch.object(sys, "argv", argv[2:]):
        assert main(release=ctl.release, runtime_receipt=dict(protocol=f.sites.INDEPENDENT)) == 0
    product = engine.product(work, claim)
    product["execution"] = execution_receipt(work, dict(key=claim.token, state="succeeded"))
    assert ctl.ledger.decide(claim, "completed", product=product)


def actor(root, revision, overlap, programs):
    f = load_program(programs)
    src, run = root / "release", root / "target"
    owners, manifest = f.read(src / "owners.json"), f.read(run / "manifest.json")
    owner = "source-007" if revision == 7 else "source-008"
    ctl = f.Study(src, run / "state", run / "results", f.Ledger(run / "state", owner))
    if programs:
        assert f.read(programs / "runtime.json")["program_revision"] == revision
    with pytest.MonkeyPatch.context() as mp:
        f.bind_fixture_split(mp, manifest, ctl.models["tide-0"]["binding"])
        ctl.attach_sites(f.NPU_SITE, owners)
        ctl.exchange.activate_independent(write=False)
        if revision == 8:
            ctl.rolling_confirmations = True
        ready = ctl.ready()
        if revision == 7:
            assert not any(w["kind"] == "held" for w in ready)
            formal, = [w for w in ready if w["kind"] == "segment" and w["model"] == LAST]
            assert formal["world"] == 2 and formal["limit"] == f.FORMAL
            claim, _ = ctl.exchange.acquire(formal, lambda _: None)
            print("training", flush=True)
            assert input() == "finish"
            ctl.refresh()
            assert not ctl.seal and len(ctl.confirmed) == (463 if overlap else 464)
            f.accept(ctl, LAST, formal["case"], f.FORMAL, claim=claim)
            remaining = ctl.ready()
            assert len(ctl.seal["models"]) == 465
            assert len(remaining) == (2 if overlap else 1)
            last, = [w for w in remaining if w["name"] == "held/" + LAST]
            if overlap:
                active, = [w for w in remaining if w != last]
                assert "model_seal" not in active
                assert ctl.exchange.acquire(active, lambda _: None) is None
            evaluate_one(f, ctl, last, revision)
            if overlap:
                print("sealed", flush=True)
                assert input() == "008-finished"
            assert not ctl.ready() and ctl.finish()
        else:
            items = [w for w in ready if w["kind"] == "held"]
            assert len(items) == 464 and all(w["model"] != LAST and w["world"] == 1 for w in items)
            assert not ctl.seal
            for w in items[:-1]:
                evaluate_one(f, ctl, w, revision)

            def wait_for_site_seal():
                print("evaluating", flush=True)
                assert input() == "sealed"
                ctl.refresh()
                assert ctl.seal and LAST in ctl.confirmed
                assert items[-1]["model_seal"]["entry"] == ctl.seal["models"][items[-1]["model"]]

            evaluate_one(f, ctl, items[-1], revision, wait_for_site_seal if overlap else None)
            rest = ctl.ready()
            if overlap:
                assert not rest and len(ctl.confirmed) == 465
            else:
                assert not ctl.finish() and not ctl.seal and len(ctl.confirmed) == 464
                assert [w["model"] for w in rest] == [LAST] and ctl.exchange.acquire(rest[0], lambda _: None) is None


@pytest.mark.parametrize("overlap", [False, True], ids=["008-exits-first", "007-seals-during-008-evaluation"])
def test_464_model_receipts_and_original_007_finish(tmp_path, monkeypatch, overlap):
    f = load_program(None)
    from r3_c945_job import open_bundle
    from r3_efs.offline import merge_results
    src, owners, manifest = f.fixture_release(tmp_path, full=True, version="v6", paired_target=True)
    nr = tmp_path / "target"
    target = f.setup_site(nr, src, owners, manifest, f.NPU_SITE)
    local = f.setup_site(tmp_path / "local", src, owners, manifest, f.sites.LOCAL)
    f.bind_fixture_split(monkeypatch, manifest, target.models["tide-0"]["binding"])
    for ctl in (target, local):
        ctl.exchange.activate_field_split(write=True)
        ctl.exchange.activate_independent(write=True)
    for ctl, mid, world in ((local, "tide-0", 1), (target, LAST, 2)):
        for limit in (f.SCREEN, f.FOLLOW):
            for seed in range(2):
                for batch, ranks in ((2, 1), (4, world)):
                    f.accept(ctl, mid, f"s{seed}-g{batch}r{ranks}", limit)
            ctl.ready()
        f.accept(ctl, mid, "s2-prefix", f.MI)
    f.accept(local, "tide-0", "s2-g4r1", f.FORMAL)
    local.ready()
    f.confirm(local, "tide-0")
    local.ready()
    assert local.finish()
    for mid in sorted(set(owners) - {"tide-0", LAST}):
        f.accept(target, mid, "s2-g2r1", f.FORMAL)
    def command(revision):
        cmd = [sys.executable, "-B", __file__, str(tmp_path), str(revision), str(int(overlap))]
        path = os.environ.get(f"TIDE_TEST_C945_{revision:03d}_BUNDLE")
        if path:
            programs = tmp_path / str(revision)
            with open_bundle(Path(path).read_bytes()) as archive:
                archive.extractall(programs)
            cmd.append(str(programs))
        return cmd

    def export(ctl, path, final):
        run = ctl.directory.parent
        return f.export(run, src, ctl.directory, run / "checkpoints", ctl.results, path, require_site_final=final)

    with ExitStack() as cleanup:
        def start(revision):
            process = subprocess.Popen(command(revision), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            cleanup.callback(process.wait)
            cleanup.callback(process.kill)
            return process

        def message(process, expected):
            assert select.select([process.stdout], [], [], 120)[0] and process.stdout.readline().strip() == expected

        old = start(7)
        message(old, "training")
        new = start(8)
        if overlap:
            message(new, "evaluating")
        else:
            assert new.wait(timeout=300) == 0
        partial = tmp_path / "partial.tar.gz"
        report = export(target, partial, False)
        assert report["new_b"] == 464 and report["confirmations"] == 0
        with tarfile.open(partial) as tar:
            assert all(b"2.8123456789" not in tar.extractfile(m).read() for m in tar if m.isfile())
        if overlap:
            old.stdin.write("finish\n")
            old.stdin.flush()
            message(old, "sealed")
            new.communicate("sealed\n", timeout=120)
            assert new.returncode == 0
        old.communicate("008-finished\n" if overlap else "finish\n", timeout=120)
        assert old.returncode == 0
    final = tmp_path / "target-final.tar.gz"
    report = export(target, final, True)
    assert (report["status"], report["confirmations"], report["model_sealed_confirmations"]) == ("site_final", 465, 464)
    local_file = tmp_path / "local-final.tar.gz"
    export(local, local_file, True)
    merged = tmp_path / "merged.json"
    joined = merge_results([final, local_file], merged, f.collect)
    assert (joined["new_b"], joined["confirmations"], joined["confirmed_relations"]) == (466, 466, 1032)
    models = f.read(merged)["models"]
    assert sum("confirmation_model_seal_sha256" in row for row in models.values()) == 464
    assert "confirmation_model_seal_sha256" not in models[LAST]
    if not overlap:
        from r3_efs.confirmations import recover_confirmations
        # A mounting client can complete missing CPU publications from accepted EFS decisions.
        original = {name: (target.results / name).read_bytes() for name in ("site-cohort.json", "site-final.json")}
        for name in original:
            (target.results / name).unlink()
        client = f.Study(src, target.directory, target.results, f.Ledger(target.directory, "recovery-client"))
        client.attach_sites(f.NPU_SITE, owners)
        client.exchange.activate_independent(write=False)
        recovered = recover_confirmations(client, nr / "checkpoints")
        assert recovered["site_final"] and recovered["confirmations"] == 465
        assert all((target.results / name).read_bytes() == body for name, body in original.items())
        allocation = target.results / "sessions/source-008/allocation.json"
        original_allocation = allocation.read_bytes()
        session = f.read(allocation)
        session["device_runtime"]["program_revision"] = "007"
        allocation.write_bytes(f.wire(session))
        with pytest.raises(ValueError, match="逐模型确认缺少 008"):
            export(target, tmp_path / "wrong-producer.tar.gz", True)
        allocation.write_bytes(original_allocation)
    target.refresh()
    mid = "control-1"
    folder = target.directory / "tasks" / f.key("held/" + mid) / "1"
    decision = f.read(folder / "decision.json")
    early = decision["product"]["model_seal"]
    early["entry"]["checkpoint_sha256"].append(f.key("different rank"))
    decision["product"]["seal"] = f.hashed(early)
    (folder / "decision.json").write_bytes(f.wire(decision))
    accepted = dict(task=decision["task"], generation=1, product=decision["product"])
    (target.results / "accepted" / (folder.parent.name + ".json")).write_bytes(f.wire(accepted))
    with pytest.raises(ValueError, match="逐模型封存与整站封存条目不符"):
        export(target, tmp_path / "invalid.tar.gz", True)


if __name__ == "__main__":
    actor(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
