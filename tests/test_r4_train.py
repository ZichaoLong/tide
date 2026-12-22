import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from pilotlab.models3 import build_model
from pilotlab.r4_train_data import Corpus


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value))


def dataset(root):
    root.mkdir(parents=True)
    splits = {}
    for seed, name in enumerate(("train", "selection", "confirmation"), start=1):
        rng = np.random.default_rng(seed)
        lens = np.array([3, 10, 7, 18, 12])
        ends = lens.cumsum()
        ranges = np.column_stack((ends - lens, ends))
        rng.integers(1, 23, size=ends[-1]).astype("<u2").tofile(root / (name + ".bin"))
        np.save(root / (name + ".npy"), ranges)
        splits[name] = dict(tokens=name + ".bin", documents=name + ".npy", document_count=len(lens),
                            token_count=int(ends[-1]), effective_tokens=int(ends[-1] - len(lens)))
    write(root / "manifest.json", dict(vocab_size=24, dataset_id="tiny-frozen", token_dtype="<u2", splits=splits))


def test_random_access_preserves_token_context_and_document_boundaries(tmp_path):
    dataset(tmp_path / "data")
    stream = Corpus(tmp_path / "data").stream("train", 11, 4)

    def targets(rows):
        return [(r.epoch, r.document, r.offset, p) for r in rows for p in range(r.first, r.stop)]

    all_rows = list(stream.windows(0, 98))
    resumed = list(stream.windows(0, 9)) + list(stream.windows(9, 89))
    assert targets(all_rows) == targets(resumed)
    x, y = stream.tensors(resumed, torch.device("cpu"))
    assert (y != -100).sum().item() == 98
    for i, row in enumerate(resumed):
        start, stop = stream.docs[row.document]
        assert start + row.offset + row.stop < stop
        assert x[i, :row.stop].tolist() == stream.tokens[start+row.offset:start+row.offset+row.stop].tolist()
        assert y[i, row.first:row.stop].tolist() == stream.tokens[start+row.offset+row.first+1:start+row.offset+row.stop+1].tolist()
    with pytest.raises(ValueError, match="held-out"):
        list(Corpus(tmp_path / "data").stream("selection", 0, 4).windows(2, 45))


@pytest.mark.parametrize("gate,moves", [("legacy-selected-softmax", False), ("full-softmax-selected", True)])
def test_top1_router_gradient_from_language_loss_alone(gate, moves):
    spec = dict(family="moe", d=16, layers=1, heads=2, ffn_width=20, top_k=1, experts=3, window=8, router_gate=gate)
    torch.manual_seed(2)
    model = build_model(spec, 24)
    tokens = torch.arange(24).reshape(4, 6)
    targets = (tokens + 3) % 24
    out = model(tokens, target_mask=(tokens >= 0))
    nll = torch.nn.functional.cross_entropy(out.logits.flatten(0, 1), targets.flatten())
    router = model.blocks[0].moe.router.weight
    gradient, = torch.autograd.grad(nll, router)
    assert torch.isfinite(gradient).all()
    assert bool(gradient.abs().sum() > 0) == moves
    if moves:
        # Numerical derivative along a direction with fixed discrete choices.
        index = tuple(int(i) for i in torch.unravel_index(gradient.abs().argmax(), gradient.shape))
        reference = copy.deepcopy(model).double()
        w = reference.blocks[0].moe.router.weight
        with torch.no_grad():
            saved = w[index].item()
            values = []
            for sign in (-1, 1):
                w[index] = saved + sign * 1e-5
                logits = reference(tokens, target_mask=(tokens >= 0)).logits
                values.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten()).item())
        assert gradient[index].item() == pytest.approx((values[1] - values[0]) / 2e-5, rel=5e-3, abs=1e-8)


class Station:
    def __init__(self, path, cases, monkeypatch, *, tasks=None):
        installed = shutil.which("runq")
        if not installed:
            pytest.skip("local integration needs a runq installation")
        self.cli = Path(os.environ.get("R4_TEST_RUNQ", installed)).resolve()
        monkeypatch.syspath_prepend(str(self.cli.parent))
        from runqlib.work_ledger import Journal
        self.root = path / "work"
        self.inputs = path / "inputs"
        dataset(self.inputs / "data" / "fineweb")
        tasks = tasks or [dict(id=name, restart="checkpoint", checkpoint_keep=2, variants=[
            dict(id="cpu", backend="cpu", threads=1, ram_mib=1000, argv=["true"])],
            metadata={"r4": {"case": case}}) for name, case in cases.items()]
        self.j = Journal(self.root, dict(schema="runq.workload.v1", id="r4-test", tasks=tasks))
        self.grant = dict(variant="cpu", parts=[dict(node="cpu")])

    def launch(self, key, world=1, *, loan=None, wide_ticket=None, kill_after_save=False, release=None):
        from runqlib.work_ledger import latest_checkpoint
        j = self.j
        claim = j.claim(j.get(key), "node", self.grant, loan=loan)
        assert j.start_group(claim)
        area = j.attempt(claim)
        area.mkdir(parents=True, exist_ok=True)
        if wide_ticket is not None:
            wide = j.claim(wide_ticket, "node", self.grant, victims={key: claim["generation"]})
            write(area / "yield.json", dict(task="wide", owner="node", generation=wide["generation"],
                                            borrower_generation=claim["generation"]))
        import tide
        paths = [ROOT, ROOT / "scripts" / "remote_site", self.cli.parent, Path(tide.__file__).resolve().parents[1]]
        if release:
            paths = [release / "app", release, release / "runq"]
        procs = []
        logs = []
        for rank in range(world):
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                       RUNQ_DEVICE="cpu", RUNQ_THREADS="1", RUNQ_CLI=str(self.cli), RUNQ_TASK=key,
                       RUNQ_VARIANT=claim["variant"], RUNQ_WORKLOAD=str(self.root), RUNQ_ATTEMPT_DIR=str(area),
                       RUNQ_GENERATION=str(claim["generation"]), RUNQ_RANK=str(rank), RUNQ_WORLD_SIZE=str(world),
                       RUNQ_YIELD_REQUEST=str(area / "yield.json"), TIDE_SITE_ALLOW_YIELD="1" if loan else "0",
                       TIDE_SITE_INPUTS=str(self.inputs), TIDE_SITE_RESULT=str(area / f"result-r{rank}.json"),
                       RUNQ_RESUME_MANIFEST=(claim.get("checkpoint") or {}).get("manifest", ""))
            command = [sys.executable, "-m", "pilotlab.r4_train", "--case", "@task"]
            if kill_after_save:
                # Inject only the external failure, after the real complete-group commit.
                command = [sys.executable, "-c", (
                    "from pilotlab.r4_train_state import Workers\n"
                    "from pilotlab.r4_train import main\nimport signal, os\n"
                    "save = Workers.checkpoint\n"
                    "def crash(self, *args):\n"
                    "    save(self, *args)\n"
                    "    check = getattr(self, '_successor', None)\n"
                    "    if check and check.future: assert check.future.result(10)\n"
                    "    os.kill(os.getpid(), signal.SIGKILL)\n"
                    "Workers.checkpoint=crash\nmain(['--case','@task'])")]
            logs.append((area / f"test-r{rank}.log").open("w+"))
            procs.append(subprocess.Popen(command, env=env, cwd=paths[0], stdout=logs[-1], stderr=subprocess.STDOUT))
        try:
            for proc, log in zip(procs, logs):
                rc = proc.wait(timeout=120)
                log.seek(0)
                assert rc == (-9 if kill_after_save else 0), log.read()
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            for f in logs:
                f.close()
        old = j.get(key)
        point = latest_checkpoint(area, verify=True)
        assert point is not None
        if kill_after_save or (area / "yield-ack.json").is_file():
            source = point
            if os.environ.get("RUNQ_COORDINATED") == "1":
                from runqlib.work_ledger import recovery_checkpoint
                source = recovery_checkpoint(j, old, yielded=(area / "yield-ack.json").is_file())
            assert j.transition(old, "pending", checkpoint=source)
            assert not (area / "result-r0.json").exists()
            return point
        result = json.loads((area / "result-r0.json").read_bytes())
        for rank in range(world):
            assert json.loads((area / f"result-r{rank}.json").read_bytes()) == result
        assert j.transition(old, "accepted")
        return result

    def leader(self, key):
        from runqlib.work_ledger import latest_checkpoint
        path = Path(latest_checkpoint(self.j.attempt(self.j.get(key)))["manifest"])
        manifest = json.loads(path.read_bytes())
        return torch.load(path.parent / manifest["ranks"][0]["sha256"], map_location="cpu", weights_only=False)


def small(model, **overrides):
    return dict(dict(model=model, model_id=model["family"], corpus="fineweb", seed=3, update_tokens=8, target_tokens=19,
                     lr=1e-3, warmup_tokens=8, sequence_length=4, evaluation_split="selection", evaluation_tokens=17,
                     activity_tokens=7, checkpoint_steps=1, microbatch_rows=2), **overrides)


def test_real_two_rank_yield_resume_and_accepted_parent(tmp_path, monkeypatch):
    dense = dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8)
    cases = dict(wide=small(dense), uninterrupted=small(dense), borrower=small(dense),
                 confirm=small(dense, start_tokens=19, parent_task="borrower", evaluation_split="confirmation"),
                 extension=small(dense, start_tokens=19, target_tokens=30, update_tokens=11, parent_task="borrower"))
    s = Station(tmp_path, cases, monkeypatch)
    full = s.launch("uninterrupted", world=2)
    from pilotlab.r4_campaign import digest
    assert full["resources"]["model_sha256"] == digest(dense)
    train_ranks = full["resources"]["ranks"]
    assert sum(r["train_work"]["physical_input_slots"] for r in train_ranks) >= full["tokens"]
    for r in train_ranks:
        work = r["train_work"]
        assert work["gradient_allreduce_operand_bytes"] > 0 and work["gradient_allreduce_calls"] >= 3
        assert work["sampled_steps"] == 2 and work["forward_loss_seconds"] > 0 and work["backward_seconds"] > 0
        assert work["successful_checkpoint_calls"] == 3 and work["checkpoint_blob_bytes"] > 0
    ticket = s.j.transition(s.j.get("wide"), "opening", owner="node", turn=1)
    first = s.launch("borrower", world=2, loan=dict(task="wide", owner="node", turn=1), wide_ticket=ticket)
    assert first["step"] == 1 and len(json.loads(Path(first["manifest"]).read_bytes())["ranks"]) == 2
    resumed = s.launch("borrower", world=2)
    assert resumed["tokens"] == 19 and resumed["steps"] == 3 and resumed["evaluation"] == full["evaluation"]
    assert all(r["train_work"]["successful_checkpoint_calls"] == 2 for r in resumed["resources"]["ranks"])
    a, b = s.leader("borrower"), s.leader("uninterrupted")
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name])
    for k in a["optimizer"]["state"]:
        for slot in a["optimizer"]["state"][k]:
            assert torch.equal(a["optimizer"]["state"][k][slot], b["optimizer"]["state"][k][slot])
    monkeypatch.setenv("R4_MICROBATCH_ROWS", "1")
    confirm = s.launch("confirm")
    assert confirm["segment_steps"] == 0 and confirm["parent"]["generation"] == 2
    assert confirm["evaluation"]["split"] == "confirmation" and confirm["activity"]["active_ratio"] == 1
    assert confirm["resources"]["microbatch_rows_per_rank"] == 1
    assert confirm["resources"]["ranks"][0]["train_work"]["physical_input_slots"] == 0
    ext = s.launch("extension")
    assert ext["tokens"] == 30 and ext["steps"] == 4 and ext["segment_steps"] == 1
    assert ext["parent"]["manifest_sha256"] == resumed["checkpoint"]["manifest_sha256"]


@pytest.mark.parametrize("model", [
    dict(family="moe", d=16, heads=2, layers=1, ffn_width=24, window=8, top_k=1, experts=4),
    dict(family="tide", config=dict(d=64, memory="K", topology=dict(kind="multiscale", profile="compact-7", n=2,
                                                                    hubs=1, timing="timed", partition="singleton"))),
])
def test_fresh_process_cpu_training_and_hard_recovery(tmp_path, monkeypatch, model):
    c = dict(small(model), checkpoint_steps=500, checkpoint_interval_seconds=0.000001)
    s = Station(tmp_path, dict(train=c), monkeypatch)
    interrupted = s.launch("train", kill_after_save=True)
    assert interrupted["step"] == 1
    result = s.launch("train")
    assert result["steps"] == 3 and result["tokens"] == 19 and result["activity"]["measured_tokens"] == 7
    assert 0 < result["activity"]["active_ratio"] <= 1
    assert result["evaluation"]["nll"] > 0 and sum(g["tokens"] for g in result["evaluation"]["groups"]) == 17
    if model["family"] == "moe":
        assert sum(result["work"]["router_counts"]["0"]) == 7
        assert result["work"]["router_gate"] == "full-softmax-selected"
    else:
        traffic = result["work"]["tide_edge_traffic"]
        assert sum(b["edges"] for b in traffic["by_layer_and_distance"].values()) == traffic["graph"]["edges"]
        assert sum(b["positive_messages"] for b in traffic["by_layer_and_distance"].values()) > 0
        assert all(0 <= b["positive_messages"] <= b["observed_slots"] and b["received_mass"] >= 0
                   for b in traffic["by_layer_and_distance"].values())
        assert result["work"]["physical_forward_counts"]["candidate_slots"] > 0


@pytest.mark.parametrize("target_tokens, steps", [(19, 3), (8, 1)], ids=["mid-training", "endpoint"])
def test_mount_two_rank_streamed_checkpoint_and_recovery(tmp_path, monkeypatch, target_tokens, steps):
    case = small(dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8),
                 target_tokens=target_tokens)
    s = Station(tmp_path, dict(train=case, reference=case), monkeypatch)
    from runqlib.work_authority import singleton

    local = tmp_path / "node-queue"
    local.mkdir()
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "mount-host"))
    monkeypatch.setenv("RUNQ_COORDINATED", "1")
    monkeypatch.setenv("RUNQ_HOME", str(local))
    s.grant["parts"] = [dict(node="cpu", slots=[[0, 0], [1, 1]])]
    monkeypatch.setenv("RUNQ_PARTICIPANTS", json.dumps(s.grant["parts"]))
    # No coordinator service loop or permits during any of these operations.
    with singleton(s.root):
        uninterrupted = s.launch("reference", world=2)
        point = s.launch("train", world=2, kill_after_save=True)
        assert point["step"] == 1
        result = s.launch("train", world=2)
        assert result["steps"] == steps and result["tokens"] == target_tokens
        assert result["evaluation"] == uninterrupted["evaluation"]
        assert result["checkpoint"]["generation"] == 2 and result["checkpoint"]["step"] == steps
        assert not list((s.root / "attempts").glob("*/*/staging"))
        assert not list((s.root / "authority/io").glob("*/*.json"))
        for r in result["resources"]["ranks"]:
            stats = r["train_work"]
            phases = stats["checkpoint_phases"]
            assert 0 < phases["write"] <= sum(phases.values()) <= stats["checkpoint_seconds"]
        reference = s.leader("reference")["model"]
        for k, v in s.leader("train")["model"].items():
            assert torch.equal(v, reference[k])


def test_r5_two_hard_stops_reclaim_and_continue_parent(tmp_path, monkeypatch):
    dense = dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8)
    case = small(dense, study="R5", observe_mi=[16 / 2**20], target_tokens=40)
    child = dict(case, start_tokens=40, target_tokens=56, parent_task="train")
    s = Station(tmp_path, dict(train=case, reference=case, child=child), monkeypatch)
    from runqlib.work_history import collect
    from runqlib.work_ledger import latest_checkpoint
    from runqlib.work_authority import singleton
    monkeypatch.syspath_prepend(str(ROOT/"scripts/remote_site"))
    from scripts.remote_site.results import segments, trajectory

    local = tmp_path / "cpu-local"
    local.mkdir()
    monkeypatch.setenv("RUNQ_AUTHORITY_HOME", str(tmp_path / "writer"))
    monkeypatch.setenv("RUNQ_COORDINATED", "1")
    monkeypatch.setenv("RUNQ_HOME", str(local))
    s.grant["parts"] = [dict(node="cpu", slots=[[0, 0], [1, 0]])]
    monkeypatch.setenv("RUNQ_PARTICIPANTS", json.dumps(s.grant["parts"]))
    (tmp_path/"shared").mkdir()
    (s.root/"attempts").symlink_to(tmp_path/"shared")
    with singleton(s.root):
        baseline = s.launch("reference", world=2)
        resume = None
        for g in (1, 2, 3):
            output = s.launch("train", world=2, kill_after_save=g < 3)
            head = s.j.get("train")
            area = s.j.attempt(head)
            # Station runs the actual trainer directly. Supply only the rank
            # wrapper's small launch receipt for the ancestry reader.
            write(area/"application-r0.json", dict(generation=g, task="train", world=2,
                                                   variant="cpu", resume=resume))
            if g < 3:
                assert output["step"] == g
                resume = output["manifest"]
        assert output["evaluation"] == baseline["evaluation"]
        assert collect(s.j, head, 1, grace=0)["reclaimed"] > 0
        assert collect(s.j, head, 2, grace=0)["groups"] == 1
        assert latest_checkpoint(area.parent/"1") is None
        assert latest_checkpoint(area.parent/"2")["step"] == 2
        assert latest_checkpoint(area)["step"] == 5
        parts = segments(area, s.root)
        assert [x[3] for x in parts] == [1, 2, None]
        assert trajectory(parts)["optimizer_steps"] == 5
        a, b = s.leader("train"), s.leader("reference")
        for name in a["model"]:
            assert torch.equal(a["model"][name], b["model"][name])
        for k, slots in a["optimizer"]["state"].items():
            for name in slots:
                assert torch.equal(slots[name], b["optimizer"]["state"][k][name])
        extended = s.launch("child", world=2)
        assert extended["tokens"] == 56 and extended["parent"]["generation"] == 3


def test_interleaving_hard_stop_rank_change_and_parent(tmp_path, monkeypatch):
    from pilotlab.r5_sampling import ARMS, audit

    dense = dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8)
    c = small(dense, study="R5", sampling_arm="mix1", training_stream=ARMS["mix1"],
              observe_mi=[16 / 2**20], target_tokens=40, checkpoint_steps=2, data_seed=611)
    child = dict(c, start_tokens=40, target_tokens=80, parent_task="resume")
    cases = dict(reference=c, resume=c, resize=c, child=child)
    station = Station(tmp_path, cases, monkeypatch)
    corpus = Corpus(station.inputs / "data" / "fineweb")
    expected = audit(corpus, 611, 4, 8, 40)["mix1"]
    ref = station.launch("reference", world=2)
    for name, width in [("resume", 2), ("resize", 1)]:
        assert station.launch(name, world=2, kill_after_save=True)["step"] == 2
        result = station.launch(name, world=width)
        assert result["resources"]["training_stream"] == ARMS["mix1"]
        assert result["work"]["document_batches"] == ref["work"]["document_batches"] == expected
        if width == 2:
            assert ref["evaluation"] == result["evaluation"]
            for k, v in station.leader("resume")["model"].items():
                assert torch.equal(v, station.leader("reference")["model"][k])
    extended = station.launch("child")
    assert extended["work"]["document_batches"]["updates"] == 10
    assert extended["work"]["document_batches"]["tokens"] == 80
    assert extended["segment_steps"] == 5
