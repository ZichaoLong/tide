"""Remote training control flow with a deterministic scalar backend and the real checkpoint journal."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SRC), str(SRC / "remote_site")]
CLI = Path(os.environ.get("TIDE_TEST_RUNQ") or shutil.which("runq")).resolve()
sys.path.append(str(CLI.parent))

import site_metrics
import tide_segmented_worker as worker
from result_contract import accepted_fields, publish_access, validate_contract
from results import export, segments, trajectory
from runqlib.work_ledger import Journal, latest_checkpoint


def module(name, **values):
    obj = ModuleType(name)
    obj.__dict__.update(values)
    return obj


class Tensor:
    def __init__(self, size):
        self.size = size

    def __getitem__(self, index):
        return self

    def numel(self):
        return self.size


class Stream:
    def __init__(self, store, task, restored=None):
        self.size = task["batch_size"]
        self.chunks = task["stream_chunks"]
        self.cursor = (restored or {}).get("cursor", 0)
        self.block = []

    def next(self):
        self.cursor = self.cursor % self.chunks + 1
        return Tensor(self.size), Tensor(self.size), True

    def state_dict(self):
        return dict(rng="stream", cursor=self.cursor, block=self.block)


class Native(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "shared"
        self.tasks = ["prefix", "consumer", "wide"]
        v = dict(id="cpu", backend="cpu", argv=["true"], threads=1, ram_mib=1)
        spec = dict(schema="runq.workload.v1", id="native", tasks=[
            dict(id=k, variants=[v], restart="checkpoint", checkpoint_keep=2) for k in self.tasks
        ])
        self.journal = Journal(self.state, spec)
        self.task = dict(id="base", model="fixture", seed=1, batch_size=1, sequence_length=1,
                         stream_chunks=1, schedule_tokens=8)
        self.profile = dict(backend="cpu", runtime="fixture")
        self.device = SimpleNamespace(type="cpu")
        self.model = SimpleNamespace(state_dict=lambda: {}, to=lambda _: self.model)
        self.updates = []
        self.evals = 0

        def update(model, opt, x, y, state, dev, task, tokens, **kwargs):
            self.updates.append((tokens, y.numel()))
            return dict(state=None, loss=1.5, grad_norm=1.)

        def save(model, opt, state, stream, task, dev, tokens, steps, init):
            return dict(task_id="base", tokens=tokens, steps=steps, initialization=init,
                        state_sha256="verified", stream=stream.state_dict())

        def load(path, digest):
            blob = Path(path).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), digest)
            return json.loads(blob)

        self.load = load

        def evaluate(*_, tokens):
            self.evals += 1
            return dict(status="completed", split="selection", tokens=tokens, nll=1.25)

        self.backend = module("pilotlab.worker3", optimizer_for=lambda *_: None, train_update=update,
            checkpoint_payload=save, atomic_torch_save=lambda file, obj: file.write_text(json.dumps(obj)),
            _read_checkpoint=load, validate_checkpoint=lambda *_: None,
            restore_owners=lambda cp,m,o,store,task,dev: (None, Stream(store,task,cp["stream"])),
            evaluate=evaluate, synchronize=lambda *_: None, device_memory=lambda *_: {})
        data = module("pilotlab.data3", DocumentStore3=lambda _: SimpleNamespace(vocab_size=2))
        d = module("torch.distributed", is_initialized=lambda: False)
        mods = {"torch": module("torch", distributed=d), "torch.distributed": d,
                "pilotlab": module("pilotlab", worker3=self.backend, data3=data), "pilotlab.worker3": self.backend,
                "pilotlab.data3": data, "pilotlab.models3": module("pilotlab.models3", build_model=lambda *_:self.model),
                "pilotlab.worker": module("pilotlab.worker", StreamBatch=Stream, digest_tree=lambda _:"digest"),
                "benchmark_tide_data_parallel": module("benchmark_tide_data_parallel", ParallelTide=object)}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, mods))
        stack.enter_context(patch.object(worker, "resolve", return_value=(self.task,self.device,self.profile,"node",None)))
        stack.enter_context(patch.object(worker, "admit_restore", return_value=(self.task, "cpu")))
        self.frozen = SimpleNamespace(request=lambda *_:(self.task, None), directory=self.root)
        parent = self.root / "parent.pt"
        parent.write_text(json.dumps(dict(task_id="base", tokens=1, steps=1, initialization={},
                                         state_sha256="verified", stream={"cursor":1})))
        self.case = dict(kind="prefix", task="base", start=1, batch=2, target=6, ranks=1,
                         milestones=[6], eval_tokens=1, parent=dict(task_id="base", path=str(parent),
                         sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
        self.grant = dict(variant="cpu", start_fence=True, parts=[dict(node="one", labels={}, rank=0)])

    def claim(self, key, **kwargs):
        claim = self.journal.claim(self.journal.get(key), "one", self.grant, **kwargs)
        self.assertTrue(self.journal.start_group(claim))
        return self.journal.get(key)

    def invoke(self, claim, case=None):
        key = claim["task"]
        case = case or self.case
        area = self.journal.attempt(claim)
        out = area / "native"
        out.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(rank=0,digest="plan",case=key,generation=claim["generation"],
                               until=None,frozen=self.frozen)
        env = dict(TIDE_SITE_STATE=str(self.state),TIDE_SITE_RESULT=str(area/"result-r0.json"),
                   RUNQ_ATTEMPT_DIR=str(area),RUNQ_JOB_ID="1",RUNQ_RANK="0",RUNQ_WORLD_SIZE="1",
                   RUNQ_TASK=key,RUNQ_VARIANT="cpu",RUNQ_WORKLOAD=str(self.state),
                   RUNQ_CLI=str(CLI),RUNQ_GENERATION=str(claim["generation"]),
                   RUNQ_YIELD_REQUEST=str(area/"yield.json"),TIDE_SITE_ALLOW_YIELD="1",
                   RUNQ_RESUME_MANIFEST=(claim.get("checkpoint") or {}).get("manifest",""),
                   PYTHONDONTWRITEBYTECODE="1")
        with patch.dict(os.environ, env):
            site_metrics.restore_native(out, "plan", key)
            site_metrics.write(area/"application-r0.json",dict(task=key,generation=claim["generation"],
                world=1,variant="cpu",resume=env["RUNQ_RESUME_MANIFEST"]))
            worker.run(args,self.root,dict(tasks={"base":"frozen"}),case,out,deadline=float("inf"))
        return area

    def test_scientific_endpoints(self):
        declared = dict(result_fields=["tokens","selection"],
                        result_equals={"tokens":6,"selection.status":"completed"})
        value = {"tokens":6,"selection":{"status":"completed","nll":1.5}}
        self.assertEqual(accepted_fields(declared, value), value)
        for obj in (None, {}, dict(value, tokens=0), dict(value, selection={}),
                    dict(value, selection={"status":"stopped"}), dict(value, tokens=float("nan"))):
            with self.subTest(value=obj), self.assertRaises(ValueError):
                accepted_fields(declared,obj)
        for meta in ({}, {"result_kind":"science"}, {"result_kind":"execution","result_fields":["nll"]}):
            with self.assertRaises(ValueError):
                validate_contract(meta)
        self.assertEqual(accepted_fields({"result_kind":"execution"},None),{})

    def test_group_can_read_application_output_without_changing_external_links(self):
        area = self.root / "group"
        area.mkdir()
        area.chmod(0o2770)
        path = area/"result-r0.json"
        path.write_text("{}")
        path.chmod(0o600)
        publish_access(path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o660)
        outside = self.root/"outside"
        outside.write_text("{}")
        outside.chmod(0o600)
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaises(OSError):
            publish_access(path)
        path.unlink()
        os.link(outside,path)
        with self.assertRaises(ValueError):
            publish_access(path)
        self.assertEqual(outside.stat().st_mode & 0o777, 0o600)

    def test_export_checks_rank_zero_against_the_frozen_group(self):
        state = self.root/"group-claims"
        cfg = dict(id="wide",metadata={"result_kind":"execution"},
                   variants=[dict(id="cpu",backend="cpu",domain="test",nodes=2,
                                  threads=1,ram_mib=1,argv=["true"])])
        journal = Journal(state,dict(schema="runq.workload.v1",id="multi",tasks=[cfg]))
        claim = journal.claim(journal.get("wide"), "one", dict(variant="cpu",parts=[{"node":"one"},{"node":"two"}]))
        journal.start_group(claim)
        journal.transition(journal.get("wide"),"accepted")
        site_metrics.write(state/"site.json",dict(implementation="i",base="b",batch="multi",owners={"wide":"s"},site="s"))
        area = journal.attempt(claim)
        info = dict(generation=1,task="wide",variant="cpu",world=1,rank=0,rc=0,diagnostic=False,
                    phase="finished",implementation="i",source_sha256="hash",runq_commit="q",revision=1,elapsed=1.)
        site_metrics.write(area/"application-r0.json",info)
        with self.assertRaises(ValueError):
            export(state, self.root/"result")
        site_metrics.write(area/"application-r0.json",dict(info,world=2))
        with self.assertRaisesRegex(ValueError,"rank 1"):
            export(state, self.root/"result")
        site_metrics.write(area/"application-r1.json",dict(info,rank=1,world=2))
        self.assertEqual(export(state,self.root/"result")["tasks"],1)

    def resume_endpoint(self, break_at, selection_state):
        # A reusable small-batch prefix uses the source batch until its end.
        self.case["batch"] = 1
        self.task["stream_chunks"] = 2
        first = self.claim("prefix")
        area = self.journal.attempt(first)
        real_write = worker.write
        def stop(path, value):
            if path.name == break_at:
                raise InterruptedError("lost instance")
            real_write(path, value)
        with patch.object(worker,"write",side_effect=stop), self.assertRaises(InterruptedError):
            self.invoke(first)
        selected = latest_checkpoint(area, protect=True)
        self.assertEqual(selected["step"], 6)
        if selection_state == "missing":
            (area/"native/selection-6.json").unlink()
        elif selection_state == "changed":
            path = area/"native/selection-6.json"
            value = json.loads(path.read_bytes())
            value["selection"]["nll"] = 9.
            site_metrics.write(path,value)
        old = len(self.updates)
        self.journal.transition(first,"pending",checkpoint=selected)
        new = self.claim("prefix")
        resumed = self.invoke(new)
        self.assertEqual(len(self.updates),old)
        self.assertEqual(self.evals, 1 if selection_state == "intact" else 2)
        self.assertFalse((resumed/"checkpoints").exists())
        self.assertEqual(json.loads((resumed/"result-r0.json").read_bytes())["selection"]["nll"],1.25)
        prefix = json.loads((resumed/"native/prefix.json").read_bytes())["checkpoint"]
        self.assertEqual(self.load(prefix["path"],prefix["sha256"])["tokens"],6)
        self.assertTrue((resumed/"native/done-0.json").is_file())
        stats = trajectory(segments(resumed,self.state))
        self.assertEqual((stats["imported_prefix"],stats["optimizer_steps"]),({"steps":1,"tokens":1},5))
        self.assertEqual([(b["batch"],b["first"],b["last"]) for b in stats["batches"]],[(1,2,6)])
        self.assertEqual((sum(b["tokens"] for b in stats["nll"]),len(stats["selection"])),(5,1))
        self.journal.transition(new,"accepted")
        child = dict(self.case, kind="formal",prefix_case="prefix",start=6,target=8,milestones=[8])
        child.pop("parent")
        actual = self.invoke(self.claim("consumer"),child)
        self.assertEqual(json.loads((actual/"result-r0.json").read_bytes())["tokens"],8)
        self.assertEqual(self.updates[old:],[(6,1),(7,1)])
        mounted = self.root / "other-mount"
        shutil.move(self.state/"attempts", mounted)
        rebound = mounted / resumed.parent.name / resumed.name
        self.assertEqual(trajectory(segments(rebound, self.state, attempts=mounted)), stats)

    def test_loss_before_result_reuses_verified_selection(self):
        self.resume_endpoint("result-r0.json", "intact")

    def test_loss_before_done_repeats_missing_selection(self):
        self.resume_endpoint("done-0.json", "missing")

    def test_loss_before_done_repeats_changed_selection(self):
        self.resume_endpoint("done-0.json", "changed")

    def kill_owner(self, when):
        first = self.claim("prefix")
        pid = os.fork()
        if pid == 0:
            def kill():
                os.kill(os.getpid(), signal.SIGKILL)

            publish = site_metrics.publish_native
            def checkpoint(*args, **kwargs):
                if when == "before_group":
                    kill()
                value = publish(*args, **kwargs)
                if when == "after_group":
                    kill()
                return value

            try:
                with patch.object(site_metrics, "publish_native", side_effect=checkpoint):
                    self.invoke(first)
                if when == "before_accept":
                    kill()
            finally:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertTrue(os.WIFSIGNALED(status))
        self.assertEqual(os.WTERMSIG(status), signal.SIGKILL)
        area = self.journal.attempt(first)
        point = latest_checkpoint(area, protect=True)
        self.assertEqual(point is None, when == "before_group")
        self.assertEqual((area/"result-r0.json").exists(), when == "before_accept")
        self.journal.transition(first, "pending", checkpoint=point)
        new = self.claim("prefix")
        resumed = self.invoke(new)
        self.assertEqual(len(self.updates), 3 if point is None else 0)
        self.assertEqual(self.evals, 1 if point is None else 0)
        self.assertTrue((resumed/"native/prefix.json").is_file())
        self.assertEqual(json.loads((resumed/"result-r0.json").read_bytes())["selection"]["nll"],1.25)
        self.assertEqual(trajectory(segments(resumed,self.state))["optimizer_steps"],3)

    def test_hard_loss_before_complete_group(self):
        self.kill_owner("before_group")

    def test_hard_loss_after_complete_group(self):
        self.kill_owner("after_group")

    def test_hard_loss_between_result_and_acceptance(self):
        self.kill_owner("before_accept")

    def test_yield_at_a_complete_update_then_resume(self):
        opening = self.journal.transition(self.journal.get("wide"), "opening", owner="one", turn=1)
        borrower = self.claim("prefix", loan=dict(task="wide", turn=1, owner="one"))
        wide = self.journal.claim(opening, "one", self.grant, victims={"prefix":1})
        original = self.journal.attempt(borrower)
        site_metrics.write(original/"yield.json",dict(task="wide",generation=wide["generation"],owner="one",
                                                      borrower_generation=1))
        first = self.invoke(borrower)
        ack = json.loads((first/"yield-ack.json").read_bytes())
        ck = latest_checkpoint(first,protect=True)
        # Receipt paths are relative to the journal. Lookup is local to this mount.
        self.assertEqual((ack["manifest"], ck["step"]), (str(Path(ck["manifest"]).relative_to(self.state)), 3))
        self.assertFalse((first/"result-r0.json").exists())
        self.assertTrue(self.journal.transition(borrower,"pending",checkpoint=ck,loan=None))
        self.assertTrue(self.journal.start_group(self.journal.transition(wide,"claimed")))
        self.journal.transition(self.journal.get("wide"),"accepted")
        resumed = self.invoke(self.claim("prefix"))
        self.assertEqual(json.loads((resumed/"result-r0.json").read_bytes())["tokens"],6)
        self.assertEqual(self.updates,[(1,1),(2,2),(4,2)])
        stats = trajectory(segments(resumed,self.state))
        self.assertEqual([(b["batch"],b["first"],b["last"]) for b in stats["batches"]],[(1,2,2),(2,3,4)])
        self.assertEqual((stats["optimizer_steps"], sum(b["tokens"] for b in stats["nll"])),(3,5))


if __name__ == "__main__":
    unittest.main()
