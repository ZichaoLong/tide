#!/usr/bin/env python3
"""Kill a frozen legacy two-rank CPU trainer, then resume on the candidate with the coordinator paused."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from threading import Event
import zipfile


def unpack(program, root):
    with zipfile.ZipFile(program) as bundle:
        identity = json.loads(bundle.read("site-release.json"))
        for name in identity["files"]:
            if name.endswith(".py") or name == "runq/runq":
                bundle.extract("payload/" + name, root)
    return root / "payload", identity


def verify(previous, candidate, root, *, tide=False):
    old, source = unpack(previous, root / "old")
    new, target = unpack(candidate, root / "new")
    assert all(target[k] == source[k] for k in ("batch", "implementation", "base"))
    os.environ.update(RUNQ_DISABLE_NPU="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                      RUNQ_HOME=str(root / "queue"), RUNQ_AUTHORITY_HOME=str(root / "host"),
                      RUNQ_COORDINATED="1", R4_TEST_RUNQ=str(new / "runq/runq"))
    (root / "queue").mkdir()
    sys.path[:0] = [str(new / "app"), str(new / "runq")]
    import pytest
    import torch
    from runqlib.work_authority import singleton
    from runqlib.work_checkpoint_mail import service
    from runqlib.work_ledger import Journal
    fixture = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tests/test_r4_train.py"))
    spec = (dict(family="tide", config=dict(d=64, memory="K", topology=dict(
                kind="multiscale", profile="compact-7", n=2, hubs=1, timing="timed", partition="singleton")))
            if tide else dict(family="transformer", d=16, heads=2, layers=1, ffn_width=24, window=8))
    case = fixture["small"](spec)
    with pytest.MonkeyPatch.context() as mp:
        station = fixture["Station"](root, dict(reference=case, train=case), mp)
        station.grant["parts"] = [dict(node="cpu", slots=[[0, 0], [1, 1]], labels={"checkpoint_local_slots":"1"})]
        mp.setenv("RUNQ_PARTICIPANTS", json.dumps(station.grant["parts"]))
        stop = Event()

        def run():
            reader = Journal(station.root)
            while not stop.wait(.03):
                service(reader)

        with singleton(station.root):
            with ThreadPoolExecutor(1) as pool:
                server = pool.submit(run)
                try:
                    ref = station.launch("reference", 2, release=old)
                    point = station.launch("train", 2, kill_after_save=True, release=old)
                finally:
                    stop.set()
                    server.result(timeout=5)
            assert point["step"] == 1
            result = station.launch("train", 2, release=new)
            assert result["steps"] == ref["steps"] and result["evaluation"] == ref["evaluation"]
            if target["revision"] >= 8:
                from r4_report import program_source

                assert result["resources"]["restored_model_source_sha256"] == program_source(source)
                assert result["resources"]["model_source_sha256"] == program_source(target)
            assert all("checkpoint_phases" in r["train_work"] for r in result["resources"]["ranks"])
            a, b = station.leader("train"), station.leader("reference")
            assert a["model"].keys() == b["model"].keys()
            for key, tensor in a["model"].items():
                assert torch.equal(tensor, b["model"][key])
            for key, state in a["optimizer"]["state"].items():
                for slot, value in state.items():
                    assert torch.equal(value, b["optimizer"]["state"][key][slot])
            print(json.dumps(dict(previous=source["revision"], candidate=target["revision"], ranks=2, model=spec["family"],
                                  resumed_from_step=point["step"], final_step=result["steps"],
                                  model_equal=True, optimizer_equal=True, evaluation_equal=True,
                                  resume_without_coordinator=True, local_slots=1)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--tide", action="store_true", help="use a small timed Tide model for the interrupted run")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        verify(args.previous, args.candidate, Path(work), tide=args.tide)
