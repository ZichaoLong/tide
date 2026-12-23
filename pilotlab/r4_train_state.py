"""Rank ownership, synchronized gradients and accepted checkpoint ancestry for R4."""
from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

from .io import sha256
from .r4_campaign import digest


def read(path):
    return json.loads(Path(path).read_bytes())


def journal(task):
    from runqlib.work_ledger import Journal
    return Journal.for_rank(os.environ["RUNQ_WORKLOAD"], task)


class Workers:
    def __init__(self):
        self.rank = int(os.environ["RUNQ_RANK"])
        self.world = int(os.environ["RUNQ_WORLD_SIZE"])
        self.area = Path(os.environ["RUNQ_ATTEMPT_DIR"]).resolve()
        self.generation = int(os.environ["RUNQ_GENERATION"])
        self.variant = os.environ["RUNQ_VARIANT"]
        self.collective_calls = self.collective_bytes = 0
        self.task = os.environ["RUNQ_TASK"]
        tag = os.environ["RUNQ_DEVICE"]
        if tag.startswith("npu"):
            import torch_npu  # noqa: F401
        self.device = torch.device(tag)
        if self.device.type not in ("cpu", "npu", "cuda"):
            raise ValueError(f"unsupported explicit device {tag}")
        if self.device.type != "cpu":
            getattr(torch, self.device.type).set_device(self.device)
        torch.set_num_threads(int(os.environ.get("RUNQ_THREADS", "1")))
        if self.world > 1:
            backend = {"cpu": "gloo", "npu": "hccl", "cuda": "nccl"}[self.device.type]
            store = self.area / "r4-rendezvous"
            if os.environ.get("RUNQ_COORDINATED") == "1" and len(json.loads(os.environ["RUNQ_PARTICIPANTS"])) == 1:
                # The ranks of this placement share the node. FileStore takes file locks.
                store = Path(os.environ["RUNQ_HOME"]) / f"rendezvous-{self.area.parent.name}-{self.generation}"
            dist.init_process_group(backend, init_method=store.as_uri(),
                                    rank=self.rank, world_size=self.world, timeout=timedelta(minutes=20))

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def reduce(self, tensor, op=dist.ReduceOp.SUM):
        if self.world > 1:
            dist.all_reduce(tensor, op=op)
            self.collective_calls += 1
            self.collective_bytes += tensor.numel() * tensor.element_size()
        return tensor

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()

    def synchronize(self):
        if self.device.type != "cpu":
            getattr(torch, self.device.type).synchronize(self.device)

    def sync_gradients(self, parameters):
        """Sum token-normalized contributions. A root unused everywhere retains grad=None."""
        if self.world == 1:
            return
        used = self.reduce(torch.tensor([p.grad is not None for p in parameters],
                                        dtype=torch.int32, device=self.device)).cpu().tolist()
        bucket, count = [], 0

        def finish():
            buf = torch.cat([p.grad.flatten() if p.grad is not None else p.new_zeros(p.numel()) for p in bucket])
            self.reduce(buf)
            for p, values in zip(bucket, buf.split([p.numel() for p in bucket])):
                if p.grad is None:
                    p.grad = values.reshape_as(p).clone()
                else:
                    p.grad.copy_(values.reshape_as(p))

        for p, participating in zip(parameters, used):
            if participating:
                bucket.append(p)
                count += p.numel()
                if count >= 4 * 1024**2:
                    finish()
                    bucket, count = [], 0
        if bucket:
            finish()

    def yield_requested(self):
        if os.environ.get("TIDE_SITE_ALLOW_YIELD") != "1":
            return False
        if self.rank != 0 or not Path(os.environ["RUNQ_YIELD_REQUEST"]).is_file():
            return False
        if os.environ.get("RUNQ_COORDINATED") != "1":
            return True
        from runqlib.work_ledger import yield_requested
        return yield_requested(journal(self.task), self.task, self.generation, self.area)

    def checkpoint(self, payload, step, metrics, yield_requested):
        from site_metrics import native_directory, share_native

        self.checkpoint_phases = None
        metrics.save(step)
        if os.environ.get("RUNQ_COORDINATED") == "1":
            from runqlib.work_checkpoint_mail import save
            j = journal(self.task)
            claim = j.get(self.task)
            if (claim["generation"] != self.generation or claim["variant"] != self.variant
                    or j.attempt(claim).resolve() != self.area or not j.same_claim(claim)):
                raise ValueError("checkpoint belongs to a fenced attempt")
            # A single instance owns this generation. Multiple instances still use
            # the mount writer. The pinned training release selects one protocol for all ranks.
            mode = "group" if len(claim["parts"]) == 1 else "coordinator"
            limit = claim["parts"][0].get("labels", {}).get("checkpoint_local_slots")
            history = bool(mode == "group" and getattr(self, "history_enabled", False)
                           and not claim.get("inspection"))
            if history and self.rank == 0 and not hasattr(self, "_successor"):
                # Only a successfully loaded source matching the actual grant
                # may authorize retirement, including after a mount alias change.
                origin = claim.get("checkpoint")
                from runqlib.work_history import opt_in, SuccessorCheck
                try:
                    if self.history_source != ((j.path / origin["manifest"]).resolve() if origin else None):
                        raise ValueError("loaded checkpoint differs from the authorized recovery source")
                    opt_in(j, claim)
                    self._successor = SuccessorCheck()
                except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                    print(f"checkpoint history registration deferred: {error}", flush=True)
            response = save(j, claim, self.rank, self.world, step, writer=lambda out: torch.save(payload, out),
                            pin=False, yield_back=yield_requested, mode=mode,
                            **({"history": True} if history else {}),
                            local_slots=int(limit) if limit and mode == "group" else None)
        else:
            path = self.area / "staging"
            native_directory(path)
            with tempfile.NamedTemporaryFile(dir=path, prefix=f"r{self.rank}-", suffix=".pt", delete=False) as f:
                tmp = Path(f.name)
            try:
                torch.save(payload, tmp)
                share_native(tmp)
                cli = [os.environ["RUNQ_CLI"], "--json", "checkpoint", str(tmp), "--step", str(step)]
                response = read_response(cli + (["--yield"] if yield_requested else []))
            finally:
                tmp.unlink(missing_ok=True)
        # Only the final publisher can acknowledge a still-live loan. Every
        # rank observes that decision before another collective or termination.
        syncing = time.monotonic()
        decision = torch.tensor([int(response.get("yielded", False))], device=self.device, dtype=torch.int32)
        yielded = bool(self.reduce(decision).item())
        if os.environ.get("RUNQ_COORDINATED") == "1":
            # Other clients may observe the final rank acknowledgement before this directory entry.
            manifest = self.area / "checkpoints" / str(step) / "complete.json"
            deadline = time.monotonic() + j.config["admission_seconds"]
            while not manifest.is_file():
                if time.monotonic() >= deadline or (self.area / "abort.json").exists():
                    raise RuntimeError(f"checkpoint manifest not visible after complete group at step {step}")
                time.sleep(.15)
            if "timing" in response:
                self.checkpoint_phases = dict(response["timing"], sync=time.monotonic() - syncing)
            if self.rank == 0 and "retained_steps" in response:
                # The publisher already knows which groups survived pruning.
                # This observation must never participate in a recovery contract.
                from runqlib.work_checkpoint_group import CheckpointUsage
                if not hasattr(self, "_usage"):
                    self._usage = CheckpointUsage()
                metrics.retained = self._usage.observe(response)
                if history and hasattr(self, "_successor"):
                    self._successor.submit(j, claim, step)
        return yielded

    def restore_group(self, case):
        own = os.environ.get("RUNQ_RESUME_MANIFEST")
        if own:
            supplied = Path(own)
            if (supplied.name != "complete.json" or supplied.parent.parent.name != "checkpoints"
                    or not supplied.parent.name.isdecimal() or not supplied.parents[2].name.isdecimal()
                    or supplied.parents[3].name != self.area.parent.name
                    or int(supplied.parents[2].name) >= self.generation):
                raise ValueError("resume manifest belongs to a different task or generation")
            return self.area.parent.joinpath(*supplied.parts[-4:]), self.task, "resume"
        parent = case.get("parent_task")
        if parent:
            owner = journal(parent)
            accepted = owner.get(parent)
            if accepted["state"] != "accepted":
                raise ValueError("required parent task has no accepted generation")
            area = owner.attempt(accepted)
            result = read(area / "result-r0.json")
            if result["tokens"] != case["start_tokens"] or result["checkpoint"]["generation"] != accepted["generation"]:
                raise ValueError("accepted parent checkpoint does not match the requested token boundary")
            manifest = area / "checkpoints" / str(result["steps"]) / "complete.json"
            if sha256(manifest) != result["checkpoint"]["manifest_sha256"]:
                raise ValueError("accepted parent checkpoint manifest changed")
            return manifest, parent, "parent"
        if case["start_tokens"]:
            raise ValueError("nonzero start_tokens requires an accepted parent or a task resume")
        return None, None, "fresh"


def read_response(command):
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    return json.loads(output.stdout)


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                accelerator=getattr(torch, device.type).get_rng_state(device) if device.type != "cpu" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type != "cpu" and state["accelerator"] is not None:
        getattr(torch, device.type).set_rng_state(state["accelerator"], device)


def compatible_contract(saved, expected):
    if saved == expected:
        return True
    if "recipe" in expected:
        # Only R5 includes the full training recipe in its checkpoint contract.
        from .r5_sources import can_restore
        return (can_restore(saved.get("source"), expected["source"])
                and saved == dict(expected, source=saved.get("source")))
    # The field bundle puts the standalone analysis script at app/r4_report.py.
    if (Path(__file__).resolve().parents[1] / "r4_report.py").is_file():
        from r4_report import LEGACY_SOURCE, TILED_SOURCE
    else:
        from scripts.r4_report import LEGACY_SOURCE, TILED_SOURCE
    return expected["source"] == TILED_SOURCE and saved == dict(expected, source=LEGACY_SOURCE)


def load_group(manifest, task, workers, contract, case_sha, mode):
    group = read(manifest)
    ranks = group["ranks"]
    if (len(ranks) != group["world"] or not ranks or group["step"] != int(manifest.parent.name)
            or group["generation"] != int(manifest.parents[2].name)):
        raise ValueError("incomplete or misaddressed runq checkpoint group")
    for i, part in enumerate(ranks):
        if (part["rank"] != i or any(part[k] != group[k] for k in ("world", "variant", "generation", "step"))
                or not isinstance(part["sha256"], str) or len(part["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in part["sha256"])):
            raise ValueError("inconsistent rank receipt in checkpoint group")

    def decode(i):
        part = ranks[i]
        path = manifest.parent / part["sha256"]
        if path.stat().st_size != part["bytes"] or sha256(path) != part["sha256"]:
            raise ValueError("checkpoint shard failed its content hash")
        cp = torch.load(path, map_location="cpu", weights_only=False)
        if (cp["schema"] != "r4-training-shard-v1" or cp["task"] != task or cp["rank"] != i
                or not compatible_contract(cp["contract"], contract) or cp["progress"]["steps"] != group["step"]
                or cp["world"] != group["world"] or cp["generation"] != group["generation"]
                or (mode == "resume" and cp["case_sha256"] != case_sha)):
            raise ValueError("checkpoint does not match the frozen model, data, step or task")
        return cp

    leader = decode(0)
    shard = decode(workers.rank) if 0 < workers.rank < len(ranks) else leader
    if (shard["case_sha256"] != leader["case_sha256"] or shard["progress"] != leader["progress"]
            or shard["backend"] != leader["backend"] or shard["contract"] != leader["contract"]):
        raise ValueError("replicas disagree on checkpoint trajectory")
    return leader, shard, dict(kind=mode, task=task, generation=group["generation"], world=group["world"],
                               step=group["step"], manifest_sha256=sha256(manifest))
