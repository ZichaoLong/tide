"""Compare two independent single-chip workers with one two-chip Tide update.

Launch each mode with two local torch.distributed.run ranks, in order, against
the same frozen pilotlab, foundation, task, and corpus. Independent mode saves
the first update's reference on host for the cooperative mode's untimed check.
"""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from pilotlab.data3 import DocumentStore3
from pilotlab.models import LMOutput, detach_state
from pilotlab.models3 import build_model
from pilotlab.worker import StreamBatch, digest_tree
from pilotlab.worker3 import device_memory, initialize, optimizer_for, train_update


class TideLogits(nn.Module):
    """Only logits feed backward. Each rank retains its own detached history."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs, state, record_work=False):
        output = self.model(inputs, state, record_work=record_work)
        if getattr(output, "auxiliary_loss", None) is not None:
            raise ValueError("this benchmark covers the Tide language objective only")
        self.history = detach_state(output.state)
        self.work = output.work if record_work else None
        return output.logits


class ParallelTide(nn.Module):
    def __init__(self, model, device):
        super().__init__()
        self.ddp = DistributedDataParallel(
            TideLogits(model), device_ids=[device.index],
            broadcast_buffers=False, find_unused_parameters=True,
        )

    def forward(self, inputs, state, record_work=False):
        logits = self.ddp(inputs, state, record_work)
        return LMOutput(logits, self.ddp.module.history, self.ddp.module.work)


def compare_tensors(reference, observed):
    if reference.keys() != observed.keys():
        raise ValueError("reference and observed tensor names differ")
    squared_error = reference_squared = maximum = 0.0
    for name, expected in reference.items():
        actual = observed[name]
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise ValueError(f"tensor structure differs for {name}")
        diff = actual.double() - expected.double()
        if not diff.isfinite().all():
            raise ValueError(f"nonfinite comparison for {name}")
        squared_error += float(diff.square().sum())
        reference_squared += float(expected.double().square().sum())
        if diff.numel():
            maximum = max(maximum, float(diff.abs().max()))
    return {"max_abs": maximum, "relative_l2": (squared_error / reference_squared) ** 0.5
            if reference_squared else None, "tensor_count": len(reference)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("independent", "cooperative"))
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args()
    task = json.loads(args.task.read_text())
    rank = int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"]) != 2 or task["batch_size"] != 2 or
            task["model"]["family"] != "tide" or args.warmup < 1 or args.steps < 1):
        p.error("requires two local ranks, a batch-two Tide task, warmup and measured steps")
    cooperative = args.mode == "cooperative"
    reference_path = args.output / "first-update.pt"
    path = args.output / f"{args.mode}-{rank}.json"
    if not args.output.is_dir() or path.exists():
        p.error("provide an existing output directory without results for this mode")
    if cooperative and not all((args.output / f"independent-{i}.json").is_file() for i in range(2)):
        p.error("complete both independent measurements before the cooperative run")
    if not cooperative and reference_path.exists():
        p.error("use a fresh directory for the independent reference")
    device = initialize(f"npu:{rank}", task)
    backend = "hccl" if cooperative else "gloo"
    dist.init_process_group(backend, timeout=timedelta(seconds=180))
    store = DocumentStore3(args.data)
    stream = StreamBatch(store, task)
    model = build_model(task["model"], store.vocab_size, task["init_recipe"]).to(device)
    training = ParallelTide(model, device) if cooperative else model
    optimizer = optimizer_for(model, task)
    initial = {name: param.detach().cpu() for name, param in model.named_parameters()}
    record = {"mode": args.mode, "rank": rank, "backend": backend,
              "physical_visibility": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
              "initial_parameters_sha256": digest_tree(initial), "steps": []}
    state = None
    inputs_used = []
    logits = []
    capture = model.register_forward_hook(lambda m, args, output: logits.append(output.logits.detach()))
    torch.npu.reset_peak_memory_stats(device)
    for index in range(args.warmup + args.steps):
        if index == args.warmup:
            dist.barrier()
            torch.npu.synchronize(device)
            window_start = time.monotonic()
        start = time.monotonic()
        inputs, targets, reset = stream.next()
        global_count = targets.numel()
        if cooperative:
            inputs, targets = inputs[rank:rank + 1], targets[rank:rank + 1]
        # The frozen worker adds the local target count to derive its LR.
        global_after = (index + 1) * global_count
        update = train_update(training, optimizer, inputs, targets, None if reset else state,
                              device, task, global_after - targets.numel())
        torch.npu.synchronize(device)
        end = time.monotonic()
        state = update["state"]
        inputs_used.append((inputs, targets))
        record["steps"].append({
            "step": index + 1, "measured": index >= args.warmup, "reset": reset,
            "position": state.position, "loss": update["loss"], "preclip_norm": update["grad_norm"],
            "lr": update["lr"], "seconds": end - start, "local_tokens": targets.numel(),
        })
        print(args.mode, rank, index + 1, round(end - start, 3), flush=True)
        if index == 0:
            capture.remove()
            first_logits = logits.pop().cpu()
            if rank == 0:
                gradients = {name: param.grad.detach().cpu() for name, param in model.named_parameters()
                             if param.grad is not None}
                change = {name: param.detach().cpu() - initial[name] for name, param in model.named_parameters()}
            if cooperative:
                ref = torch.load(reference_path, weights_only=True, mmap=True)
                record["first_logits"] = compare_tensors({"row": ref["logits"][rank:rank + 1]},
                                                         {"row": first_logits})
                if rank == 0:
                    record["first_clipped_gradient"] = compare_tensors(ref["gradient"], gradients)
                    record["first_parameter_update"] = compare_tensors(ref["update"], change)
                del ref
            elif rank == 0:
                with reference_path.open("xb") as stream_file:
                    torch.save({"gradient": gradients, "update": change, "logits": first_logits}, stream_file)
            if rank == 0:
                del gradients, change
            del first_logits, initial
    record.update(window_start=window_start, window_end=end, memory=device_memory(device),
                  final_parameters_sha256=digest_tree(dict(model.named_parameters())),
                  input_stream_sha256=digest_tree(inputs_used))
    if not cooperative:
        record["row_stream_sha256"] = [digest_tree([(x[i:i+1], y[i:i+1]) for x, y in inputs_used])
                                       for i in range(2)]
    with path.open("x") as out:
        json.dump(record, out, allow_nan=False, indent=2)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
