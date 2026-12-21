"""Measure registered, masked FineWeb updates in an isolated allocated device group."""

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time
from collections import defaultdict

import torch

from pilotlab.models3 import build_model
from pilotlab.r4_campaign import task
from pilotlab.r4_train import training_step, recipe, model_source
from pilotlab.r4_train_data import Corpus
from pilotlab.r4_train_state import Workers
from pilotlab.r5_diagnostics import enable_attribution
from pilotlab.r5_execution import decode, configure

# Balanced across independent single-device jobs. Entries are model and per-rank row limits.
GROUPS = [
    {
        "A-d128-l6-f2-e0-k0": [4, 8, 16, 24],
        "A-d256-l6-f4-e8-k2": [4, 8, 16],
        "B-d128-l6-memory": [4, 8, 16],
        "B-d256-l3-lanes": [4, 8, 16],
        "G-moe-s3-growing": [4, 8, 16],
        "C-d128-adjacent-none-regional": [2, 4, 8, 16],
    },
    {
        "C-d128-xor-local-private": [2, 4, 8, 16],
        "C-d256-rewired-local-private": [1, 4, 8],
        "D-d128-exchange-stages": [2, 4, 8, 16],
        "H-d128-n16-fc": [2, 4, 8],
    },
    {
        "D-d128-multiscale-narrow": [2, 4, 8, 16],
        "D-d256-multiscale-local": [1, 4, 8],
        "F-multi-kv": [2, 4, 8],
        "F-exchange-adapters": [2, 4, 8],
    },
    {
        "E-d128-n8-none-timed": [1, 2, 4],
        "E-d128-n16-two-settle": [2, 4, 8],
        "F-lattice-receive": [2, 4, 8],
        "F-exchange-ffn": [2, 4, 8],
    },
    {
        "G-tree-s3-fixed": [1, 2, 4],
        "G-multi-s3-growing": [1, 2, 4],
        "H-d128-w256-kv": [1, 2, 4],
        "H-d256-w512-kv": [1, 2],
    },
    {"E-d128-n32-binary-timed": [1, 2, 4], "E-d256-n64-two-settle": [1, 2, 4]},
    {"E-d256-n64-binary-timed": [1]},
    {"E-d256-n32-bank-timed": [1, 2], "H-d256-n16-cover": [1, 2, 4]},
]


def trial(a, w, corpus, plan, name, rows, mode, tile):
    from tide.weighted_mean import set_reception_tile

    desc = task(plan, "exploration24", name)
    raw = desc["metadata"]["r4"]["case"]
    os.environ["RUNQ_TASK"] = raw["id"]
    c = recipe(raw, a.inputs)
    spec = c["model"]
    if mode == "registered":
        v = next(v for v in desc["variants"] if v["chips"] == w.world and v["memory_level"] == 0)
        p = decode(v["env"]["TIDE_EXECUTION"])
        rows, mode, tile = p["rows"], p["mode"], p["tile"]
    if mode != "default":
        spec = configure(spec, dict(mode=mode))
    set_reception_tile(tile or None)
    c.update(microbatch_rows=rows, timing_sample_steps=1)
    torch.manual_seed(c["seed"])
    model = build_model(spec, corpus.vocab).to(w.device)
    enable_attribution(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=c["lr"],
        foreach=False,
        eps=c["eps"],
        weight_decay=c["weight_decay"],
        betas=tuple(c["betas"]),
    )
    stream = corpus.stream("train", c["data_seed"], c["sequence_length"])
    timing = defaultdict(float)
    if w.device.type == "npu":
        torch.npu.reset_peak_memory_stats(w.device)
    times, losses, norms, counts = [], [], [], []
    for i in range(a.steps):
        w.synchronize()
        w.barrier()
        start = time.monotonic()
        result = training_step(
            model, optimizer, w, stream, c, i * c["update_tokens"], c["update_tokens"], timing
        )
        w.synchronize()
        elapsed = w.reduce(
            torch.tensor([time.monotonic() - start], device=w.device), torch.distributed.ReduceOp.MAX
        ).item()
        times.append(round(elapsed, 6))
        losses.append(result["nll"])
        norms.append(result["grad_norm"])
        counts.append(result["rows"])
    peak = {}
    if w.device.type == "npu":
        for key in ("allocated", "reserved"):
            value = getattr(torch.npu, "max_memory_" + key)(w.device) / 2**20
            peak[key] = round(
                w.reduce(torch.tensor([value], device=w.device), torch.distributed.ReduceOp.MAX).item()
            )
    return dict(
        name=name,
        world=w.world,
        micro=rows,
        mode=mode,
        tile=tile,
        seconds=times,
        loss=losses,
        norm=norms,
        effective=c["update_tokens"],
        rows=counts,
        peak_mib=peak,
        tokens_s=round(c["update_tokens"] / statistics.median(times[1:]), 3),
        first_rank_timing=dict(timing),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--group", type=int, choices=range(len(GROUPS)))
    cases.add_argument("--matrix", type=json.loads)
    cases.add_argument("--registered", nargs="+", help="use the first registered profile for this width")
    parser.add_argument("--device", default="npu")
    parser.add_argument("--steps", type=int, default=3)
    a = parser.parse_args()
    if a.steps < 2:
        parser.error("use one startup step and at least one measured step")
    a.out.mkdir(parents=True, exist_ok=True)
    rank = os.getenv("LOCAL_RANK", "0")
    os.environ.update(
        RUNQ_RANK=rank,
        RUNQ_WORLD_SIZE=os.getenv("WORLD_SIZE", "1"),
        RUNQ_ATTEMPT_DIR=str(a.out),
        RUNQ_GENERATION="1",
        RUNQ_VARIANT="bench",
        RUNQ_TASK="bench",
        RUNQ_THREADS="2",
        RUNQ_DEVICE=a.device + ":" + rank,
    )
    w = Workers()
    try:
        plan = json.loads((a.inputs / "research.json").read_bytes())
        corpus = Corpus(a.inputs / "data/fineweb")
        source = model_source()
        with (a.out / f"rank-{rank}.jsonl").open("x") as f:
            matrix = (
                {k: [[0, "registered", 0]] for k in a.registered}
                if a.registered
                else a.matrix or GROUPS[a.group]
            )
            for name, sizes in matrix.items():
                previous = None
                for item in sizes:
                    rows, mode, tile = (item, "default", 0) if isinstance(item, int) else item
                    if (
                        previous
                        and mode == previous["mode"]
                        and previous["peak_mib"].get("reserved", 0) * rows / previous["micro"] > 52500
                    ):
                        print("bounded", name, rows, flush=True)
                        continue
                    gc.collect()
                    if w.device.type == "npu":
                        torch.npu.empty_cache()
                    print("start", name, rows, mode, tile, flush=True)
                    r = trial(a, w, corpus, plan, name, rows, mode, tile)
                    r.update(
                        torch=torch.__version__,
                        source=source,
                        rank=w.rank,
                        device=torch.npu.get_device_name(w.device) if w.device.type == "npu" else "cpu",
                    )
                    print(json.dumps(r, allow_nan=False), file=f, flush=True)
                    print(name, w.world, r["micro"], r["mode"], r["tokens_s"], r["peak_mib"], flush=True)
                    previous = r
    finally:
        w.close()


if __name__ == "__main__":
    main()
