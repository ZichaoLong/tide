"""Bounded optimizer, resume and device benchmark inside an allocated npu-job."""

import argparse
import json
import os
from pathlib import Path
import statistics
import time
import tempfile
import torch
from pilotlab.models3 import build_model
from pilotlab.r4_train_state import Workers
from tide.precision import precision_context


def cases():
    simple = dict(d=128, heads=4, layers=4, window=128, ffn_width=256)
    moe = dict(simple, family="moe", experts=8, top_k=2, group_size=4)
    yield "dense", dict(simple, family="transformer")
    yield "moe", moe
    for mode in ("home", "exchange", "neighbor", "hierarchy", "lanes", "memory"):
        yield mode, dict(moe, local=mode)
    for variant, top in (
        ("lattice", dict(kind="lattice", depth=2, n=16)),
        ("xor", dict(kind="lattice", depth=2, neighbor="xor", n=16)),
        ("stages", dict(kind="exchange", depth=1, rounds=2, n=8)),
        ("narrow", dict(kind="multiscale", profile="compact-5-dd4", hubs=2, n=8)),
        ("timed", dict(kind="multiscale", profile="compact-5-dd4", hubs=2, n=8, timing="timed", period=6)),
    ):
        cfg = dict(
            topology=top,
            d=128,
            budget=2,
            ffn_width=256,
            sharing="region_shared",
            memory="S" if top["kind"] == "lattice" else "X",
        )
        if variant in ("stages", "xor", "narrow"):
            cfg.update(residual="local" if variant == "xor" else variant, scoring="private")
        spec = dict(family="tide", config=cfg)
        if variant == "timed":
            spec["readout_policy"] = "timed_last_nonempty_tick_in_period_v1"
        yield variant, spec


def measure(name, spec, workers, micro, precision, args):
    device = workers.device
    torch.manual_seed(1128)
    model = build_model(spec, 8192).to(device)

    def optimizer():
        return torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)

    opt = optimizer()
    if device.type == "npu":
        torch.npu.reset_peak_memory_stats(device)
    tokens = torch.randint(
        0, 8192, (args.rows, args.length + 1), generator=torch.Generator().manual_seed(7)
    ).to(device)
    times, losses = [], []
    local = tokens[workers.rank :: workers.world]
    for step in range(args.steps):
        workers.synchronize()
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for part in local.split(micro):
            with precision_context(device, precision):
                out = model(part[:, :-1])
                nll = torch.nn.functional.cross_entropy(
                    out.logits.float().flatten(0, 1), part[:, 1:].reshape(-1)
                )
            (nll * len(part) / args.rows).backward()
            loss += nll.detach() * len(part) / args.rows
        workers.sync_gradients(list(model.parameters()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
        opt.step()
        workers.synchronize()
        times.append(
            workers.reduce(
                torch.tensor(time.monotonic() - tic, device=device), torch.distributed.ReduceOp.MAX
            ).item()
        )
        losses.append(workers.reduce(loss).item())
        if step == 0:
            with tempfile.TemporaryFile() as f:
                torch.save((model.state_dict(), opt.state_dict()), f)
                f.seek(0)
                data = torch.load(f, weights_only=True, map_location=device)
                model = build_model(spec, 8192).to(device)
                model.load_state_dict(data[0])
                opt = optimizer()
                opt.load_state_dict(data[1])
                del data
    with torch.no_grad():
        ev = model(local[:1, :8], record_work=True)
        if not ev.work["activity"]["qualified"] or not torch.isfinite(ev.logits).all():
            raise ValueError("device eval failed")
    return dict(
        name=name,
        spec=spec,
        losses=losses,
        seconds=times,
        tokens_s=args.rows * args.length / statistics.median(times[1:]),
        rank=workers.rank,
        ranks=workers.world,
        micro=micro,
        precision=precision,
        reserved_MiB=torch.npu.max_memory_reserved(device) / 2**20 if device.type == "npu" else None,
    )


def field(name, spec, workers, inputs):
    from pilotlab.r4_campaign import task
    from pilotlab.r4_train import training_step, evaluate, recipe
    from pilotlab.r4_train_data import Corpus
    from pilotlab.r5_diagnostics import probe, enable_attribution
    from pilotlab.r4_train_work import io_counters

    plan = json.loads((inputs / "research.json").read_bytes())
    raw = task(plan, "exploration24", name)["metadata"]["r4"]["case"]
    os.environ["RUNQ_TASK"] = raw["id"]
    c = recipe(raw, inputs)
    corpus = Corpus(inputs / "data/fineweb")
    torch.manual_seed(c["seed"])
    model = build_model(spec, corpus.vocab).to(workers.device)
    enable_attribution(model)
    if workers.device.type == "npu":
        torch.npu.reset_peak_memory_stats(workers.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], foreach=False)
    timing = dict.fromkeys(
        (
            "physical_input_slots",
            "token_table_bytes_requested",
            "sampled_steps",
            "input_seconds",
            "forward_loss_seconds",
            "backward_seconds",
            "gradient_sync_seconds",
            "clip_status_optimizer_seconds",
            "gradient_allreduce_operand_bytes",
            "gradient_allreduce_calls",
        ),
        0,
    )
    timing["process_io_start"] = io_counters()
    stream = corpus.stream("train", c["data_seed"], c["sequence_length"])
    start = time.monotonic()
    report = training_step(model, optimizer, workers, stream, c, 0, c["update_tokens"], timing)
    seconds = time.monotonic() - start
    ev, a, work, ranks = evaluate(model, workers, corpus, dict(c, evaluation_tokens=512), timing)
    if spec["family"] == "tide":
        report["intervention"] = probe(
            model, corpus.stream("selection", c["eval_seed"], c["sequence_length"]), workers.device
        )
    workers.barrier()
    return dict(
        name=name,
        rank=workers.rank,
        ranks=workers.world,
        step=report,
        step_seconds=seconds,
        update=c["update_tokens"],
        eval_nll=ev["nll"],
        activity=a["by_category"],
        gradient=timing["gradient_before_clip"],
        hbm=ranks[workers.rank]["hbm"],
        micro=c["microbatch_rows"],
        precision=c["precision"],
        torch=torch.__version__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "npu"), default="npu")
    p.add_argument("--names", nargs="*")
    p.add_argument("--field", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--matrix", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rank = os.environ.get("LOCAL_RANK", "0")
    os.environ.update(
        RUNQ_RANK=rank,
        RUNQ_WORLD_SIZE=os.environ.get("WORLD_SIZE", "1"),
        RUNQ_ATTEMPT_DIR=str(a.out),
        RUNQ_GENERATION="1",
        RUNQ_VARIANT="trial",
        RUNQ_TASK="device",
        RUNQ_THREADS="2",
        RUNQ_DEVICE=("npu:" + rank if a.device == "npu" else "cpu"),
    )
    workers = Workers()
    print(
        "stack", torch.__version__, workers.device, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), flush=True
    )
    try:
        if a.field:
            a.models = a.field / "models.json"
        choices = dict(cases()) if not a.models else json.loads(a.models.read_bytes())
        if a.names and set(a.names) - choices.keys():
            raise ValueError("unregistered benchmark name")
        for name, spec in choices.items():
            if a.names and name not in a.names:
                continue
            if a.field:
                row = field(name, spec, workers, a.field)
                print(name, row["step_seconds"], row["hbm"], flush=True)
                with (a.out / f"rank-{rank}.jsonl").open("a") as out:
                    print(json.dumps(row, allow_nan=False), file=out)
                continue
            for micro, prec in (
                [(1, "fp32"), (2, "fp32"), (4, "fp32"), (2, "bf16")] if a.matrix else [(1, "fp32")]
            ):
                if micro * workers.world > a.rows:
                    continue
                row = measure(name, spec, workers, micro, prec, a)
                row.update(rows=a.rows, length=a.length, torch=torch.__version__)
                print(name, micro, prec, round(row["tokens_s"], 2), row["reserved_MiB"], flush=True)
                with (a.out / f"rank-{rank}.jsonl").open("a") as out:
                    print(json.dumps(row, allow_nan=False), file=out)
    finally:
        workers.close()
