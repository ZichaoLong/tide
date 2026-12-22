"""Train or evaluate one R4 case inside an awarded runq rank group."""
from __future__ import annotations

import argparse
import hashlib
from contextlib import nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import time

import numpy as np

from .io import sha256


def load_case(name, inputs):
    from .r4_train_state import journal, read
    if name == "@task":
        task = os.environ["RUNQ_TASK"]
        return journal(task).config["tasks"][task]["metadata"]["r4"]["case"]
    path = Path(name)
    if not path.is_file():
        path = inputs / path
    return read(path)


def recipe(raw, inputs):
    from .r4_train_state import read
    c = dict(start_tokens=0, microbatch_rows=1, checkpoint_steps=32, weight_decay=.01, aux_weight=.01,
             betas=[.9, .999], eps=1e-8, grad_clip=1., lr_schedule="constant", min_lr_ratio=.1,
             warmup_tokens=0, precision="fp32", data_seed=611, eval_seed=227, activity_tokens=1024,
             timing_sample_steps=2)
    c.update(raw)
    # The same task computes the same interval on every rank. Stagger unrelated EFS writers.
    offset = int.from_bytes(hashlib.sha256(c.get('id', c['model_id']).encode()).digest()[:2], 'big') % 301
    c.setdefault('checkpoint_interval_seconds', 900 + offset)
    if type(c['checkpoint_interval_seconds']) not in (int, float) or not math.isfinite(c['checkpoint_interval_seconds']) or c['checkpoint_interval_seconds'] <= 0:
        raise ValueError('checkpoint_interval_seconds must be finite and positive')
    if type(c["timing_sample_steps"]) is not int or c["timing_sample_steps"] < 0:
        raise ValueError("timing_sample_steps must be a nonnegative integer")
    for k in ("seed", "data_seed", "eval_seed", "start_tokens", "target_tokens", "warmup_tokens", "update_tokens",
              "sequence_length", "evaluation_tokens", "microbatch_rows", "checkpoint_steps", "activity_tokens"):
        if type(c.get(k)) is not int or c[k] < (0 if k in ("start_tokens", "target_tokens", "warmup_tokens", "seed",
                                                          "data_seed", "eval_seed") else 1):
            raise ValueError(f"invalid integer in training case: {k}")
    if (c["start_tokens"] > c["target_tokens"] or c["evaluation_split"] not in ("selection", "confirmation")
            or c["lr_schedule"] not in ("constant", "cosine") or c["precision"] not in ("fp32", "bf16")
            or not c.get("model_id") or not c.get("corpus") or Path(c["corpus"]).name != c["corpus"]
            or c["corpus"] in (".", "..") or ("id" in c and c["id"] != os.environ["RUNQ_TASK"])):
        raise ValueError("invalid frozen training recipe, data split or task identity")
    if c.get("mode", "eval" if c["evaluation_split"] == "confirmation" else "train") not in ("train", "eval"):
        raise ValueError("unknown training or evaluation mode")
    if (c.get("mode") == "eval" or c["evaluation_split"] == "confirmation") and not (
            c.get("parent_task") and c["start_tokens"] == c["target_tokens"]):
        raise ValueError("evaluation-only cases must read the accepted parent at its frozen endpoint")
    for k in ("lr", "eps", "grad_clip", "weight_decay", "aux_weight", "min_lr_ratio"):
        if not math.isfinite(c[k]) or c[k] < 0:
            raise ValueError("invalid optimizer scalar " + k)
    if (min(c["lr"], c["eps"], c["grad_clip"]) <= 0 or len(c["betas"]) != 2 or
            not all(0 <= b < 1 for b in c["betas"]) or c["min_lr_ratio"] > 1):
        raise ValueError("invalid optimizer constants")
    if c["lr_schedule"] == "cosine" and not c["warmup_tokens"] < c["schedule_tokens"] >= c["target_tokens"]:
        raise ValueError("cosine schedule must cover the frozen token interval")
    model = c.get("model")
    if model is None:
        model = read(inputs / "models.json")[c["model_id"]]
    model = dict(model)
    if model["family"] == "moe":
        top1 = model.get("top_k", 2) == 1
        gate = model.setdefault("router_gate", "full-softmax-selected" if top1 else "selected-softmax")
        if top1 and gate == "selected-softmax":
            raise ValueError("new top-1 needs full-softmax-selected; use legacy-selected-softmax for an old control")
        if not top1 and gate == "legacy-selected-softmax":
            raise ValueError("legacy-selected-softmax is reserved for the legacy top-1 baseline")
    c["model"] = model
    return c


def lr_at(case, after):
    warm = case["warmup_tokens"]
    if warm and after <= warm:
        return case["lr"] * after / warm
    if case["lr_schedule"] == "constant":
        return case["lr"]
    frac = (after - warm) / (case["schedule_tokens"] - warm)
    floor = case["min_lr_ratio"]
    return case["lr"] * (floor + (1 - floor) * .5 * (1 + math.cos(math.pi * frac)))


def model_source():
    from .r4_train_state import digest
    here = Path(__file__).parent
    paths = {f"pilotlab/{p}": sha256(here / p) for p in ("models.py", "models3.py")}
    if (here / "local_moe.py").is_file():
        paths["pilotlab/local_moe.py"] = sha256(here / "local_moe.py")
    source = importlib.util.find_spec("tide")
    if source is None or not source.submodule_search_locations:
        raise ImportError("R4 requires its frozen Tide model source")
    base = Path(next(iter(source.submodule_search_locations)))
    paths.update({"tide/" + p.relative_to(base).as_posix(): sha256(p) for p in sorted(base.rglob("*.py"))})
    return digest(paths)


def execution_model(spec):
    """Recompute only the large timed reception. Keep the frozen scientific spec intact."""
    config = spec.get("config", {})
    topology = config.get("topology", {})
    if (spec["family"] == "tide" and config.get("aggregation") == "source_residual"
            and config.get("d") == 256 and topology.get("n") == 64 and topology.get("timing") == "timed"):
        return dict(spec, config=dict(config, checkpoint_reception=True))
    return spec


def minibatches(rows, workers, size):
    assigned = rows[workers.rank::workers.world]
    for start in range(0, len(assigned), size):
        yield assigned[start:start + size]


def _accumulate(model, workers, stream, rows, c, count, timing, tick, stamp, measured, divisor):
    import torch
    from torch.nn import functional as F
    from tide.precision import precision_context
    running = torch.zeros((), device=workers.device)
    local_count = 0
    for chunk in minibatches(rows, workers, c["microbatch_rows"]):
        timing["phase"] = "input"
        x, y = stream.tensors(chunk, workers.device)
        timing["physical_input_slots"] += x.numel()
        timing["token_table_bytes_requested"] += sum(r.stop + r.stop - r.first for r in chunk) * stream.tokens.dtype.itemsize
        if measured:
            start = stamp()
            timing["input_seconds"] += start - tick
        n = sum(r.stop - r.first for r in chunk)
        local_count += n
        timing["phase"] = "forward"
        with precision_context(workers.device, c["precision"]):
            output = model(x, target_mask=(y != -100))
            ce = F.cross_entropy(output.logits.float().flatten(0, 1), y.flatten(), reduction="sum", ignore_index=-100)
            aux = getattr(output, "auxiliary_loss", None)
            objective = ce if aux is None else ce + (n * c["aux_weight"]) * aux
        if measured:
            backward = stamp()
            timing["forward_loss_seconds"] += backward - start
        timing["phase"] = "backward"
        (objective / (count * divisor)).backward()
        if measured:
            tick = stamp()
            timing["backward_seconds"] += tick - backward
        running += ce.detach()
        del output, objective, ce, aux
    return running, local_count, tick


def _any_rank(workers, failed):
    import torch
    if workers.world == 1:
        return bool(failed)
    return bool(workers.reduce(torch.tensor([int(failed)], device=workers.device, dtype=torch.int32)).item())


def _guarded_backward(model, optimizer, workers, stream, rows, c, count, timing, tick, stamp, measured):
    """No collectives in the local accumulation. All ranks retry before gradient sync."""
    from tide.scaled_arithmetic import GradientRangeError
    from .r4_train_state import rng_state, restore_rng

    guarded = c.get("study") == "R5" and model.family == "tide"
    divisors = (1, 8, 16) if guarded else (1,)
    if guarded:
        state = rng_state(workers.device)
        counters = getattr(model.core, "_pool_counts", None)
        saved = vars(counters).copy() if counters is not None else {}
    for divisor in divisors:
        optimizer.zero_grad(set_to_none=True)
        failed = False
        try:
            result = _accumulate(model, workers, stream, rows, c, count, timing, tick, stamp, measured, divisor)
        except GradientRangeError:
            if not guarded or timing.get("phase") != "backward":
                raise
            failed = True
        if not guarded or not _any_rank(workers, failed):
            return (*result, divisor)
        optimizer.zero_grad(set_to_none=True)
        if not failed:
            del result
        restore_rng(state, workers.device)
        if counters is not None:
            vars(counters).update(saved)
        if divisor == divisors[-1]:
            raise GradientRangeError("backward range exhausted at divisor 16")
        timing["range_retries"] = timing.get("range_retries", 0) + 1
        if measured:
            tick = stamp()


def training_step(model, optimizer, workers, stream, c, cursor, count, timing, batch_stats=None):
    import torch
    model.train()
    def stamp():
        workers.synchronize()
        return time.monotonic()
    measured = timing["sampled_steps"] < c["timing_sample_steps"]
    tick = stamp() if measured else None
    lr = lr_at(c, cursor + count)
    for group in optimizer.param_groups:
        group["lr"] = lr
    rows = list(stream.windows(cursor, count))
    running, local_count, tick, divisor = _guarded_backward(
        model, optimizer, workers, stream, rows, c, count, timing, tick, stamp, measured)
    timing["phase"] = "gradient_sync"
    params = list(model.parameters())
    calls = workers.collective_calls
    bytes_before = workers.collective_bytes
    if measured:
        start = stamp()
    workers.sync_gradients(params)
    if divisor != 1:
        with torch.no_grad():
            for param in params:
                if param.grad is not None:
                    param.grad.mul_(divisor)
        timing["last_range_divisor"] = divisor
    timing["phase"] = "optimizer"
    timing["gradient_allreduce_calls"] += workers.collective_calls - calls
    timing["gradient_allreduce_operand_bytes"] += workers.collective_bytes - bytes_before
    if measured:
        optim = stamp()
        timing["gradient_sync_seconds"] += optim - start
    if c.get("study") == "R5" and (not cursor or cursor+count in c.get("curve_points", ())):
        from .r5_models import category
        values = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                values.setdefault(category(name), []).append(p.grad.detach().float().norm())
        timing["gradient_before_clip"] = dict(tokens=cursor+count,
            l2={k:float(torch.stack(v).norm()) for k,v in values.items()})
    norm = torch.nn.utils.clip_grad_norm_(params, c["grad_clip"], error_if_nonfinite=True, foreach=False)
    totals = workers.reduce(torch.stack([running, running.new_tensor(local_count),
                                         running.new_tensor(int(workers.yield_requested()))])).cpu().tolist()
    if int(totals[1]) != count or not math.isfinite(totals[0]):
        raise ArithmeticError("nonfinite training NLL or incomplete global effective-token coverage")
    optimizer.step()
    workers.synchronize()
    if batch_stats is not None:
        from .r5_sampling import observe
        observe(batch_stats, rows)
    if measured:
        timing["clip_status_optimizer_seconds"] += time.monotonic() - optim
        timing["sampled_steps"] += 1
    return dict(nll=totals[0] / count, rows=len(rows), grad_norm=float(norm), lr=lr, recall=bool(totals[2]), divisor=divisor)


def is_device_oom(error):
    import torch
    text = str(error).lower()
    return isinstance(error, torch.OutOfMemoryError) or bool(re.search(r"out of memory[^\n]*\bnpu\s*\d+", text)) or any(t in text for t in (
        "npu out of memory", "cuda out of memory", "npuoutofmemory", "acl_error_rt_memory_allocation"))


def evaluate(model, workers, corpus, c, timing):
    import torch
    from torch.nn import functional as F
    from tide.precision import precision_context
    from .models3 import parameter_counts
    from .r4_train_state import read
    from .r4_train_work import EdgeTraffic, merged_traffic
    from .r4_train_work import io_counters
    from site_metrics import write
    model.eval()
    split = c["evaluation_split"]
    stream = corpus.stream(split, c["eval_seed"], c["sequence_length"])
    total = c["evaluation_tokens"]
    if total > stream.size:
        raise ValueError("requested held-out targets exceed unique effective tokens")
    sample = min(total, c["activity_tokens"])
    coverage = stream.coverage(stream.windows(0, total))
    started = time.monotonic()
    timing["phase"] = "evaluation"

    def local_pass(size):
        groups = [[0, 0.] for _ in range(16)]
        usage = dict(tokens=0, active_sum=0., router_counts={}, empty_positions=0, input_slots=0, counters={})
        traffic = EdgeTraffic(model.core) if model.family == "tide" else None
        with torch.no_grad(), precision_context(workers.device, c["precision"]):
            for start, n, measure in ((0, sample, True), (sample, total - sample, False)):
                rows = list(stream.windows(start, n))
                for chunk in minibatches(rows, workers, size):
                    x, y = stream.tensors(chunk, workers.device)
                    mask = y != -100
                    with traffic.measured(mask) if traffic and measure else nullcontext():
                        out = model(x, record_work=measure, target_mask=mask)
                    losses = F.cross_entropy(out.logits.float().flatten(0, 1), y.flatten(), reduction="none",
                                             ignore_index=-100).reshape_as(y).cpu().numpy()
                    for i, r in enumerate(chunk):
                        g = groups[r.document % len(groups)]
                        g[0] += r.stop - r.first
                        g[1] += float(losses[i, r.first:r.stop].sum(dtype=np.float64))
                    if measure:
                        work = out.work
                        activity = work["activity"]
                        unit = sum(r.stop - r.first for r in chunk)
                        if not activity["qualified"] or activity["measured_external_tokens"] != unit:
                            raise ValueError(f"incomplete parameter activity coverage: {activity}")
                        if c.get("study") == "R5":
                            from .r5_diagnostics import active_categories
                            bins = usage.setdefault("categories", {})
                            for k, v in active_categories(model, work).items():
                                bins[k] = bins.get(k, 0.) + unit * v
                        usage["tokens"] += unit
                        usage["active_sum"] += activity["mean_active_backbone_parameters"] * unit
                        usage["empty_positions"] += work["empty_output_positions"]
                        usage["input_slots"] += work["input_positions"]
                        for field in ("candidates", "candidate_slots", "positive_messages", "full", "attention_visible_pairs", "side_channel_elements"):
                            if field in work:
                                usage["counters"][field] = usage["counters"].get(field, 0) + int(work[field])
                        for j, layer in enumerate(work.get("routing", ())):
                            counts = layer["dispatch_rows_by_expert"]
                            old = usage["router_counts"].setdefault(str(j), [0] * len(counts))
                            usage["router_counts"][str(j)] = [a + b for a, b in zip(old, counts)]
                    del out
        return groups, usage, traffic

    size = c.get("eval_rows", c["microbatch_rows"])
    while True:
        failure = None
        try:
            groups, usage, traffic = local_pass(size)
        except RuntimeError as error:
            if c.get("study") != "R5" or not is_device_oom(error):
                raise
            # Keep the message only. The traceback owns tensors from the failed pass.
            failure = str(error)[-1500:]
        if c.get("study") != "R5" or not _any_rank(workers, failure is not None):
            break
        if size == 1:
            raise torch.OutOfMemoryError("evaluation at one row: " + (failure or "another rank failed"))
        if failure is None:
            del groups, usage, traffic
        timing.setdefault("eval_backoffs", []).append(dict(split=split, targets=total, rows=size))
        size = max(1, size // 2)
        timing["eval_oom_retries"] = timing.get("eval_oom_retries", 0) + 1
        if workers.device.type != "cpu":
            getattr(torch, workers.device.type).empty_cache()
    timing["evaluation_rows"] = size
    counts = parameter_counts(model)
    hbm = dict(allocated_mib=None, reserved_mib=None)
    if workers.device.type != "cpu":
        device_api = getattr(torch, workers.device.type)
        hbm = dict(allocated_mib=device_api.max_memory_allocated(workers.device) / 2**20,
                   reserved_mib=device_api.max_memory_reserved(workers.device) / 2**20)
    current_io = io_counters()
    initial_io = timing["process_io_start"]
    process_io = {k: current_io[k] - v for k, v in initial_io.items()} if initial_io and current_io else None
    local = dict(groups=groups, usage=usage, traffic=traffic.snapshot() if traffic else None, coverage_sha256=coverage,
                 rank=workers.rank,
                 resources=dict(rank=workers.rank, hbm=hbm, max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                eval_seconds=time.monotonic() - started, evaluation_includes_traffic_sampling=bool(traffic),
                                train_work={k:v for k,v in timing.items() if k != "process_io_start"},
                                current_process_io=process_io))
    write(workers.area / f"r4-eval-r{workers.rank}.json", local)
    workers.barrier()
    peers = [read(workers.area / f"r4-eval-r{i}.json") for i in range(workers.world)]
    if any(p["rank"] != i or p["coverage_sha256"] != local["coverage_sha256"] for i, p in enumerate(peers)):
        raise ValueError("ranks evaluated different frozen windows")
    table = [dict(group=i, tokens=sum(p["groups"][i][0] for p in peers),
                  nll_sum=math.fsum(p["groups"][i][1] for p in peers)) for i in range(len(groups))]
    nll_sum = math.fsum(r["nll_sum"] for r in table)
    sampled = sum(p["usage"]["tokens"] for p in peers)
    if sum(r["tokens"] for r in table) != total or not math.isfinite(nll_sum) or sampled != sample:
        raise ValueError("incomplete or nonfinite evaluation")
    active = math.fsum(p["usage"]["active_sum"] for p in peers) / sampled
    backbone = counts["backbone_total_parameters"]
    layers = {}
    for p in peers:
        for j, dispatch in p["usage"]["router_counts"].items():
            old = layers.setdefault(j, [0] * len(dispatch))
            layers[j] = [a+b for a, b in zip(old, dispatch)]
    assessment = dict(status="completed", split=split, tokens=total, nll_sum=nll_sum, nll=nll_sum/total,
                      unit="natural_log_per_supervised_next_token", groups=table,
                      document_groups="frozen_split_document_index_mod_16", coverage_sha256=coverage)
    activity = dict(qualified=True, active_backbone_parameters=active, backbone_parameters=backbone,
                    active_ratio=active/backbone, measured_tokens=sampled, **counts)
    if c.get("study") == "R5":
        categories = [p["usage"].get("categories", {}) for p in peers]
        activity["by_category"] = {k:math.fsum(b.get(k,0) for b in categories)/sampled
                                   for k in sorted(set().union(*categories))}
    work = dict(measured_on=split, sampled_effective_tokens=sampled, sampled_input_slots=sum(p["usage"]["input_slots"] for p in peers),
                empty_output_positions=sum(p["usage"]["empty_positions"] for p in peers),
                router_counts=layers, router_gate=c["model"].get("router_gate"), readout_policy=model.readout_policy,
                physical_forward_counts={key: sum(p["usage"]["counters"].get(key, 0) for p in peers)
                                         for key in sorted({k for p in peers for k in p["usage"]["counters"]})},
                tide_edge_traffic=merged_traffic(peers))
    return assessment, activity, work, [p["resources"] for p in peers]


def run(raw, inputs):
    import torch
    from site_metrics import Training, write
    from .models3 import build_model
    from .r4_train_data import Corpus
    from .r4_train_state import Workers, digest, load_group, restore_rng, rng_state
    from .r4_train_work import io_counters
    c = recipe(raw, inputs)
    profile = None
    if c.get("study") == "R5" and os.getenv("TIDE_EXECUTION"):
        from .r5_execution import decode, configure, RowTrial
        from tide.weighted_mean import set_reception_tile
        profile = decode(os.environ["TIDE_EXECUTION"])
        set_reception_tile(profile["tile"])
        c.update(microbatch_rows=profile["rows"], eval_rows=profile["eval"])
    elif c.get("study") != "R5" and "R4_MICROBATCH_ROWS" in os.environ:
        override = int(os.environ["R4_MICROBATCH_ROWS"])
        if override <= 0:
            raise ValueError("variant microbatch_rows must be positive")
        c["microbatch_rows"] = override
    initial_io = io_counters()
    setup_started = time.monotonic()
    workers = Workers()
    timing = dict(phase="setup")
    try:
        c_sha = digest(raw)
        corpus = Corpus(inputs / "data" / c["corpus"])
        contract = dict(model_id=c["model_id"], model_sha256=digest(c["model"]), source=model_source(),
                        seed=c["seed"], dataset_id=corpus.id, corpus=c["corpus"], data_seed=c["data_seed"],
                        sequence_length=c["sequence_length"], stream="document-order-v1", precision=c["precision"],
                        optimizer="AdamW", betas=c["betas"], eps=c["eps"])
        if c.get("study") == "R5":
            from .r5_sampling import ARMS
            if "sampling_arm" in c or "training_stream" in c:
                arm = c.get("sampling_arm")
                if arm not in ARMS or ARMS[arm] != c.get("training_stream"):
                    raise ValueError("unrecognized R5 sampling recipe")
                contract["stream"] = c["training_stream"]
            contract["recipe"] = {k:c[k] for k in ("lr","lr_schedule","warmup_tokens","update_tokens",
                                                 "weight_decay","grad_clip","aux_weight")}
            c["curve_points"] = [round(n*2**20) for n in c["observe_mi"]]
        random.seed(c["seed"])
        np.random.seed(c["seed"] % (2**32))
        torch.manual_seed(c["seed"])
        execution = configure(c["model"], profile) if profile else execution_model(c["model"])
        model = build_model(execution, corpus.vocab).to(workers.device)
        if c.get("study") == "R5":
            from .r5_diagnostics import enable_attribution
            enable_attribution(model)
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=tuple(c["betas"]), eps=c["eps"],
                                weight_decay=c["weight_decay"], foreach=False)
        manifest, task, mode = workers.restore_group(c)
        progress = dict(steps=0, tokens=0, train_seconds=0., chip_seconds=0., train_nll_sum=0.)
        parent = dict(kind="fresh")
        restored_source = None
        timing = {k:0 for k in ("physical_input_slots", "token_table_bytes_requested", "sampled_steps", "input_seconds",
                                "forward_loss_seconds", "backward_seconds", "gradient_sync_seconds", "clip_status_optimizer_seconds",
                                "gradient_allreduce_operand_bytes", "gradient_allreduce_calls", "successful_checkpoint_calls",
                                "checkpoint_seconds", "checkpoint_blob_bytes")}
        timing["phase"] = "restore"
        metrics = Training(max(1, c["target_tokens"]))
        if manifest:
            leader, shard, source = load_group(manifest, task, workers, contract, c_sha, mode)
            restored_source = leader["contract"]["source"]
            model.load_state_dict(leader["model"], strict=True)
            opt.load_state_dict(leader["optimizer"])
            for g in opt.param_groups:
                g["weight_decay"] = c["weight_decay"]
            restore_rng(shard["rng"], workers.device)
            progress = leader["progress"]
            if mode == "parent" and progress["tokens"] != c["start_tokens"]:
                raise ValueError("restored parent has the wrong effective-token cursor")
            if not c["start_tokens"] <= progress["tokens"] <= c["target_tokens"]:
                raise ValueError("restored checkpoint is outside the frozen training interval")
            parent = leader["parent"] if mode == "resume" else source
            if mode == "resume" and source["world"] == workers.world:
                # Shards own per-rank counters; the model and cursor belong to the full group.
                for k, v in shard["timing"].items():
                    if k in timing and k not in ("successful_checkpoint_calls", "checkpoint_seconds", "checkpoint_blob_bytes"):
                        timing[k] = v
            if mode == "parent":
                metrics.imported_prefix(progress["steps"], progress["tokens"])
            segment_start_step = leader["segment_start_step"] if mode == "resume" else progress["steps"]
            del leader, shard
        else:
            segment_start_step = 0
        timing.update(process_io_start=initial_io, current_setup_seconds=time.monotonic() - setup_started,
                      timing_scope="completed steps in this task since its last world-size change",
                      checkpoint_measurement_scope="successful checkpoint calls in current generation",
                      recovery_world=source["world"] if manifest else None)
        if workers.device.type != "cpu":
            getattr(torch, workers.device.type).reset_peak_memory_stats(workers.device)
        stream = corpus.stream("train", c["data_seed"], c["sequence_length"])
        batch_stats = None
        if "sampling_arm" in c:
            from .r5_sampling import InterleavedStream, ORDER
            if contract["stream"] != ORDER:
                stream = InterleavedStream(stream, c["update_tokens"], contract["stream"])
            batch_stats = progress.setdefault("document_batches", {})
            if (batch_stats.get("tokens", 0), batch_stats.get("updates", 0)) != (progress["tokens"], progress["steps"]):
                raise ValueError("sampling history disagrees with restored cursor")
        trial = None
        if profile:
            participants = json.loads(os.getenv("RUNQ_PARTICIPANTS", "[]"))
            labels = participants[0].get("labels", {}) if participants else {}
            trial = RowTrial(profile, workers.world, labels, progress)
            timing["execution_profile"] = profile
            c["eval_rows"] = trial.entry.get("eval_rows", c["eval_rows"])
        # R5 grants only reference the accepted parent's endpoint or their
        # own exact restore source. Older segments need receipts, not blobs.
        workers.history_enabled = c.get("study") == "R5" and os.environ.get("RUNQ_INSPECTION") != "1"
        workers.history_source = manifest if mode == "resume" else None
        saved = None
        last_saved_compute = progress["train_seconds"]

        def record_milestones(manifest_hash):
            # Keep the diagnostic timestamp outside the replicated progress object.
            from site_metrics import write
            curve = [p for p in progress.get("curve", []) if p["at"] > c["start_tokens"]]
            if not curve:
                return
            try:
                write(workers.area / "metrics" / "milestones.json", dict(task=workers.task,
                      generation=workers.generation, plan_sha256=c_sha, variant=workers.variant,
                      world=workers.world, step=curve[-1]["step"], parent=c.get("parent_task"),
                      recorded_at=time.time(), manifest_sha256=manifest_hash, curve=curve))
            except OSError as error:
                print(f"milestone report unavailable: {error}", flush=True)

        if workers.rank == 0 and c.get("study") == "R5" and manifest and mode == "resume":
            # A hard stop after publishing the checkpoint may precede the small observation.
            record_milestones(source["manifest_sha256"])

        def save(recall):
            timing["phase"] = "checkpoint"
            begin = time.monotonic()
            payload = dict(schema="r4-training-shard-v1", task=workers.task, generation=workers.generation,
                           rank=workers.rank, world=workers.world, backend=workers.device.type, contract=contract,
                           case_sha256=c_sha, progress=progress.copy(), parent=parent, segment_start_step=segment_start_step,
                           rng=rng_state(workers.device), timing=timing.copy())
            if workers.rank == 0:
                payload.update(model=model.state_dict(), optimizer=opt.state_dict())
            yielded = workers.checkpoint(payload, progress["steps"], metrics, recall)
            duration = time.monotonic() - begin
            timing["checkpoint_seconds"] += duration
            timing["successful_checkpoint_calls"] += 1
            if workers.checkpoint_phases is not None:
                phases = timing.setdefault("checkpoint_phases", {})
                for key, value in workers.checkpoint_phases.items():
                    phases[key] = phases.get(key, 0.) + value
                # Keep the last reading per rank. A monitoring failure must not
                # invalidate a group already durably published by this step.
                from site_metrics import write
                try:
                    write(workers.area / "metrics" / f"io-r{workers.rank}.json",
                          dict(generation=workers.generation, step=progress["steps"], rank=workers.rank,
                               seconds=duration, phases=workers.checkpoint_phases,
                               retained=getattr(metrics, "retained", None)))
                except OSError as error:
                    print(f"checkpoint timing unavailable: {error}", flush=True)
            from .r4_train_state import read
            group = read(workers.area / "checkpoints" / str(progress["steps"]) / "complete.json")
            timing["checkpoint_blob_bytes"] += group["ranks"][workers.rank]["bytes"]
            if (workers.rank == 0 and c.get("study") == "R5" and
                    progress["tokens"] in c["curve_points"] and progress.get("curve")):
                record_milestones(digest(group))
            metrics.saved_tokens = progress["tokens"]
            return yielded

        metrics.saved_tokens = progress["tokens"]
        while progress["tokens"] < c["target_tokens"]:
            cursor = progress["tokens"]
            count = min(c["update_tokens"], c["target_tokens"] - cursor)
            if trial:
                c["microbatch_rows"] = trial.next()
            trial_complete = False
            tic = time.monotonic()
            step = training_step(model, opt, workers, stream, c, cursor, count, timing, batch_stats)
            duration = time.monotonic() - tic
            elapsed = workers.reduce(torch.tensor([duration], device=workers.device),
                                     torch.distributed.ReduceOp.MAX).item()
            if trial:
                trial_complete = trial.record(elapsed, count)
                # All values here are global, including elapsed (MAX over ranks).
                history = progress.setdefault("execution_segments", [])
                identity = [workers.task, workers.generation, workers.variant, c["microbatch_rows"]]
                if not history or history[-1]["key"] != identity:
                    history.append(dict(key=identity, world=workers.world, start=cursor, tokens=0,
                                        seconds=0., scaled_steps=0, profile=profile, trial=trial.key,
                                        max_rows=0, updates=0, divisor8=0, divisor16=0))
                interval = history[-1]
                interval["tokens"] += count
                interval["seconds"] += elapsed
                interval["scaled_steps"] += int(step["divisor"] > 1)
                interval["updates"] += 1
                interval["max_rows"] = max(interval["max_rows"], min(c["microbatch_rows"],
                                           math.ceil(step["rows"] / workers.world)))
                if step["divisor"] > 1:
                    interval["divisor" + str(step["divisor"])] += 1
                metrics.execution = dict(micro=c["microbatch_rows"], mode=profile["mode"],
                                         tile=profile["tile"], tier=profile["tier"],
                                         retries=timing.get("range_retries", 0))
            progress["steps"] += 1
            progress["tokens"] += count
            progress["train_seconds"] += elapsed
            progress["chip_seconds"] += elapsed * workers.world if workers.device.type != "cpu" else 0
            progress["train_nll_sum"] += step["nll"] * count
            metrics.record(step=progress["steps"], end_token=progress["tokens"], tokens=count, nll=step["nll"],
                           batch=step["rows"], seconds=elapsed, scope="global", context=str(cursor))
            endpoint = progress["tokens"] == c["target_tokens"]
            if c.get("study") == "R5":
                if timing.get("gradient_before_clip", {}).get("tokens") == progress["tokens"]:
                    progress.setdefault("gradients", []).append(timing["gradient_before_clip"])
                if progress["tokens"] in c["curve_points"]:
                    state = rng_state(workers.device)
                    before = time.monotonic()
                    sampled = dict(c, evaluation_split="selection", evaluation_tokens=min(16384, c["evaluation_tokens"]))
                    assessment, usage, _, _ = evaluate(model, workers, corpus, sampled, timing)
                    workers.barrier()
                    restore_rng(state, workers.device)
                    progress.setdefault("curve", []).append(dict(at=progress["tokens"], step=progress["steps"],
                        nll=assessment["nll"], nll_sum=assessment["nll_sum"], tokens=assessment["tokens"],
                        generation=workers.generation, world=workers.world, variant=workers.variant,
                        split="selection",
                        coverage=assessment["coverage_sha256"], active=usage["active_backbone_parameters"],
                        train_s=progress["train_seconds"], chip_s=progress["chip_seconds"]))
                    if trial:
                        c["eval_rows"] = min(c["eval_rows"], timing["evaluation_rows"])
                        trial.entry["eval_rows"] = c["eval_rows"]
                    timing["curve_seconds"] = timing.get("curve_seconds", 0.) + time.monotonic()-before
                    if workers.rank == 0:
                        # Observations can precede a durable checkpoint. Consumers must fence by generation.
                        try:
                            write(workers.area / "metrics" / "preview.json", dict(task=workers.task,
                                  generation=workers.generation, plan_sha256=c_sha, curve=progress["curve"]))
                        except OSError as error:
                            print(f"curve preview unavailable: {error}", flush=True)
            # elapsed was reduced with MAX across the group, so all ranks enter this collective together.
            time_due = progress['train_seconds'] - last_saved_compute >= c['checkpoint_interval_seconds']
            milestone = progress["tokens"] in c.get("curve_points", ())
            if milestone or step["recall"] or endpoint or time_due or trial_complete or progress["steps"] % c["checkpoint_steps"] == 0:
                if save(step["recall"] and not endpoint):
                    return
                saved = progress["steps"]
                last_saved_compute = progress["train_seconds"]
        if saved != progress["steps"]:
            save(False)
        opt.zero_grad(set_to_none=True)
        del opt
        evaluation, activity, work, ranks = evaluate(model, workers, corpus, c, timing)
        if c.get("study") == "R5":
            if (workers.rank == 0 and model.family == "tide" and c["evaluation_split"] == "selection"
                    and c["target_tokens"] >= 2**20):
                from .r5_diagnostics import probe
                stream = corpus.stream("selection", c["eval_seed"], c["sequence_length"])
                timing["phase"] = "intervention"
                work["interventions"] = probe(model, stream, workers.device)
            work.update(quality_curve=progress.get("curve", []), gradients=progress.get("gradients", []))
            if batch_stats is not None:
                work["document_batches"] = batch_stats
        metrics.evaluated(progress["steps"], evaluation["tokens"], evaluation["nll"], evaluation["split"])
        metrics.save()
        group = workers.area / "checkpoints" / str(progress["steps"]) / "complete.json"
        result = dict(schema="tide.r4.training.v1", model_id=c["model_id"], family=c["model"]["family"],
                      corpus=c["corpus"], dataset_id=corpus.id, seed=c["seed"], plan_sha256=c_sha,
                      steps=progress["steps"], tokens=progress["tokens"], optimizer_steps=progress["steps"],
                      segment_steps=progress["steps"]-segment_start_step, parent=parent, evaluation=evaluation,
                      activity=activity, work=work,
                      checkpoint=dict(generation=workers.generation, step=progress["steps"], manifest_sha256=sha256(group)),
                      resources=dict(ranks=ranks, world=workers.world, backend=workers.device.type, precision=c["precision"],
                                     train_seconds=progress["train_seconds"], chip_seconds=progress["chip_seconds"],
                                     effective_train_tokens=progress["tokens"], train_nll_sum=progress["train_nll_sum"],
                                     update_tokens=c["update_tokens"], microbatch_rows_per_rank=c["microbatch_rows"],
                                     execution_profile=profile, evaluation_rows=timing["evaluation_rows"],
                                     execution_segments=progress.get("execution_segments", []),
                                     row_trials=progress.get("row_trials", {}),
                                     torch_version=str(torch.__version__), model_source_sha256=contract["source"],
                                     restored_model_source_sha256=restored_source,
                                     checkpoint_reception=execution.get("config", {}).get("checkpoint_reception", False),
                                     model_sha256=contract["model_sha256"], training_stream=contract["stream"],
                                     data_seed=contract["data_seed"], sequence_length=contract["sequence_length"],
                                     checkpoint_step_interval=c["checkpoint_steps"], checkpoint_compute_seconds=c["checkpoint_interval_seconds"]))
        write(Path(os.environ["TIDE_SITE_RESULT"]), result)
    except Exception:
        import sys
        print("TIDE_FAILURE_PHASE=" + timing.get("phase", "setup"), file=sys.stderr, flush=True)
        raise
    finally:
        if profile:
            set_reception_tile()
        workers.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="frozen @task descriptor or input-relative JSON path")
    args = parser.parse_args(argv)
    inputs = Path(os.environ["TIDE_SITE_INPUTS"]).resolve()
    run(load_case(args.case, inputs), inputs)


if __name__ == "__main__":
    main()
