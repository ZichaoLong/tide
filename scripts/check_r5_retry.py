"""Inject a single-rank adjoint error and evaluation OOM in a two-rank training group."""

from collections import defaultdict
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

from pilotlab.models3 import build_model
from pilotlab.r4_train import evaluate, recipe, training_step
from pilotlab.r4_train_data import Corpus
from pilotlab.r4_train_state import Workers
from pilotlab.r5_diagnostics import enable_attribution
from tide.scaled_arithmetic import GradientRangeError


def check(workers, inputs):
    spec = dict(
        family="tide",
        config=dict(
            d=64, memory="K", budget=1, checkpoint_reception=True, topology=dict(kind="lattice", n=2, depth=1)
        ),
    )
    raw = dict(
        study="R5",
        model=spec,
        model_id="retry",
        corpus="fineweb",
        seed=3,
        update_tokens=32,
        target_tokens=32,
        lr=1e-3,
        sequence_length=4,
        evaluation_split="selection",
        evaluation_tokens=32,
        activity_tokens=32,
        microbatch_rows=2,
        eval_rows=4,
    )
    c = recipe(raw, inputs)
    corpus = Corpus(inputs / "data/fineweb")
    stream = corpus.stream("train", c["data_seed"], c["sequence_length"])
    check_results = []
    for failures in (0, 1, 2, 3):
        torch.manual_seed(702)
        model = build_model(spec, corpus.vocab).to(workers.device)
        enable_attribution(model)
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], foreach=False)
        timing = defaultdict(float, process_io_start=None)
        before = [p.detach().clone() for p in model.parameters()]
        triggered = 0

        def inject(gradient):
            nonlocal triggered
            if workers.rank == 1 and triggered < failures:
                triggered += 1
                raise GradientRangeError("injected first-order gradient limit")
            return gradient

        handle = model.embedding.weight.register_hook(inject)
        try:
            step = training_step(model, opt, workers, stream, c, 0, c["update_tokens"], timing)
        except GradientRangeError as error:
            assert failures == 3 and "exhausted" in str(error)
            assert not opt.state and all(
                torch.equal(x, p) and p.grad is None for x, p in zip(before, model.parameters())
            )
            check_results.append(dict(exhausted=True, updates=0))
            break
        finally:
            handle.remove()
        assert step["divisor"] == (1, 8, 16)[failures] and timing["range_retries"] == failures
        assert all(int(s["step"]) == 1 for s in opt.state.values())
        assert triggered == (failures if workers.rank == 1 else 0)
        state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        for name, parameter in model.named_parameters():
            for key, tensor in opt.state.get(parameter, {}).items():
                state[f"{name}/{key}"] = tensor.detach().cpu().clone()
        if not failures:
            reference = state
        assert reference.keys() == state.keys()
        errors = []
        for k, current in state.items():
            torch.testing.assert_close(current, reference[k], rtol=2e-5, atol=2e-6)
            if current.numel():
                errors.append(float((reference[k] - current).abs().max()))

        # Strictly compare the same evaluation shape after the restart.
        def fail_large(module, args):
            if workers.rank == 1 and args[0].shape[0] > 2:
                raise torch.OutOfMemoryError("injected evaluation allocation failure")

        handle = model.register_forward_pre_hook(fail_large)
        try:
            assessment, activity, _, _ = evaluate(model, workers, corpus, c, timing)
        finally:
            handle.remove()
        assert timing["evaluation_rows"] == 2 and timing["eval_oom_retries"] == 1
        workers.barrier()
        expected, expected_activity, _, _ = evaluate(model, workers, corpus, dict(c, eval_rows=2), timing)
        assert assessment["coverage_sha256"] == expected["coverage_sha256"]
        assert math.isclose(assessment["nll"], expected["nll"], rel_tol=1e-6)
        assert activity == expected_activity
        check_results.append(
            dict(
                divisor=step["divisor"],
                updates=1,
                max_abs_error=max(errors),
                nll=step["nll"],
                eval_rows=timing["evaluation_rows"],
                eval_backoffs=timing["eval_oom_retries"],
                eval_nll=assessment["nll"],
            )
        )
        workers.barrier()
    assert len(check_results) == 4 and check_results[-1]["exhausted"]
    return check_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "npu"), required=True)
    a = p.parse_args()
    rank = os.environ["LOCAL_RANK"]
    if os.environ["WORLD_SIZE"] != "2":
        p.error("requires two ranks on one host")
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        RUNQ_RANK=rank,
        RUNQ_WORLD_SIZE="2",
        RUNQ_ATTEMPT_DIR=str(a.out),
        RUNQ_TASK="retry",
        RUNQ_GENERATION="1",
        RUNQ_VARIANT="retry",
        RUNQ_THREADS="1",
        RUNQ_DEVICE=a.device + ":" + rank,
    )
    sys.path.append(str(Path(__file__).resolve().parent / "remote_site"))
    w = Workers()
    try:
        result = check(w, a.inputs)
        with (a.out / f"retry-{rank}.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        print(rank, result, flush=True)
    finally:
        w.close()
