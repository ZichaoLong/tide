"""Private, read-only R5 restore and throughput check on an idle group."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "runq"), str(HERE / "app")]


def measure(raw, inputs, request):
    import numpy as np
    import torch

    from pilotlab.models3 import build_model
    from pilotlab.r4_train import model_source, recipe, training_step
    from pilotlab.r4_train_data import Corpus
    from pilotlab.r4_train_state import Workers, digest, load_group, restore_rng
    from pilotlab.r5_diagnostics import enable_attribution
    from pilotlab.r5_execution import RowTrial, configure, decode
    from pilotlab.r5_sampling import ARMS, ORDER, InterleavedStream
    from tide.weighted_mean import set_reception_tile

    class Reader(Workers):
        def checkpoint(self, *args, **kwargs):
            raise RuntimeError("no checkpoint publication during a trial")

        def yield_requested(self):
            return False

    profile = decode(os.environ["TIDE_EXECUTION"])
    c = recipe(raw, inputs)
    if c["study"] != "R5" or c["mode"] != "train":
        raise ValueError("only ordinary R5 training segments are eligible")
    manifest = Path(os.environ["RUNQ_TRIAL_MANIFEST"])
    workers = Reader()
    try:
        labels = request["labels"]
        if (workers.world != request["after"] or workers.variant != request["variant"]
                or workers.task != request["task"] or workers.generation != 0
                or manifest.name != "complete.json" or manifest.parent.name != str(request["step"])
                or manifest.parents[2].name != str(request["generation"])):
            raise ValueError("wrong source or receiving group")
        set_reception_tile(profile["tile"])
        corpus = Corpus(inputs / "data" / c["corpus"])
        contract = dict(model_id=c["model_id"], model_sha256=digest(c["model"]), source=model_source(),
                        seed=c["seed"], dataset_id=corpus.id, corpus=c["corpus"], data_seed=c["data_seed"],
                        sequence_length=c["sequence_length"], stream="document-order-v1", precision=c["precision"],
                        optimizer="AdamW", betas=c["betas"], eps=c["eps"],
                        recipe={k:c[k] for k in ("lr","lr_schedule","warmup_tokens","update_tokens",
                                                 "weight_decay","grad_clip","aux_weight")})
        if "sampling_arm" in c or "training_stream" in c:
            if ARMS[c["sampling_arm"]] != c["training_stream"]:
                raise ValueError("invalid sampling stream")
            contract["stream"] = c["training_stream"]
        random.seed(c["seed"])
        np.random.seed(c["seed"] % (2**32))
        torch.manual_seed(c["seed"])
        model = build_model(configure(c["model"], profile), corpus.vocab).to(workers.device)
        enable_attribution(model)
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=tuple(c["betas"]), eps=c["eps"],
                                weight_decay=c["weight_decay"], foreach=False)
        leader, shard, source = load_group(manifest, workers.task, workers, contract, digest(raw), "resume")
        if source["world"] >= workers.world:
            raise ValueError("trial must increase rank count")
        model.load_state_dict(leader["model"], strict=True)
        opt.load_state_dict(leader["optimizer"])
        for group in opt.param_groups:
            group["weight_decay"] = c["weight_decay"]
        restore_rng(shard["rng"], workers.device)
        progress = leader["progress"]
        del leader, shard
        cursor, count = progress["tokens"], c["update_tokens"]
        stream = corpus.stream("train", c["data_seed"], c["sequence_length"])
        batches = None
        if "sampling_arm" in c:
            if contract["stream"] != ORDER:
                stream = InterleavedStream(stream, count, contract["stream"])
            batches = progress["document_batches"]
            if (batches["updates"], batches["tokens"]) != (progress["steps"], cursor):
                raise ValueError("sampling cursor disagrees with checkpoint")
        trial = RowTrial(profile, workers.world, labels, progress)
        steps = 4 if trial.entry["selected"] else 6
        if not c["start_tokens"] <= cursor <= c["target_tokens"] - steps * count:
            raise ValueError("insufficient full updates after restore")
        c["curve_points"] = [round(n*2**20) for n in c["observe_mi"]]
        timing = Counter()
        durations = []
        workers.synchronize()
        workers.barrier()
        for i in range(steps):
            c["microbatch_rows"] = trial.next()
            started = time.monotonic()
            update = training_step(model, opt, workers, stream, c, cursor, count, timing, batches)
            elapsed = workers.reduce(torch.tensor([time.monotonic()-started], device=workers.device),
                                     torch.distributed.ReduceOp.MAX).item()
            if not (math.isfinite(update["nll"]) and math.isfinite(elapsed) and elapsed > 0):
                raise ArithmeticError("invalid isolated update")
            trial.record(elapsed, count)
            # Ignore the first warmup, include any later change of microbatch.
            if i:
                durations.append(elapsed)
            cursor += count
        workers.barrier()
        peak = reserved = None
        if workers.device.type != "cpu":
            backend = getattr(torch, workers.device.type)
            peak = math.ceil(backend.max_memory_allocated(workers.device) / 2**20)
            reserved = math.ceil(backend.max_memory_reserved(workers.device) / 2**20)
            if not 0 < peak <= .95 * int(labels["chip_capacity_mib"]):
                return dict(error="memory")
        seconds = sum(durations) / len(durations) * (c["target_tokens"]-c["start_tokens"]) / count
        return dict(step=source["step"], updates=len(durations), seconds=seconds, peak_mib=peak,
                    reserved_mib=reserved, rank=workers.rank, world=workers.world, token=request["token"])
    finally:
        set_reception_tile()
        workers.close()


def main():
    from runqlib.container import atomic_json
    from rank import classify, device_failure
    area = Path(os.environ["RUNQ_ATTEMPT_DIR"]).resolve()
    token = os.environ["RUNQ_TRIAL_TOKEN"]
    if (area != Path(os.environ["RUNQ_HOME"]).resolve() / "resize-trials" / token / "run"
            or area != Path.cwd() or not os.environ["RUNQ_DEVICE"].startswith("npu:")):
        raise ValueError("isolated NPU trial directory required")
    ticket = json.loads((area / "input.json").read_bytes())
    request = ticket["request"]
    identity = json.loads((HERE / "identity.json").read_bytes())
    labels = request["labels"]
    if (request["token"] != token or labels["implementation"] != identity["implementation"]
            or labels["program"] != str(identity["revision"]) or labels["executor"] != identity["runq"]
            or labels["reception_tiles"] != "1" or labels["release_picker"] != "1"):
        raise ValueError("trial entry and receiving program disagree")
    target = area / ("rank-" + os.environ["RUNQ_RANK"] + ".json")
    try:
        receipt = measure(ticket["metadata"]["r4"]["case"], HERE.parents[1] / "base/inputs", request)
    except Exception as error:
        failure = classify(str(error))[0].lower()
        reason = "oom" if device_failure(str(error)) else failure if failure in ("numeric","operator") else "restore"
        atomic_json(target, dict(error=reason))
        raise
    atomic_json(target, receipt)


if __name__ == "__main__":
    main()
