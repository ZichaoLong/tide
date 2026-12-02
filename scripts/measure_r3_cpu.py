"""Measure frozen configurations on the R3 development split using independent CPU owners."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from tide_calibration_node import prepare
from tide_portable import Frozen, module_binding, observed_runtime, read, require, sha, write


SETTLE = "multiscale_settle-d64-k-group5-4eb83f52ae"
TIMED = "multiscale_timed-d256-s-group5-5f436f22c1"
ATOL, RTOL = 1e-5, 1e-4  # Frozen worker.compare_tree defaults, fixed before trials.
MEASURE_STEPS = 2


def members(release):
    matches = read(release / "campaign/campaign/control-catalog.json")["matches"]
    def control(subject, kind):
        return next(r["control_id"] for r in matches
                    if r["subject_id"] == subject and r["kind"] == kind and r["qualified"])
    return [SETTLE, TIMED, control(SETTLE, "dense_total"), control(TIMED, "moe_joint")]


def prepare_all(release, work, objects, names=None):
    study = read(release / "study.json")
    catalog = read(release / "objects.json")
    inputs = {h: objects / h for h, row in catalog.items() if "data" in row["roles"]}
    areas = {}
    for model in (members(release) if names is None else names):
        binding = study["models"][model]["binding"]
        spec = read(release / "specs" / (binding + ".json"))
        areas[model] = prepare(release, None, work / "prepared", spec, binding,
                               release / "worker", local_inputs=inputs)
    return areas


def trial(area, folder, tag, threads, initial, steps=MEASURE_STEPS):
    # torch is first imported after the process environment and frozen sys.path are set.
    import torch
    frozen = Frozen(area / "frozen")
    paths = [str(frozen.directory / "source"), str(frozen.directory / "foundation/src")]
    sys.path[:0] = paths
    from pilotlab import worker3 as w, worker, data3
    from pilotlab.models3 import build_model
    plan = read(area / "plan.json")
    key = next(k for k, task in read(area / "spec.json")["tasks"].items() if task["seed"] == 2026112001)
    task, _ = frozen.request(key, plan["tasks"][key])
    with ExitStack() as stack:
        for module in (w, data3):
            stack.enter_context(module_binding(module, "Path", frozen.path))
        w.validate_source_identity(task, frozen.directory / "data")
        dev = w.initialize("cpu", {**task, "cpu_threads": threads})
        require(torch.get_num_threads() == threads, "CPU intra-op width differs")
        store = data3.DocumentStore3(frozen.directory / "data")
        model = build_model(task["model"], store.vocab_size, task.get("init_recipe", "default")).to(dev)
        opt = w.optimizer_for(model, task)
        if initial:
            stream = worker.StreamBatch(store, task)
            x, y, _ = stream.next()
            out = w.train_update(model, opt, x, y, None, dev, task, 0)
            cp = w.checkpoint_payload(model, opt, out["state"], stream, task, dev, y.numel(), 1,
                                      {"seed": task["seed"]})
            w.atomic_torch_save(folder / "origin.pt", cp)
            return
        cp = w._read_checkpoint(folder / "origin.pt")
        w.validate_checkpoint(cp, task, "cpu")
        state, stream = w.restore_owners(cp, model, opt, store, task, dev)
        baseline, origin_tokens = cp["state_sha256"], cp["tokens"]
        del cp
        metrics, inputs = [], []
        cpu = time.process_time()
        start = time.monotonic()
        count = task["batch_size"] * task["sequence_length"]
        require(origin_tokens + steps * count <= task["target_tokens"], "window exceeds development target")
        for step in range(steps):
            x, y, reset = stream.next()
            inputs.append(worker.digest_tree((x,y)))
            update = w.train_update(model, opt, x, y, None if reset else state, dev, task, origin_tokens + step * count)
            state = update["state"]
            metrics.append({k:update[k] for k in ("loss","objective","grad_norm","lr","backward_divisor") if k in update})
        trained = time.monotonic() - start
        ev = w.evaluate(model, store, task, dev, math.inf, tokens=count)
        wall = time.monotonic() - start
        used = time.process_time() - cpu
        require(ev["status"] == "completed" and ev["tokens"] == count, "short evaluation incomplete")
        fields = {"parameters":model.state_dict(), "optimizer":opt.state_dict(), "private":state,
                  "gradients":{n:p.grad for n,p in model.named_parameters()}}
        checks = {}
        ref_path = folder / "reference.pt"
        if tag == "w4-r0":
            w.atomic_torch_save(ref_path, {"fields":w.cpu_snapshot(fields), "metrics":metrics,
                                           "inputs":inputs, "selection_nll":ev["nll"]})
        ref = torch.load(ref_path, map_location="cpu", weights_only=False)
        for k, values in fields.items():
            value = worker.compare_tree(ref["fields"][k], values, atol=ATOL, rtol=RTOL)
            checks[k] = {n:value[n] for n in ("within_tolerance","exact","integer_equal","finite","max_abs")}
        ok = (all(c["within_tolerance"] and c["integer_equal"] and c["finite"] for c in checks.values()) and
              ref["inputs"] == inputs and math.isclose(ref["selection_nll"], ev["nll"], rel_tol=RTOL, abs_tol=ATOL)
              and all(math.isclose(v,ref["metrics"][i][k],rel_tol=RTOL,abs_tol=ATOL)
                      for i, step in enumerate(metrics) for k,v in step.items()))
        write(folder / (tag + ".json"), dict(threads=threads, effective=torch.get_num_threads(),
              interop=torch.get_num_interop_threads(), batch=task["batch_size"], steps=steps,
              origin_tokens=origin_tokens, train_tokens=steps*count, eval_tokens=count, selection_nll=ev["nll"], metrics=metrics,
              train_seconds=trained, eval_seconds=ev["seconds"], wall_seconds=wall, cpu_seconds=used,
              mean_cores=used/wall, peak_rss_bytes=w.device_memory(dev)["cpu_rss_peak_bytes"],
              affinity=sorted(os.sched_getaffinity(0)), load=list(os.getloadavg()), origin_state=baseline,
              inputs=inputs, checks=checks, passed=ok, runtime=observed_runtime(), recorded_at=time.time()))


def launch(areas, work, name, threads, tag, steps=MEASURE_STEPS):
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD":"0", "ASCEND_RT_VISIBLE_DEVICES":"-1",
           "ASCEND_VISIBLE_DEVICES":"-1", "OMP_NUM_THREADS":str(threads), "MKL_NUM_THREADS":str(threads),
           "OPENBLAS_NUM_THREADS":"1", "PYTHONDONTWRITEBYTECODE":"1"}
    subprocess.run([sys.executable, "-B", __file__, "_window", str(areas[name]), str(work/name),
                    tag, str(threads), str(steps)], check=True, env=env, timeout=300)


def curves(samples):
    widths = {}
    for threads in sorted({s["threads"] for s in samples}):
        pair = [s for s in samples if s["threads"] == threads]
        widths[str(threads)] = dict(
            train_tps=statistics.median(s["train_tokens"]/s["train_seconds"] for s in pair),
            eval_tps=statistics.median(s["eval_tokens"]/s["eval_seconds"] for s in pair),
            ram_mib=math.ceil(max(s["peak_rss_bytes"] for s in pair)/2**20),
            qualified=all(s["passed"] for s in pair))
    return widths


def measure_model(args):
    """Compare CPU widths for one model, optionally at a known development checkpoint."""
    release, work = args.release.resolve(), args.work.resolve()
    name = args.model
    require(name in read(release / "study.json")["models"], "unknown frozen model")
    require(not args.output.exists(), "benchmark output already exists")
    work.mkdir(parents=True, exist_ok=False)
    areas = prepare_all(release, work, args.objects, [name])
    folder = work / name
    folder.mkdir()
    if args.parent:
        shutil.copyfile(args.parent, folder / "origin.pt")
        require(sha(folder / "origin.pt") == args.parent_sha256, "development checkpoint digest differs")
    else:
        launch(areas, work, name, 4, "origin")

    samples = []
    for threads, repeat in ((4, 0), (8, 0), (16, 0), (16, 1), (8, 1), (4, 1)):
        tag = f"w{threads}-r{repeat}"
        launch(areas, work, name, threads, tag, steps=4)
        sample = read(folder / (tag + ".json"))
        samples.append(sample)
        print(tag, sample["train_tokens"] / sample["train_seconds"], sample["passed"], flush=True)
    require(len({s["origin_state"] for s in samples}) == 1, "initial states differ")
    write(args.output, dict(schema="tide-r3-cpu-model-windows/v1", model=name, binding=areas[name].name,
          release_sha256=sha(release / "release.json"), harness_sha256=sha(__file__),
          parent_sha256=sha(folder / "origin.pt"), origin="checkpoint" if args.parent else "one-update",
          runq_id=os.environ.get("RUNQ_JOB_ID"), threads=curves(samples), samples=samples,
          comparison=dict(seed=2026112001, split="selection", reference_threads=4, atol=ATOL, rtol=RTOL,
                          timeout_per_child_seconds=300)))


def measure(args):
    release = args.release.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    require(not args.output.exists(), "benchmark output already exists")
    areas = prepare_all(release,work,args.objects)
    for name in areas:
        (work/name).mkdir()

    for name in areas:
        launch(areas,work,name,4,"origin")
    models = {}
    for name in areas:
        samples = []
        for threads, repeat in ((4,0),(2,0),(8,0),(8,1),(2,1),(4,1)):
            tag = f"w{threads}-r{repeat}"
            launch(areas,work,name,threads,tag)
            samples.append(read(work/name/(tag+".json")))
        widths = curves(samples)
        spec = read(areas[name]/"spec.json")
        models[name] = dict(batch=samples[0]["batch"], binding=areas[name].name,
                            family=spec["model_family"], threads=widths, samples=samples)
        print(name, widths, flush=True)
    layouts = []
    for parallel, width in ((1,4),(2,2)):
        tag = f"wave-{parallel}x{width}"
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(lambda name: launch(areas,work,name,width,tag), areas))
        layouts.append(dict(workers=parallel, threads_per_worker=width, models=list(areas),
                            wall_seconds=time.monotonic()-start,
                            samples={name:read(work/name/(tag+".json")) for name in areas}))
    artifact = dict(schema="tide-r3-cpu-profiles/v1", source_release=sha(release/"release.json"),
                    harness_sha256=sha(__file__), models=models, layouts=layouts,
                    runtime=next(iter(models.values()))["samples"][0]["runtime"],
                    comparison=dict(atol=ATOL,rtol=RTOL,reference_threads=4, warmup_steps=1,
                                    measurement_steps=MEASURE_STEPS, train_seed=2026112001, split="selection",
                                    timeout_per_child_seconds=300),
                    scope="Measured original global batch, one rank and fixed short development windows. "
                          "Two widths can be compared through the recorded four-thread reference. "
                          "No cross-backend numerical claim or large-batch extrapolation.")
    write(args.output,artifact)


def extend(args):
    """Reuse the original prepared state and reference for the bounded wider Timed follow-up."""
    release, work = args.release.resolve(), args.work.resolve()
    data=read(args.extend)
    require(not args.output.exists() and data["source_release"]==sha(release/"release.json") and
            data["runtime"]==observed_runtime(), "different source release, runtime or existing output")
    name=TIMED
    entry=data["models"][name]
    areas={name:work/"prepared/models"/entry["binding"]}
    for threads,rep in ((16,0),(32,0),(32,1),(16,1)):
        tag=f"w{threads}-r{rep}"
        require(not (work/name/(tag+".json")).exists(),"wide measurement already exists")
        launch(areas,work,name,threads,tag)
        obs=read(work/name/(tag+".json"))
        require(obs["origin_state"]==entry["samples"][0]["origin_state"],"wide trial uses different starting state")
        entry["samples"].append(obs)
    entry["threads"]=curves(entry["samples"])
    data["extension"]=dict(model=name, widths=[16,32], repeats=2, base_profile_sha256=sha(args.extend),
                           driver_sha256=sha(__file__), reason="Eight threads reduced Timed training wall time")
    write(args.output,data)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="_window":
        _,_,area,folder,tag,threads,steps=sys.argv
        trial(Path(area),Path(folder),tag,int(threads),tag=="origin",int(steps))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        for arg in ("release","objects","work","output"):
            p.add_argument("--"+arg,type=Path,required=True)
        p.add_argument("--extend",type=Path,help="extend a completed initial profile with four wider Timed runs")
        p.add_argument("--model", help="measure one frozen model at 4, 8 and 16 threads, twice each")
        p.add_argument("--parent", type=Path, help="start the single-model comparison from this CPU development checkpoint")
        p.add_argument("--parent-sha256", help="expected file digest of --parent")
        args=p.parse_args()
        if (args.parent is None) != (args.parent_sha256 is None) or (args.parent and not args.model):
            p.error("--parent and --parent-sha256 must be supplied together with --model")
        if args.extend and args.model:
            p.error("choose either --extend or --model")
        (measure_model if args.model else extend if args.extend else measure)(args)
