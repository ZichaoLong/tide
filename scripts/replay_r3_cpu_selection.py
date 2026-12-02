"""Reevaluate archived NPU selection endpoints on the frozen local CPU stack."""
import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from tide_calibration_node import prepare
from tide_portable import Frozen, module_binding, observed_runtime, read, require, sha, write

# Each endpoint is in the frozen v4 inventory. Both controls are protocol matches of the Timed subject.
CASES = {
    "multiscale_settle-d256-k-singleton7-cad34be170":"s0-g2r1@1179648",
    "low-activity-multiscale_timed-checkerboard-n16-d128-k2-7e9e9f80f5":"s0-prefix@1048576",
    "control-transformer-268e2080edd7d515":"s0-g2r1@1179648",
    "control-moe-0e8d51937ed46096":"s0-prefix@1048576",
}
ATOL, RTOL = 1e-5, 1e-4


def replay(root):
    import torch
    info=read(root/"input.json")
    area=Path(info["area"])
    frozen=Frozen(area/"frozen")
    sys.path[:0]=[str(frozen.directory/"source"),str(frozen.directory/"foundation/src")]
    from pilotlab import worker3 as w, worker, data3
    from pilotlab.models3 import build_model
    rec=info["endpoint"]
    part=rec["checkpoints"][0]
    plan=read(area/"plan.json")
    case=plan["cases"][rec["case"]]
    task,_=frozen.request(case["task"],plan["tasks"][case["task"]])
    with ExitStack() as stack:
        for module in (w,data3):
            stack.enter_context(module_binding(module,"Path",frozen.path))
        w.validate_source_identity(task,frozen.directory/"data")
        cp=w._read_checkpoint(root/"origin.pt",part["sha256"])
        require(cp["contract"]==w.contract({**task,"batch_size":case["batch"]},"npu")
                and cp["task_id"]==case["task"] and cp["source_identity"]==task["source_identity"]
                and cp["tokens"]==rec["tokens"] and cp["steps"]==rec["steps"]
                and worker.digest_tree(cp["model"])==part["parameters"],"archived endpoint differs from recipe")
        dev=w.initialize("cpu",task)
        store=data3.DocumentStore3(frozen.directory/"data")
        model=build_model(task["model"],store.vocab_size,task.get("init_recipe","default")).to(dev)
        model.load_state_dict(cp["model"],strict=True)
        del cp
        ev=w.evaluate(model,store,task,dev,math.inf,tokens=rec["selection_tokens"])
        require(ev["split"]=="selection" and ev["tokens"]==rec["selection_tokens"] and ev["status"]=="completed",
                "incomplete CPU verification")
        result=dict(model=plan["model"],binding=area.name,case=rec["case"],tokens=rec["tokens"],
                    eval_tokens=ev["tokens"],seed=rec["seed"],parameters=part["parameters"],
                    checkpoint=part["sha256"],target_runs=rec["runq"],schema_source=info["source_release"],
                    original_batch=task["batch_size"],training_batch=case["batch"],cpu_threads=torch.get_num_threads(),
                    npu_nll=rec["nll"],cpu_nll=ev["nll"],absolute_error=abs(rec["nll"]-ev["nll"]),
                    within_tolerance=math.isclose(rec["nll"],ev["nll"],rel_tol=RTOL,abs_tol=ATOL),
                    cpu_runtime=observed_runtime(),cpu_seconds=ev["seconds"])
        write(root/"result.json",result)


def compare(args):
    release=args.release.resolve()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=False)
    require(not args.output.exists(),"output already exists")
    study=read(release/"study.json")
    source=sha(release/"release.json")
    inputs={h:args.objects.resolve()/h for h,r in read(release/"objects.json").items() if "data" in r["roles"]}
    matches=read(release/"campaign/campaign/control-catalog.json")["matches"]
    subset=[r for r in matches if r["subject_id"] in CASES and r["control_id"] in CASES and r["qualified"]]
    with tarfile.open(args.archive,mode="r:") as archive:
        members={m.name.rsplit("/",1)[-1]:m for m in archive if m.isfile() and "/objects/sha256/" in "/"+m.name}
        for mid,case in CASES.items():
            b,p=next((b,entries[case]) for b,entries in study["endpoints"].items()
                     if case in entries and entries[case]["endpoint"]["model"]==mid)
            rec=p["endpoint"]
            spec=read(release/"specs"/(b+".json"))
            area=prepare(release,None,work/"prepared",spec,b,release/"worker",local_inputs=inputs)
            root=work/mid; root.mkdir()
            h=rec["checkpoints"][0]["sha256"]
            with archive.extractfile(members[h]) as rd, (root/"origin.pt").open("xb") as wr:
                shutil.copyfileobj(rd,wr)
            write(root/"input.json",dict(area=str(area),endpoint=rec,source_release=source))
    env={**os.environ,"TORCH_DEVICE_BACKEND_AUTOLOAD":"0","ASCEND_RT_VISIBLE_DEVICES":"-1",
         "ASCEND_VISIBLE_DEVICES":"-1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1"}
    for mid in CASES:
        subprocess.run([sys.executable,"-B",__file__,"_replay",str(work/mid)],check=True,env=env,timeout=600)
        print(mid,read(work/mid/"result.json")["absolute_error"],flush=True)
    write(args.output,dict(schema="tide-r3-cpu-npu-selection/v1",source_release=source,harness_sha256=sha(__file__),
                           atol=ATOL,rtol=RTOL,matches=subset,results=[read(work/m/"result.json") for m in CASES],
                           scope="CPU reevaluation of unchanged final weights on the same development split and windows. "
                                 "The archive supplies the observed target NPU NLL. No optimizer replay or held-out use."))


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="_replay":
        replay(Path(sys.argv[2]))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        for field in ("release","objects","archive","work","output"):
            p.add_argument("--"+field,type=Path,required=True)
        compare(p.parse_args())
