"""Exercise the packaged public CLI, real claim and account dispatcher with an isolated toy study."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from tide_portable import observed_runtime, pack, read, sha, write
from tide_calibration_plan import raw


def miniature(root, source):
    from pilotlab.data3 import prepare
    from pilotlab.runtime_migration3 import TARGET
    from test_pilot_data3 import write_source
    from test_pilot_worker3 import task_spec

    release=root/"releases"/"toy"
    release.mkdir(parents=True)
    for name in ("job.py","results.py","checkpoints.py","FIELD-GUIDE.md"):
        shutil.copyfile(source/name,release/name)
    for name in ("r3_efs","worker"):
        shutil.copytree(source/name,release/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    data=root/"data"
    prepare(write_source(root/"corpus"),data)
    tokens,batch=2**20,512
    model="fixture-node-tiny"
    runtime=observed_runtime()
    task=task_spec(data,id="miniature-prefix",model_id=model,model=dict(family="transformer",d=8,layers=1,
                   heads=1,ffn_width=16,window=16),device="npu:0",seed=2026112011,cpu_threads=4,batch_size=batch,
                   sequence_length=8,stream_chunks=2,target_tokens=tokens,schedule_tokens=tokens)
    init=ROOT/"pilotlab/__init__.py"
    task["source_identity"]["source_files"][str(init)]=sha(init)
    task["source_identity"].update(python_version=runtime["python"],
                    runtime_packages={k:v for k,v in runtime.items() if k!="python"})
    task_file=root/"request.json"
    write(task_file,task)
    base=release/"payload/bases/miniature"
    manifest=pack(base,[task_file],data)
    manifest["files"].pop("tasks/"+task["id"]+".json")
    manifest.pop("tasks")
    manifest["schema"]="tide-cloud-base/v1"
    write(base/"base.json",manifest)
    # Let the normal code hydrate one of its verified inputs from the mounted object directory.
    h=manifest["files"]["data/manifest.json"]["sha256"]
    objects=root/"objects/sha256"
    objects.mkdir(parents=True)
    (base/"data/manifest.json").rename(objects/h)
    write(release/"objects.json",{h:dict(roles=["data"],size=(objects/h).stat().st_size)})
    case=dict(kind="prefix",start=0,target=tokens,milestones=[tokens],eval_tokens=16,milestone_eval_tokens=16,
              batch=batch,ranks=1,threads=4,ram_mib=1024,hbm_mib=0,task=task["id"])
    cases={"s2-prefix":case,**{f"s{seed}-g{batch}r1":dict(case,kind="development") for seed in (0,1)}}
    spec=dict(model=model,model_family="transformer",source="miniature",source_manifest=sha(base/"base.json"),
              original_batch=batch,formal_sha256=sha(task_file),candidates=[],tasks={task["id"]:task},cases=cases,
              cloud_runtime=TARGET,deadline=None)
    b=hashlib.sha256(raw(spec)).hexdigest()
    (release/"specs").mkdir()
    (release/"specs"/(b+".json")).write_bytes(raw(spec))
    name=f"seg/{b}/s2-prefix@{tokens}"
    write(release/"study.json",dict(models={model:dict(binding=b,formal=True,parents={},family="transformer",
                       legacy_hours=.01,candidates=[])},native={},completed={},endpoints={},paused={},priority={},deadline=None))
    write(release/"policy.json",dict(models={model:dict(remaining_hours=.01,full_hours=.01)}))
    write(release/"owners.json",{model:"local-cpu"})
    write(release/"planning-rates.json",{model:dict(backend="cpu",train_tps=60000,eval_tps=100000)})
    write(release/"cpu-profiles.json",dict(models={}))
    policy=read(source/"execution-policy.json")
    policy["sites"]["local-cpu"].update(default_threads=3,thread_budget=3,worker_limit=1)
    write(release/"execution-policy.json",policy)
    for filename,body in (("model-manifest",{}),("stage-a-report",{}),("control-catalog",dict(matches=[]))):
        write(release/"campaign/campaign"/(filename+".json"),body)
    row=dict(task=name,model=model,stage="prefix",state="ready",threads_per_rank=4,
             batch=batch,ranks=1,ram_mib_per_rank=1024,hbm_mib_per_rank=0,target_tokens=tokens,remaining_train_tokens=tokens,
             eval_tokens=16,hours=.01,rate_basis="fixture",dependency="fixture")
    with (release/"baseline-tasks.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    files={str(p.relative_to(release)):dict(size=p.stat().st_size,sha256=sha(p)) for p in release.rglob("*") if p.is_file()}
    write(release/"release.json",dict(schema="tide-r3-efs/v5",production="disposable-cli-fixture",files=files,summary={}))
    run=root/"runs"/"toy"
    write(run/"manifest.json",dict(schema="tide-r3-efs-run/v5",release=sha(release/"release.json"),
                                  production="disposable-cli-fixture",deadline=None))
    return release,run,name


@pytest.mark.skipif(os.environ.get("TIDE_R3_TEST_QUEUE")!="1" or not os.environ.get("TIDE_R3_TEST_RELEASE"),
                    reason="optional bounded integration with an installed account runq and an unpacked release")
def test_published_node_claims_and_adjudicates_cpu_attempt(tmp_path):
    source=Path(os.environ["TIDE_R3_TEST_RELEASE"]).resolve(strict=True)
    rel,run,name=miniature(tmp_path,source)
    env={**os.environ,"TORCH_DEVICE_BACKEND_AUTOLOAD":"0","ASCEND_RT_VISIBLE_DEVICES":"-1",
         "OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
    argv=[sys.executable,"-B",str(rel/"job.py"),"--run-dir",str(run),"--role","local-cpu"]
    def cli(*args,timeout=120):
        result=subprocess.run([*argv,*args],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=timeout)
        assert result.returncode==0,(result.stdout+result.stderr)[-6000:]
        return result.stdout
    cli("--init")
    assert json.loads(cli("--verify"))["objects_verified"]==1
    restarted=os.environ.get("TIDE_R3_TEST_RESTART")=="1"
    continuity=None
    tokens_before_exit=None
    try:
        if restarted:
            with (tmp_path/"first-controller.log").open("w") as log:
                first=subprocess.Popen([*argv,"--task",name,"--idle-exit","10"],cwd=tmp_path,env=env,
                                       stdout=log,stderr=subprocess.STDOUT)
                try:
                    deadline=time.monotonic()+70
                    while time.monotonic()<deadline and first.poll() is None:
                        progress=next((run/"checkpoints/attempts").glob("*/models/*/out/s2-prefix/progress-0.json"),None)
                        if progress and 0<read(progress)["tokens"]<2**20:
                            token=progress.parents[4].name
                            before=json.loads(subprocess.check_output(["runq","--json","show",token],text=True))
                            if before["state"]=="running":
                                break
                        time.sleep(.15)
                    else:
                        pytest.fail("the first controller did not publish an in-flight CPU rank: "+
                                    (tmp_path/"first-controller.log").read_text()[-4000:])
                    tokens_before_exit=read(progress)["tokens"]
                    first.terminate()
                    assert first.wait(timeout=15)==0
                    after=json.loads(subprocess.check_output(["runq","--json","show",token],text=True))
                    assert after["state"]=="running"
                    identity=("id","pid","ticks","generation")
                    continuity={k:before[k] for k in identity}
                    assert continuity=={k:after[k] for k in identity}
                    live=Path(f"/proc/{after['pid']}/stat").read_text().rsplit(")",1)[1].split()
                    assert int(live[19])==after["ticks"]
                finally:
                    if first.poll() is None:
                        first.kill()
                        first.wait(timeout=10)
        # Also permit auditing a package that waits for the former owner's 120 s lease.
        cli("--task",name,"--idle-exit","10",timeout=195 if restarted else 120)
        key=hashlib.sha256(name.encode()).hexdigest()
        path=run/"results/accepted"/(key+".json")
        accepted=read(path)
        product=accepted["product"]
        end=product["endpoint"]
        rank=product["records"]["done-0.json"]
        assert (accepted["generation"],end["tokens"],end["backend"],end["chip_hours"])==(1,2**20,"cpu",0)
        assert rank["execution_profile"]["threads"]==rank["execution_profile"]["intraop"]==3
        assert rank["steps"]==256 and end["peak_ram_mib"]>0
        queue=json.loads(subprocess.check_output(["runq","--json","show",product["attempt"]],text=True))
        assert queue["state"]=="completed" and queue["backend"]=="cpu" and "_group" in queue["argv"]
        assert read(run/"state/tasks"/key/"1/site.json")["site"]=="local-cpu"
        packet=tmp_path/"transfer.json.gz"
        assert json.loads(cli("--exchange-export",str(packet)))["sent"]==1
        cli("--task",name,"--idle-exit","10")
        assert read(path)==accepted and not (run/"state/tasks"/key/"2").exists()
        states=sorted(read(f)["reason"] for f in (run/"results/sessions").glob("*/status.json"))
        assert states==["selected_task_terminal"]*2+(["stopped"] if restarted else [])
        if continuity:
            assert {k:queue[k] for k in continuity}==continuity and product["attempt"]==token
            assert 0<tokens_before_exit<end["tokens"]
        proof=os.environ.get("TIDE_R3_NODE_EVIDENCE")
        if proof:
            dest=Path(proof)
            assert not dest.exists()
            programs={"job.py":"tide_efs.py","r3_efs/node.py":"r3_efs/node.py","r3_efs/dispatch.py":"r3_efs/dispatch.py",
                      "worker/tide_worker_profile.py":"tide_worker_profile.py","worker/tide_segmented_worker.py":"tide_segmented_worker.py"}
            archive=os.environ.get("TIDE_R3_TEST_ARCHIVE")
            decisions_seconds=(run/"state/tasks"/key/"1/decision.json").stat().st_mtime-queue["finished"]
            write(dest,dict(schema="tide-r3-cpu-node-acceptance/v1",release=sha(source/"release.json"),
                  archive_sha256=sha(archive) if archive else None,
                  source_programs={name:sha(ROOT/"scripts"/file) for name,file in programs.items()},
                  packaged_programs={name:sha(source/name) for name in programs},test_sha256=sha(__file__),
                  fixture_release=sha(rel/"release.json"),scope="Original packaged CLI, scheduler and workers, isolated toy Transformer and synthetic articles.",
                  cli=["--init","--verify","--task","--exchange-export","--task"],account_runq=subprocess.check_output(
                  ["runq","--version"],text=True).strip(),account_job=queue["id"],state=queue["state"],
                  generation=accepted["generation"],site="local-cpu",execution_profile=rank["execution_profile"],
                  tokens=end["tokens"],steps=rank["steps"],selection_tokens=end["selection_tokens"],
                  parameters=end["checkpoints"][0]["parameters"],exported_events=1,second_submission=False,
                  worker_before_and_after_first_controller_exit=continuity,
                  tokens_when_first_controller_was_stopped=tokens_before_exit,
                  seconds_from_worker_finish_to_decision=decisions_seconds,
                  peak_ram_mib=end["peak_ram_mib"],cpu_seconds=rank["process_cpu_seconds"],
                  wall_seconds=rank["process_wall_seconds"],session_exits=states))
    finally:
        for folder in (run/"checkpoints/attempts").glob("*"):
            record=subprocess.run(["runq","--json","show",folder.name],capture_output=True,text=True)
            if record.returncode==0 and json.loads(record.stdout)["state"] not in {"completed","failed","cancelled","blocked","unconfirmed"}:
                subprocess.run(["runq","--json","cancel",folder.name],check=True,capture_output=True)
