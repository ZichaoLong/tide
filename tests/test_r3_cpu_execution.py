"""Fresh CPU processes train, restart and independently confirm a disposable, article-bounded cohort."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from tide_portable import observed_runtime, pack, sha, write
from tide_worker_profile import admit_restore, compare_contract


def test_new_checkpoint_cannot_relabel_scientific_fields_or_unapproved_width():
    from pilotlab import worker3
    task=dict(model_id="x", model={}, seed=1, cpu_threads=4, batch_size=2, sequence_length=8,
              stream_chunks=4, lr=.01, schedule_tokens=512, source_identity={"id":"original"})
    cp=dict(source_identity=task["source_identity"],contract=worker3.contract(task,"cpu"))
    with pytest.raises(ValueError,match="science contract"):
        compare_contract(cp,{**task,"seed":2},worker3,"cpu")
    with pytest.raises(ValueError,match="restore requires"):
        admit_restore(cp,task,worker3,{"backend":"cpu","threads":12},legacy_backend="cpu")
    with pytest.raises(ValueError,match="cross-backend"):
        admit_restore(cp,task,worker3,{"backend":"npu","threads":4},legacy_backend="cpu")
    source,backend=admit_restore(cp,task,worker3,{"backend":"cpu","threads":4},legacy_backend="cpu")
    assert source["cpu_threads"]==4 and backend=="cpu"



def test_width_change_requires_the_qualified_binding_runtime_and_direction(tmp_path,monkeypatch):
    from pilotlab import worker3
    import tide_worker_profile as execution
    task=dict(model_id="x",model={},seed=5,cpu_threads=4,batch_size=2,sequence_length=8,
              stream_chunks=4,lr=.01,schedule_tokens=128,source_identity={"id":"original"})
    runtime={"python":"fixture"}
    cp=dict(source_identity=task["source_identity"],contract=worker3.contract(task,"cpu"))
    profile={"backend":"cpu","threads":12,"runtime":runtime}
    monkeypatch.setattr(execution,"__file__",str(tmp_path/"worker/profile.py"))
    monkeypatch.setenv("TIDE_R3_THREAD_TRANSITION","1")
    write(tmp_path/"cpu-profiles.json",dict(schema="tide-r3-cpu-profiles/v1",runtime=runtime,
          comparison={"reference_threads":4},models={"x":{"binding":"accepted","batch":2,
          "threads":{"4":{"qualified":True},"12":{"qualified":True}}}}))
    assert admit_restore(cp,task,worker3,profile,binding="accepted",legacy_backend="cpu")[1]=="cpu"
    with pytest.raises(ValueError,match="unqualified"):
        admit_restore(cp,task,worker3,profile,binding="accepted",legacy_backend="cpu",next_batch=4)
    for binding,rt in (("other",runtime),("accepted",{"python":"other"})):
        with pytest.raises(ValueError,match="unqualified"):
            admit_restore(cp,task,worker3,{**profile,"runtime":rt},binding=binding,legacy_backend="cpu")
    cp["execution_profile"]={**profile,"threads":4,"requested_threads":4,"intraop":4,"interop":1}
    with pytest.raises(ValueError,match="runtime differs"):
        admit_restore(cp,task,worker3,{**profile,"runtime":{"python":"other"}},binding="accepted")


def software(release):
    # Use the actual packaged entry point when a release under acceptance is supplied.
    provided=os.environ.get("TIDE_R3_TEST_RELEASE")
    if provided:
        return Path(provided).resolve()
    release.mkdir()
    shutil.copyfile(ROOT/"scripts/tide_efs.py",release/"job.py")
    shutil.copytree(ROOT/"scripts/r3_efs",release/"r3_efs",ignore=shutil.ignore_patterns("__pycache__"))
    worker=release/"worker";worker.mkdir()
    for name in ("tide_portable","tide_batch","tide_efs_checkpoints","tide_calibration_node",
                 "tide_calibration_plan","tide_calibration_products","tide_segmented_worker",
                 "tide_worker_profile","benchmark_tide_data_parallel","tide_cloud_node"):
        shutil.copyfile(ROOT/"scripts"/(name+".py"),worker/(name+".py"))
    shutil.copyfile(ROOT/"pilotlab/runtime_migration3.py",worker/"runtime_migration3.py")
    return release


def test_frozen_cpu_prefix_formal_restart_and_confirmation(tmp_path):
    import torch
    from test_pilot_worker3 import task_spec
    from test_pilot_data3 import write_source
    from pilotlab.data3 import prepare
    from pilotlab import runtime_migration3 as migration
    if observed_runtime()!=migration.SOURCE:
        pytest.skip("actual production CPU stack required for frozen end-to-end admission")
    rel=software(tmp_path/"release")
    data=tmp_path/"data"
    prepare(write_source(tmp_path/"corpus"),data)
    t=task_spec(data,seed=2026112011,id="mini-s2",device="npu:0",cpu_threads=4,
                target_tokens=480,stream_chunks=5,sequence_length=8,batch_size=2,schedule_tokens=512)
    runtime=observed_runtime()
    t["source_identity"].update(python_version=runtime["python"],
                                runtime_packages={k:v for k,v in runtime.items() if k!="python"})
    init=ROOT/"pilotlab/__init__.py"
    t["source_identity"]["source_files"][str(init)]=sha(init)
    request=tmp_path/"request.json";write(request,t)
    aid=tmp_path/"attempt";area=aid/"models"/"mini";area.mkdir(parents=True)
    pack(area/"frozen",[request],data)
    def case(kind,start,end,batch,milestones):
        return dict(kind=kind,start=start,target=end,batch=batch,milestones=milestones,
                    eval_tokens=16,milestone_eval_tokens=16,ranks=1,task=t["id"])
    spec=dict(model=t["model_id"],formal_sha256="mini-formal",tasks={t["id"]:t},
              cases={"prefix":case("prefix",0,160,2,[160]),
                     "formal":{**case("formal",160,480,4,[320,480]),"prefix_case":"prefix"}},
              deadline=None,cloud_runtime=migration.TARGET)
    write(area/"spec.json",spec)
    write(area/"plan.json",{**spec,"tasks":{t["id"]:sha(request)},"freeze_sha256":sha(area/"frozen/freeze.json")})
    digest=sha(area/"plan.json")
    allocation=tmp_path/"allocation.json"
    write(allocation,dict(name="offline-test",site="local-cpu",host=socket.gethostname()))
    env={**os.environ,"MAFLOW_RUN":"offline-test","RUNQ_JOB_ID":"37","RUNQ_DEVICE":"cpu",
         "TIDE_R3_SITE":"local-cpu","TIDE_EFS_ALLOCATION":str(allocation),"OPENBLAS_NUM_THREADS":"1",
         "TORCH_DEVICE_BACKEND_AUTOLOAD":"0","ASCEND_RT_VISIBLE_DEVICES":"-1",
         "PYTHONPATH":os.pathsep.join(map(str,[rel/"worker",rel])),"PYTHONDONTWRITEBYTECODE":"1"}
    reports=[]
    def child(args,base,width,expect=True):

        write(base.parents[1]/"task.json",dict(backend="cpu",threads=width))
        e={**env,"RUNQ_THREADS":str(width),"OMP_NUM_THREADS":str(width),"MKL_NUM_THREADS":str(width)}
        if expect and os.environ.get("TIDE_R3_TEST_QUEUE")=="1":
            from types import SimpleNamespace
            from r3_efs.dispatch import AccountQueue
            qenv={**e,"TIDE_EFS_STATIC":"0","MAFLOW_WORK":str(tmp_path)}
            queue=AccountQueue(rel,tmp_path,qenv,None)
            token="fixture-"+uuid.uuid4().hex
            claim=SimpleNamespace(token=token)
            folder=tmp_path/"submitted"/token
            folder.mkdir(parents=True)
            w=dict(site="local-cpu",world=1,backend="cpu",threads=width,ram_mib=1024,order=0,
                   estimated_seconds=30)
            cmd=[sys.executable,"-B",*map(str,args)]
            queue.submit(w,claim,[cmd],["cpu"],[],folder)
            deadline=time.monotonic()+120
            try:
                while time.monotonic()<deadline:
                    rec=queue.call("show",token)
                    if rec["state"] in ("failed","blocked","cancelled","unconfirmed","completed"):
                        log=folder/"rank-0.log"
                        assert rec["state"]=="completed",(rec.get("reason"),log.read_text()[-4000:] if log.exists() else rec)
                        assert "_group" in rec["argv"] and rec["original_request"]["threads"]["cpu"]==width
                        reports.append({"job":rec["id"],"key":token,"threads":width,"state":rec["state"],
                                        "group_entry":rec["argv"][-2],"backend":rec["backend"]})
                        return
                    time.sleep(.5)
                pytest.fail("the bounded fixture did not finish in the account CPU queue")
            finally:
                rec=queue.call("show",token)
                if rec["state"] not in ("failed","blocked","cancelled","unconfirmed","completed"):
                    queue.call("cancel",token)
        p=subprocess.run([sys.executable,"-B",*map(str,args)],env=e,text=True,cwd=tmp_path,
                         capture_output=True,timeout=120)
        if expect: assert p.returncode==0,p.stderr
        else: assert p.returncode!=0
        return p
    def train(base,name,width,g,limit,expect=True):
        return child([rel/"job.py","_rank",base,digest,name,0,g,limit],base,width,expect)
    train(area,"prefix",3,1,160)
    other=tmp_path/"uninterrupted"/"models"/"mini"
    shutil.copytree(area,other)
    train(other,"formal",3,1,480)
    train(area,"formal",3,1,320)
    failed=train(area,"formal",7,2,480,False)
    assert "restore requires producing width 3" in failed.stderr
    train(area,"formal",3,3,480)
    def endpoint_cp(base):
        rec=json.loads((base/"out/formal/resume.json").read_bytes())
        return torch.load(rec["ranks"][0]["path"],weights_only=False,map_location="cpu")
    cp,end=endpoint_cp(area),endpoint_cp(other)
    assert cp["tokens"]==480 and cp["state_sha256"]==end["state_sha256"]
    assert cp["execution_profile"]["threads"]==cp["execution_profile"]["intraop"]==3
    assert cp["predecessor_sha256"] and cp["execution_profile"]["backend"]=="cpu"
    confirmation=tmp_path/"confirmation.json"
    script="""
from pathlib import Path
import math,sys
from tide_calibration_node import endpoint
from tide_calibration_products import confirm_endpoint
area,out=map(Path,sys.argv[1:])
r=endpoint(area,'formal',480)
p={'case':'formal','tokens':480,'seed':2026112011,'plan':r['plan'],'binding':area.name,
   'checkpoint_sha256':[row['sha256'] for row in r['checkpoints']]}
assert r['chip_hours']==r['peak_mib']==0 and r['peak_ram_mib']>0 and r['backend']=='cpu'
confirm_endpoint(area,p,'tiny-transformer','miniature-seal','mini-test',out,formal_tokens=480,
                 evaluation_tokens=16,account=False,deadline=math.inf)
"""
    script="import sys; sys.path[:0]="+repr([str(rel/"worker"),str(rel)])+"\n"+script
    child(["-c",script,area,confirmation],area,7)
    result=json.loads(confirmation.read_bytes())
    assert result["execution_profile"]["threads"]==7 and result["chip"] is None
    assert result["confirmation"]["split"]=="confirmation" and result["confirmation"]["tokens"]==16
    assert result["finite_parameters"] and result["causality"]["within_tolerance"]
    done=json.loads((area/"out/formal/done-0.json").read_bytes())
    def usage(receipt):
        cpu=receipt["process_cpu_seconds"]
        wall=receipt["process_wall_seconds"]
        assert cpu>0 and wall>0
        assert receipt["mean_cpu_cores"]==pytest.approx(cpu/wall)
        assert receipt["memory"]["cpu_rss_peak_bytes"]>0
        return {key:receipt[key] for key in ("process_cpu_seconds","process_wall_seconds","mean_cpu_cores","memory")}
    rank_usage,confirmation_usage=usage(done),usage(result)
    missing=child([rel/"job.py","_held",area,"missing","tiny-transformer","mini"],area,7,False)
    assert "list.json" in missing.stderr
    if reports:
        assert len(reports)==5
        proof=os.environ.get("TIDE_R3_TEST_EVIDENCE")
        if proof:
            path=Path(proof)
            assert not path.exists()
            archive=os.environ.get("TIDE_R3_TEST_ARCHIVE")
            write(path,dict(schema="tide-r3-cpu-execution-acceptance/v1",
                  scope="Synthetic toy articles; dispatched to real account CPU queue via packaged _group and _rank. "
                        "Held replay uses the common evaluator with a miniature sealed endpoint; production gate rejects missing seal.",
                  release=sha(rel/"release.json") if (rel/"release.json").is_file() else None,
                  archive_sha256=sha(archive) if archive else None,
                  job_entry_sha256=sha(rel/"job.py"), source=sha(rel/"worker/tide_segmented_worker.py"),
                  source_programs={name:sha(ROOT/"scripts"/(name+".py")) for name in
                                   ("tide_segmented_worker","tide_calibration_products","tide_worker_profile")},
                  packaged_programs={name:sha(rel/"worker"/(name+".py")) for name in
                                     ("tide_segmented_worker","tide_calibration_products","tide_worker_profile")},
                  test_sha256=sha(__file__),
                  account_runq=subprocess.check_output(["runq","--version"],text=True).strip(),
                  account_jobs=reports, final_state_sha256=cp["state_sha256"], uninterrupted_state_sha256=end["state_sha256"],
                  unauthorized_width_rejected=True, missing_seal_rejected=True,
                  cpu_profile=cp["execution_profile"], confirmation_profile=result["execution_profile"],
                  rank_usage=rank_usage, confirmation_usage=confirmation_usage,
                  selection_coverage=result["coverage"], confirmation=result["confirmation"],
                  causality_passed=result["causality"]["within_tolerance"],observed_at=time.time()))
