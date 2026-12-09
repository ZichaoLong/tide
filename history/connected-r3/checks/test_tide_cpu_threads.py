import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from tide_cloud_allocation import PREFIX, wire
from tide_cloud_controller import cpu_routes
from tide_cloud_submit import resource_args
from tide_completion_plan import LOCAL, cpu_times
from tide_cpu_rollout import restart_route, slow_workers, verified_policy
from tide_cpu_thread_probe import paired_result, quality_limits


def arm(name, seconds):
    return dict(arm=name,case="f",attempt="original",seed=1,job="worker",state="completed",
                initial_parameters="initial",final_parameters="weights",
                env=dict(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
                steps=[dict(step=i,tokens=256*i,seconds=seconds,loss=5.,grad_norm=1.) for i in range(1,4)])


def test_policy_requires_same_final_weights_and_verified_production_binding(tmp_path):
    a,b=arm("inherited",16),arm("bounded",4)
    a["state_sha256"]="state"
    b.update(original_state_sha256="state",state_sha256="state",components={"model":"weights"},original_components={"model":"weights"})
    evidence=dict(arms=dict(inherited=a,bounded=b),production_sha256="production",original_attempt="original",probe_sha256="source")
    evidence["comparison"]=paired_result(evidence["arms"])
    assert evidence["comparison"]["speedup"]==4
    objects={}
    class Store:
        def head(self,key): return key in objects
        def get_bytes(self,key,expected=None):
            if expected:
                assert hashlib.sha256(objects[key]).hexdigest()==expected
            return objects[key]
    store=Store()
    folder=PREFIX+"/cpu-thread-probes/source/endpoint"
    key=folder+"/result.json"
    origin=PREFIX+"/attempts/original/"
    objects[origin+"result.json"]=wire(dict(task_sha256="f",checkpoint=dict(sha256="file",state_sha256="state")))
    objects[origin+"steps.jsonl"]=b"".join(wire(row) for row in a["steps"])
    objects[folder+"/request.json"]=wire(dict(plan=dict(probe_sha256="source",attempt="original",native_endpoint=dict(
        result_sha256=hashlib.sha256(objects[origin+"result.json"]).hexdigest(),checkpoint_sha256="file",
        log_sha256=hashlib.sha256(objects[origin+"steps.jsonl"]).hexdigest()))))
    objects[key]=wire(evidence)
    sha=hashlib.sha256(objects[key]).hexdigest()
    policy=dict(schema="tide-r3-cpu-thread-policy/v1",production_sha256="production",key=key,evidence_sha256=sha)
    objects[PREFIX+"/control/cpu-thread-policy.json"]=wire(policy)
    state=dict(production_sha256="production",attempts={"original":dict(fingerprint="f",backend="cpu")})
    assert verified_policy(tmp_path,state,store)==sha
    with pytest.raises(ValueError,match="campaign"):
        verified_policy(tmp_path,{**state,"production_sha256":"different"},store)
    b["final_parameters"]="other"
    assert paired_result(evidence["arms"])["state"]=="measured"
    b["final_parameters"]="weights"
    b["components"]["optimizer"]="new"
    b["original_components"]["optimizer"]="old"
    assert paired_result(evidence["arms"])["state"]=="measured"


def test_finite_quality_screen_requires_fixed_documents_discrete_state_and_small_weight_distance():
    a,b=arm("inherited",12),arm("bounded",3)
    for entry in (a,b):
        base=entry["steps"][0]
        entry["steps"]=[{**base,"step":i,"tokens":256*i} for i in range(1,17)]
    a["state_sha256"]="old"
    b.update(final_parameters="new",original_state_sha256="old",state_sha256="new",quality_limits=quality_limits(),
             components={k:"same" for k in ("rng","stream","tokens","steps")},weight_distance=dict(relative_l2=1e-7,max_absolute=1e-6))
    b["original_components"]=dict(b["components"])
    b["selection"]={k:dict(status="completed",tokens=16384,split="selection",nll=n)
                    for k,n in (("inherited",8.),("bounded",8.0001))}
    assert paired_result(dict(inherited=a,bounded=b))["state"]=="passed_numerical_screen"
    b["components"]["rng"]="drift"
    assert paired_result(dict(inherited=a,bounded=b))["state"]=="measured"
    b["components"]["rng"]="same"
    b["selection"]["bounded"]["nll"]+=0.1
    assert paired_result(dict(inherited=a,bounded=b))["state"]=="measured"


def test_only_new_verified_cpu_descriptor_changes_runq_environment():
    base=dict(backend="cpu",threads=4,ram_mib=4096,priority=5,attempt="unique")
    assert "--env" not in resource_args(base)
    bounded=resource_args({**base,"cpu_thread_policy":"a"*64})
    assert [bounded[i+1] for i,v in enumerate(bounded) if v=="--env"]==[
        "OMP_NUM_THREADS=4","MKL_NUM_THREADS=4","OPENBLAS_NUM_THREADS=1","TORCH_DEVICE_BACKEND_AUTOLOAD=0"]
    for update in ({"threads":8},{"backend":"npu"},{"cpu_thread_policy":"x"}):
        with pytest.raises(ValueError):
            resource_args({**base,"cpu_thread_policy":"a"*64,**update})


def test_queued_cloud_cpu_restart_prices_all_queued_npu_and_cpu_requests(monkeypatch):
    from tide_cloud_submit import cpu_pin_room
    monkeypatch.setattr("os.sched_getaffinity",lambda pid:set(range(16)))
    def job(device):
        return dict(state="queued",request=dict(allowed=[device],threads={device:4},ram={device:1000}))
    data=dict(limits=dict(threads=16,cpu=1,ram=5000),requested_threads=8,available_ram_bytes=2500,
              committed_ram_bytes=3000,jobs=[job("cpu"),job("npu")])
    assert cpu_pin_room(data)
    data["requested_threads"]+=1
    assert not cpu_pin_room(data)
    data["requested_threads"]-=1
    data["committed_ram_bytes"]+=1
    assert not cpu_pin_room(data)


def test_checkpoint_retry_waits_for_native_receipt_and_uses_the_original_allocation():
    c=dict(status="dispatched",fingerprint="f",job="cloud",row={"threads":4})
    change={"parent":dict(fingerprint="f",job="cloud",allocation="original")}
    r=dict(id="b",phase="b",backend="cpu",fingerprint="f",threads=4,ram_mib=4096,
           resume={"steps":16},prior_results=["/archive/parent/result.json"])
    assert not restart_route(r,change,{"parent":c})
    c["status"]="interrupted"
    fresh=dict(id="x",phase="b",backend="cpu",fingerprint="new",threads=4,ram_mib=4096)
    spare={"cloud":[1,8,8000]}
    assert cpu_routes([fresh],{"cloud":{"ready":True,"id":"original"}},{},set(),spare,restarts=change,attempts={"parent":c})==([],[fresh])
    rows,local=cpu_routes([r],{"cloud":{"ready":True,"id":"original"}}, {},set(),{},{"f":LOCAL},1,change,{"parent":c})
    assert not local and rows[0]["cpu_pilot_job"]=="cloud" and rows[0]["thread_restart_from"]=="parent"
    assert cpu_routes([r],{"cloud":{"ready":False,"id":"original"}}, {},set(),restarts=change,attempts={"parent":c})==([],[])
    assert cpu_routes([r],{"cloud":{"ready":True,"id":"replacement"}}, {},set(),restarts=change,attempts={"parent":c})==([],[r])
    assert not restart_route({**r,"prior_results":["/archive/other/result.json"]},change,{"parent":c})
    running=dict(phase="b",backend="cpu",state="running",attempt="parent",speed_source="live_attempt_wall",hours=500,
                 last_window=dict(finite=True,checkpoint_steps=16,cumulative_wall_seconds=150))
    c["status"]="dispatched"
    assert slow_workers({"tasks":[running]},{"parent":c},{"f"})==[]
    assert slow_workers({"tasks":[running]},{"parent":c},set())==[running]
    tail={**running,"hours":24}
    assert slow_workers({"tasks":[tail]},{"parent":c},set())==[]
    assert slow_workers({"tasks":[tail]},{"parent":c},set(),["f"])==[tail]
    c["row"]["cpu_thread_policy"]="policy"
    assert slow_workers({"tasks":[running]},{"parent":c},set())==[]


def test_new_cpu_attempt_never_uses_inherited_thread_throughput():
    row=dict(model="m",phase="b",backend="cpu",site="cloud",batch=2,remaining_tokens=360000)
    slow={**row,"id":"slow","speed_source":"live_attempt_wall","tokens_per_second":2,
          "last_window":{"cumulative_wall_seconds":300}}
    new={**row,"id":"new","speed_source":"frozen_request_estimate","cpu_thread_policy":"p","hours":50}
    pool={("cloud","cpu"):2,(LOCAL,"cpu"):1}
    refs={"m":(0,0,[(2,100)])}
    cpu_times([slow,new],refs,pool,"p")
    assert slow["site_hours"]["cloud"]==50 and new["hours"] is None and "cloud" not in new["site_hours"]
    measured={**slow,"id":"measured","cpu_thread_policy":"p","tokens_per_second":40}
    cpu_times([slow,measured,new],refs,pool,"p")
    assert new["hours"]==2.5 and new["site_hours"][LOCAL]==1


def test_native_successor_requires_its_own_runq_environment_and_real_updates(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import tide_cpu_rollout as rollout
    key="new"
    env=dict(RUNQ_JOB_ID="18",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    sample=dict(steps=3,step=20,finite=True,tokens_per_second=10,cumulative_wall_seconds=250,cpu_environment=env)
    monkeypatch.setattr(rollout,"sample_cloud",lambda *args,**kw:{key:sample})
    monkeypatch.setattr(rollout,"resumed_first_update",lambda *args:dict(attempt=key,steps=17,from_steps=16,sha256="first"))
    node=dict(prefix="project",queue=dict(tasks=[dict(key=key,id=19,state="running")]))
    claim=dict(attempt=key,task="f",row=dict(cpu_thread_policy="policy",thread_restart_from="parent"))
    east=SimpleNamespace(put_file=lambda *args,**kw:None)
    with pytest.raises(ValueError,match="environment"):
        rollout.verify_successor(tmp_path,east,None,node,claim,{"old_rate":2})
    env["RUNQ_JOB_ID"]="19"
    result=rollout.verify_successor(tmp_path,east,None,node,claim,{"old_rate":2})
    assert result["observed_speedup"]==5 and result["first_update"]["runq_id"]==19


def test_one_expensive_shape_does_not_hold_other_checkpointed_shapes(tmp_path):
    from types import SimpleNamespace
    from tide_cpu_rollout import CloudCpuRollout
    from tide_portable import write
    task=tmp_path/"old.json"
    write(task,dict(model_id="slow-shape",batch_size=2))
    claims={k:dict(row=dict(threads=4,path=str(task)),fingerprint=k,status="dispatched",task=k) for k in ("old","same","other")}
    claims["old"]["status"]="interrupted"
    moves={"old":dict(job="node",allocation="node-id",policy="p",fingerprint="old",verified_at=1.,observed_speedup=1.1)}
    state=dict(attempts=claims,cloud_cpu_thread_restarts=moves,drained={},accepted={})
    submitted=[]
    ctl=SimpleNamespace(area=tmp_path,state=state,local_policy=None,east=SimpleNamespace(put_file=lambda *args,**kw:None),
                        background=SimpleNamespace(submit=lambda fn,*args,**kw:submitted.append(args[2])))
    node=dict(id="node-id",name="node",ready=True,queue=dict(tasks=[dict(key=k,state="running") for k in ("same","other")]))
    work=[dict(phase="b",backend="cpu",state="running",attempt=k,speed_source="live_attempt_wall",hours=h,model=m,batch=2,
               tokens_per_second=2,last_window=dict(finite=True,checkpoint_steps=10,cumulative_wall_seconds=120))
          for k,h,m in (("same",400,"slow-shape"),("other",200,"fast-shape"))]
    rollout=CloudCpuRollout()
    rollout.policy="p"
    rollout.update(ctl,{"node":node},{"tasks":work,"at":1})
    assert submitted==[{"other":["other","other","cpu"]}]
    claims["other"]["status"]="interrupted"
    state["accepted"]["other"]={"runq_status":"failed"}
    # Even a terminal scientific result cannot impersonate a verified successor.
    del moves["old"]["observed_speedup"]
    rollout=CloudCpuRollout()
    rollout.policy="p"
    rollout.update(ctl,{"node":node},{"tasks":work,"at":2})
    assert len(submitted)==1
