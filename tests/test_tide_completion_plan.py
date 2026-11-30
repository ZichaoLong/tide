from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tide_completion_plan import LOCAL, cpu_times, resources_by_site, timeline


def test_calendar_keeps_active_owners_and_prices_faster_site_after_wait():
    def row(name,h,site=None,deps=()):
        return dict(id=name,model=name,phase='b',backend='cpu',state='running' if site else 'ready',
                    site=site,hours=h,depends_on=list(deps))
    a=row('local_running',2,LOCAL)
    b=row('remote_running',1,'cloud')
    c=row('long',30)
    c['site_hours']={LOCAL:4,'cloud':30}
    d=row('needs_long',1,deps=['long'])
    unknown=row('confirmation',2,deps=['unbound_matched_formals'])
    result=timeline([a,b,c,d,unknown],{(LOCAL,'cpu'):1,('cloud','cpu'):1})
    assert c['schedule_site']==LOCAL and c['wait_hours']==2 and c['finish_hours']==6
    assert d['wait_hours']==6 and d['finish_hours']==7
    assert result['unplaced']==['confirmation'] and result['makespan_hours']==7


def test_html_inventory_resumes_one_trajectory_and_counts_holdout_separately(tmp_path):
    import json
    from render_r3_schedule import Inventory, HELD

    inv = Inventory({"m":{}})
    task = dict(id="m-a2", model_id="m", phase="a2", seed=1, cpu_threads=4, batch_size=2,
                device="cpu", evaluation_start_tokens=256, target_tokens=1024)
    path = tmp_path/"task.json"
    path.write_text(json.dumps(task))
    row = inv.task(path)
    for attempt, start, end in (("one",256,640), ("two",640,1024)):
        result = tmp_path/(attempt+".json")
        result.write_text(json.dumps(dict(task_sha256=row["fp"], id=task["id"], wall_seconds=4,
            status="completed" if end==1024 else "interrupted",
            training=dict(from_tokens=start, tokens=end, segment_tokens=end-start, tokens_per_second=128))))
        inv.result(row,result,attempt,"a" if end==640 else "b",policy=end==1024)
    inv.result(row,result)
    assert row["done"] == 768 and len(row["attempts"]) == 2
    assert [(a["wall"],a["mode"]) for a in row["attempts"]] == [(96,"继承环境"),(96,"四线程 / BLAS 1")]
    confirm = tmp_path/"confirm.json"
    confirm.write_text(json.dumps({**task,"id":"m-b-confirmation","phase":"b_confirmation","confirmation_tokens":HELD}))
    holdout = inv.task(confirm)
    assert (holdout["start"],holdout["target"]) == (0,HELD)
    result = tmp_path/"holdout.json"
    result.write_text(json.dumps(dict(task_sha256=holdout["fp"], id="m-b-confirmation", status="completed",
        training=dict(tokens=1024, segment_tokens=0), wall_seconds=64, confirmation_final=dict(tokens=HELD,seconds=32))))
    inv.result(holdout,result)
    assert holdout["done"] == HELD and holdout["attempts"][0]["eval"] == 4096


def test_rank_observation_sums_token_shards_and_uses_the_slowest_rank():
    import pytest
    from render_r3_schedule import rank_observation

    common = dict(family=475, world=2, global_batch=4, mode="measure", source="release",
                  final_parameters="weights", timed_training_tokens_global=512,
                  memory={"npu_peak_reserved_bytes":512})
    peers = [dict(common,rank=i,timed_seconds=s,steps=[dict(step=1,local_tokens=256,seconds=s)])
             for i,s in enumerate((2,4))]
    assert rank_observation(peers) == dict(done=512,target=512,train=128,recent=128,peak_hbm=512)
    with pytest.raises(ValueError, match="incomplete rank records"):
        rank_observation(peers[:1])


def test_newly_frozen_formal_replaces_an_older_forecast_placeholder():
    from render_r3_schedule import Inventory, future_tasks

    inv = Inventory({"m":{}})
    inv.rows["new"] = dict(fp="new", id="m-b-2026112011", phase="b", model="m", state="queued")
    planned = dict(model="m", phase="b", id="m/formal", seed=2026112011, target_tokens=12*2**20,
                   remaining_tokens=12*2**20, backend="cpu", hours=100, finish_hours=110, speed_source="same_model_A3_wall")
    assert future_tasks(inv,{"tasks":[planned]},set(),{"m"},set(),{}) == []
    assert inv.rows["new"]["eta"] == 100 and inv.rows["new"]["state"] == "queued"


def test_native_cpu_speed_uses_same_batch_and_observed_cloud_cost():
    def row(mid,shape,site,speed):
        return dict(id=mid,model=mid,phase='b',site=site,batch=shape,backend='cpu',speed_source='live_attempt_wall',
                    tokens_per_second=speed,remaining_tokens=360000,last_window={'cumulative_wall_seconds':300})
    a=row('a',2,'cloud',5)
    b=row('b',4,LOCAL,100)
    rows=[a,b]
    ratios=cpu_times(rows,{'a':(0,0,[(2,100)]),'b':(0,0,[(2,100)])},{(LOCAL,'cpu'):1,('cloud','cpu'):2})
    assert a['site_hours']=={'cloud':20.,LOCAL:1.}
    assert 'site_hours' not in b and ratios['cloud']['matched_rows']==1


def test_cloud_slots_include_host_cpu_and_exclude_unowned_npu_trials():
    queue={'workers':[{'state':'serving','cards':{'0':{'chips':{'0':{},'1':{}}}}}],
           'tasks':[{'key':k,'state':'running','physical_card':0,'chip':{'physical':0}} for k in ('own','trial')],
           'host_admission':{'free_threads':12,'free_cpu_slots':40}}
    pools=resources_by_site({'nodes':{'n':{'ready':True,'queue':queue}},'local_cpu':{'threads':12,'cpu_slots':2}},
                            {'own':{'backend':'npu'}})
    assert pools=={('n','npu'):2,('n','cpu'):3,(LOCAL,'cpu'):2}


def test_local_handoff_counts_live_jobs_beyond_the_refill_limit():
    site = 'tide-r3-local-npu'
    status = dict(execution_site='local', nodes={}, local_npu=dict(site=site, auto_card_limit=2,
                  other_reserved_cards=[9], jobs=[dict(state='running', physical_card=i) for i in (0,1,2)]))
    pools = resources_by_site(status, {})
    assert pools == {(site, 'npu'):1}
    rows = [dict(id=str(i), phase='b', backend='npu', state='running', site=site, hours=h, depends_on=[])
            for i,h in enumerate((1,4,2))]
    pending = dict(id='new', phase='b', backend='npu', state='ready', site=None, hours=1, depends_on=[])
    timeline([*rows, pending], pools)
    assert [r['finish_hours'] for r in rows] == [1,4,2]
    assert pending['wait_hours'] == 4
    status['local_npu']['auto_card_limit'] = 0
    pending = dict(pending, id='next')
    assert timeline([*rows,pending], resources_by_site(status, {}))['unplaced'] == ['next']


def test_manual_stage_a_pins_deduct_waiting_npu_and_leave_other_work_alone(monkeypatch):
    import tide_local_cpu as host
    from types import SimpleNamespace
    monkeypatch.setattr(host.os,'sched_getaffinity',lambda _:set(range(20)))
    def job(i,backend,phase='a1',target='auto'):
        return dict(id=i,job_key=str(i),target=target,state='queued',priority=100,
                    request=dict(allowed=[backend],ram={backend:2**30},threads={backend:4}))
    data=dict(limits=dict(cpu=1,threads=20,ram=20*2**30),requested_threads=8,available_ram_bytes=8*2**30,
              committed_ram_bytes=10*2**30,jobs=[job(1,'npu'),job(2,'cpu',target='cpu'),job(3,'cpu'),job(4,'cpu'),job(5,'cpu')])
    claims={str(i):dict(job=LOCAL,local_runq_id=i,row={'phase':phase},fingerprint=str(i),status='dispatched')
            for i,phase in ((3,'b'),(4,'a1'),(5,'a3'))}
    pinned=[]
    def run(argv,**opts):
        pinned.append(argv[-2]); return SimpleNamespace(returncode=0)
    monkeypatch.setattr(host.subprocess,'run',run)
    assert host.pin_dependencies(data,claims,{})==[5] and pinned==['5']
    data['limits']['cpu']=0
    assert host.pin_dependencies(data,claims,{})==[]


def test_slow_cpu_handoff_moves_only_one_established_worker_and_keeps_full_nodes(tmp_path,monkeypatch):
    import tide_cloud_controller as ctl
    import tide_cpu_handoff
    from types import SimpleNamespace
    c=ctl.Controller.__new__(ctl.Controller)
    c.area=tmp_path
    c.cpu_move_future=None
    c.next_cpu_move=0
    c.local_snapshot=dict(cpu_slots=40,available_threads=8,extra_ram_bytes=10*2**30,available_ram_bytes=10*2**30)
    c.east=SimpleNamespace(put_file=lambda *args,**opts:None)
    invoked=[]
    c.handoff_pool=SimpleNamespace(submit=lambda f,*args,**opts:invoked.append((args,opts)))
    claims={k:dict(job='cloud',status='dispatched',task=k,backend='cpu',fingerprint=k,row=dict(phase='b',threads=4,ram_mib=4096))
            for k in ('slow','second')}
    c.state=dict(attempts=claims,accepted={})
    node=dict(ready=True,name='cloud',queue=dict(tasks=[dict(key=k,state='running') for k in claims]))
    report=dict(at=100,local_next_uncommitted_slot_hours=20,cpu_checkpoint_candidates=[dict(attempt=k) for k in claims])
    c.cpu_performance_handoff({'cloud':node},report)
    assert list(c.state['cpu_performance_handoffs'])==['slow']
    assert invoked[0][1]=={'closing':False,'relocate':True}
    assert set(invoked[0][0][2])=={'slow'}
    c.next_cpu_move=0
    claims['slow']['status']='interrupted'
    c.cpu_performance_handoff({'cloud':node},report)
    assert len(invoked)==1


def test_conditional_move_uses_each_local_lane_once_and_credit_for_cloud_progress():
    from tide_completion_plan import move_scenario
    report={'models':{'m':{'group':'primary'},'k':{'group':'deferred'}},
            'tasks':[dict(model='m',phase='b',finish_hours=200,schedule_site='cloud',attempt='r'),
                     dict(model='k',phase='b',finish_hours=10,schedule_site=LOCAL,schedule_slot=0)],
            'cpu_checkpoint_candidates':[dict(attempt='r',cloud_hours=200,local_hours=20)]}
    outcome=move_scenario(report,1)
    assert outcome['priced_subjects']==2 and outcome['current_placement_hours']==200
    assert outcome['projected_latest_hours']==29 and outcome['transfers'][0]['move_after_hours']==10
