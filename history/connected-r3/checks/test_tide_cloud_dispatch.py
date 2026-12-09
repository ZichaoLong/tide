"""Transport retries must not double-spend the evaluation budget or reassign an attempt."""
import base64
import hashlib
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_cloud_node import hydrate
from tide_portable import Frozen, sha, write


def test_ready_control_a3_precedes_short_a1_while_long_scarce_work_and_subjects_keep_priority():
    from tide_cloud_controller import stage_a_priority
    a1 = dict(id="control-a1", phase="a1", estimated_seconds=554, hbm_mib=4096)
    a3 = dict(id="control-a3", phase="a3", estimated_seconds=776, hbm_mib=4096)
    scarce = {**a1, "hbm_mib": 48 * 1024}
    subject = {**a1, "id": "remaining-subject-a1"}
    assert stage_a_priority(subject) > stage_a_priority(scarce) > stage_a_priority(a3) > stage_a_priority(a1)
    assert stage_a_priority(scarce) > stage_a_priority(a3, 1) > stage_a_priority(a1, 1) > stage_a_priority(a1, 2)


def test_completed_ranks_awaiting_evidence_free_native_slots_and_other_running_jobs_do_not_hide_waiters():
    from tide_cloud_controller import native_queue_loads
    tasks = [dict(key=k, state=s) for k, s in (("collected-later","completed"),("native","running"),
             ("waiting","queued"),("external","running"),("ownership-uncertain","unconfirmed"))]
    nodes = {"car": {"queue": {"tasks": tasks}}}
    claims = {k: dict(status="dispatched", job="car", backend="npu", row={"threads":4}) for k in
              ("native", "collected-later", "waiting", "not-visible", "ownership-uncertain")}
    counts, waiting, cost, threads = native_queue_loads(nodes, claims, lambda row: 10)
    assert (counts["car","npu"], waiting["car","npu"], cost["car","npu"], threads["car"]) == (4, 3, 40, 4)
    assert claims["collected-later"]["status"] == "dispatched"


def test_finished_dependencies_across_nodes_precede_unrelated_receipts():
    from tide_cloud_controller import receipt_order
    ready=[('control-d-a1-1-r2','a1',10),('control-c-a2-1-r2','a2',30),('m-a3-2','a3',50),
           ('control-a-a1-1-r0','a1',5)]
    remaining={('control-c','a2'):1}
    ordered=sorted(ready,key=lambda t:receipt_order(dict(id=t[0],phase=t[1]),t[2],remaining))
    assert [v[0] for v in ordered]==['m-a3-2','control-c-a2-1-r2','control-a-a1-1-r0','control-d-a1-1-r2']


def test_receipt_window_completes_groups_including_inflight_members():
    from tide_cloud_controller import receipt_order
    rows=[dict(id=f'control-{mid}-a1-{i}',phase='a1') for i in (1,2) for mid in 'bac']
    remaining={('control-'+m,'a1'):n for m,n in zip('abc',(2,2,3))}
    ready={('control-'+m,'a1'):n for m,n in zip('abc',(1,2,3))}
    order=sorted(rows,key=lambda r:receipt_order(r,0,remaining,ready))
    assert [r['id'].split('-')[1] for r in order]==list('bbccaa')


def test_released_native_attempt_uses_keeper_and_keeps_scientific_admission_pending(tmp_path):
    from tide_cloud_controller import Controller, receipt_order
    from tide_portable import write
    node = {"name":"retired", "id":"old-id", "prefix":"old/products-root"}
    owner = Controller.__new__(Controller)
    owner.area = tmp_path
    owner.collections = {}
    owner.consolidation = {"keep":{"keeper":"new-id"}, "retire":{"retired":"old-id"}, "production_sha256":"batch"}
    claim = {"status":"dispatched", "fingerprint":"fp", "submitted":18, "job":"retired"}
    proof = {"job":"retired", "allocation":"old-id", "production_sha256":"batch", "keeper":{"keeper":"new-id"},
             "native":{"key":{"status":"interrupted", "fingerprint":"fp", "receipt_sha256":"receipt", "sfs":"shared/key"}}}
    write(tmp_path / "consolidation/retired-release.json", proof)
    pending = {}
    assert owner.released_receipts(node, {"key":claim}, pending) == {"key"}
    finished, _, (prefix, copy, reader) = pending["key"]
    assert (finished, prefix, copy["job"], copy["receipt_sha256"], reader["id"]) == (18, node["prefix"], "retired", "receipt", "new-id")
    assert claim["status"] == "dispatched" and "receipt_sha256" not in claim
    owner.collections["key"] = object()
    pending.clear()
    assert owner.released_receipts(node, {"key":claim}, pending) == {"key"} and not pending
    long = {"phase":"a2", "id":"control-long-a2-1-r0"}
    short = {"phase":"a3", "id":"control-short-a3-1-r0"}
    assert receipt_order(long, 10, {}, exclusive={"control-long"}) < receipt_order(short, 5, {})


def test_receipt_batch_commits_before_local_cleanup_and_retries_write(tmp_path,monkeypatch):
    from concurrent.futures import Future
    import tide_cloud_controller as ctl
    owner=ctl.Controller.__new__(ctl.Controller)
    owner.area=tmp_path
    owner.collections={}
    owner.state=dict(attempts={},accepted={},retries={})
    for k in ('a','b'):
        f=Future()
        f.set_result((dict(job=ctl.local_cpu.LOCAL_CPU,status='accepted',attempt=k),
                      dict(accepted={k:'verified'},retries={})))
        owner.collections[k]=f
    events=[]
    monkeypatch.setattr(ctl.local_cpu,'cleanup',lambda area,c:events.append(c['attempt']))
    def fail(*args):
        raise OSError('disk')
    monkeypatch.setattr(ctl,'write',fail)
    with pytest.raises(OSError):
        owner.finish_collections()
    assert set(owner.collections)=={'a','b'} and not events
    monkeypatch.setattr(ctl,'write',lambda path,value:events.append(sorted(value['accepted'])))
    owner.finish_collections()
    assert events==[['a','b'],'a','b'] and not owner.collections


def test_relocate_only_the_verified_checkpoint_of_the_named_attempt(tmp_path):
    from tide_cloud_controller import place_checkpoint_retries
    retry=dict(prior_results=[str(tmp_path/'original/result.json')], resume={'sha256':'checkpoint'},backend='npu',hbm_mib=1024)
    rows={'formal':retry}
    attempts={'original':dict(status='dispatched',fingerprint='formal',job='old')}
    nodes={'new':dict(id='allocated',ready=True)}
    plan=dict(attempts={'original':dict(fingerprint='formal',source='old',target='new',target_id='allocated',hbm_mib=60416)})
    place_checkpoint_retries(rows,attempts,nodes,plan)
    assert rows['formal']==retry
    attempts['original']['status']='interrupted'
    place_checkpoint_retries(rows,attempts,nodes,plan)
    assert rows['formal']=={**retry,'preferred_job':'new','hbm_mib':60416}
    rows['formal']={**retry,'prior_results':[str(tmp_path/'different/result.json')]}
    place_checkpoint_retries(rows,attempts,nodes,plan)
    assert 'preferred_job' not in rows['formal']


def test_fresh_cpu_wave_has_one_destination_and_keeps_handoff_owners():
    from tide_cloud_controller import cpu_routes
    cpu = dict(backend='cpu',phase='b')
    rows = [{**cpu,'fingerprint':k} for k in ('new','retired','other')]
    rows += [{**cpu,'fingerprint':'resume','resume':{'steps':50}},dict(backend='npu',fingerprint='n')]
    targets = {k:dict(job='spare',id='same') for k in ('new','retired','resume')}
    cloud, local = cpu_routes(rows,{'spare':dict(id='same',ready=True)},targets,{'retired'})
    assert [(r['fingerprint'],r.get('cpu_pilot_job')) for r in cloud]==[('new','spare'),('n',None)]
    assert [r['fingerprint'] for r in local]==['retired','other','resume']
    for nodes in ({},{'spare':dict(id='replacement',ready=True)}):
        cloud,local=cpu_routes(rows,nodes,targets,{'retired'})
        assert cloud==[rows[-1]] and local==rows[:-1]


def test_cpu_backfill_deducts_inflight_npu_ram_threads_and_respects_hot_slots(monkeypatch):
    import tide_cloud_controller as ctl
    monkeypatch.setattr(ctl.time, 'time', lambda: 1000)
    host = dict(at=995, free_cpu_slots=4, free_threads=12, free_ram_mib=9000, seen=['already'])
    def node(h):
        return dict(ready=True, queue=dict(host_admission=h))
    nodes = {'spare':node(host), 'stale':node({**host, 'at':100}), 'zero':node({**host,'free_cpu_slots':0})}
    claim = dict(job='spare', status='claimed', backend='npu', row=dict(threads=4,ram_mib=4096))
    room = ctl.cpu_room(nodes, {'new':claim,'already':claim})
    assert room['spare'] == [4,8,4904] and 'stale' not in room
    rows = [dict(fingerprint=k, phase='a3',backend='cpu',threads=4,ram_mib=2400) for k in ('retired','long','next','last')]
    cloud, local = ctl.cpu_routes(rows, nodes, {}, {'retired'}, room)
    assert [r['fingerprint'] for r in cloud] == ['long','next']
    assert {r['cpu_pilot_job'] for r in cloud} == {'spare'}
    assert local == [rows[0],rows[-1]]


def test_local_stage_a_successors_keep_their_backend_when_cloud_has_room():
    from tide_cloud_controller import cpu_routes
    cpu = dict(backend="cpu", threads=4, ram_mib=2048)
    rows = [dict(cpu, id="control-a2", phase="a2", fingerprint="a"),
            dict(cpu, id="control-preflight-stage-b-shape", phase="preflight", fingerprint="b")]
    cloud, local = cpu_routes(rows, {"spare":{"ready":True}}, {}, set(), {"spare":[2,8,4096]}, local_stage_a=True)
    assert local == [rows[0]]
    assert cloud == [{**rows[1], "cpu_pilot_job":"spare"}]


def test_checkpoint_wave_waits_for_release_and_one_live_successor(tmp_path,monkeypatch):
    import tide_checkpoint_wave as w
    now=w.time.time()
    plan=dict(production_sha256='x',target='node',target_id='id',attempts=['r3-f-1','r3-g-1'],
              hbm_mib=60416,pilot_keys=['pilot'])
    attempts={f'r3-{fp}-1':dict(attempt=f'r3-{fp}-1',fingerprint=fp,status='dispatched',job='source') for fp in 'fg'}
    state=dict(production_sha256='x',accepted={},attempts=attempts)
    worker={'cards':{'0':{'process_table_observed':True,'chips':{'0':dict(health='OK',processes=[],total=64*2**30,used=0)}}}}
    queue=dict(workers=[worker],tasks=[dict(key='pilot',state='running')])
    snap=dict(observed_unix=now,nodes={'node':dict(id='id',ready=True,queue=queue)})
    write(tmp_path/'state.json',state)
    calls=[]
    monkeypatch.setattr(w,'relocate',lambda *args:calls.append(args[2]))
    write(tmp_path/'status.json',snap)
    w.tick(tmp_path,plan)
    assert calls==[]
    queue['tasks'][0]['state']='completed'
    write(tmp_path/'status.json',snap)
    w.tick(tmp_path,plan)
    assert calls==[['r3-f-1']]
    attempts['r3-f-1']['status']='interrupted'
    attempts['r3-f-2']=dict(attempt='r3-f-2',fingerprint='f',job='node',status='dispatched')
    write(tmp_path/'state.json',state)
    w.tick(tmp_path,plan)
    assert calls==[['r3-f-1']]
    queue['tasks'].append(dict(key='r3-f-2',state='running'))
    write(tmp_path/'status.json',snap)
    w.tick(tmp_path,plan)
    assert calls==[['r3-f-1'],['r3-g-1']]


def test_late_node_joins_only_after_its_bound_receipt_and_uses_its_own_lease(tmp_path):
    from tide_cloud_allocation import registered_jobs
    from tide_cloud_controller import allocation_until
    spec = {"jobs":["first"], "deadline_unix":20000, "run_seconds":8000}
    root = tmp_path / "allocations" / "late"
    write(tmp_path/"payload/production.json", spec)
    write(root/"submitted.json", {"id":"new-platform-id"})
    assert registered_jobs(tmp_path, spec) == ["first"]
    write(root/"runtime-allocation.json", {"name":"late"})
    write(root/"payload/production.json", {"jobs":["late"]})
    rec = dict(name="late", job_id="new-platform-id", production_sha256=sha(tmp_path/"payload/production.json"),
               manifest_sha256=sha(root/"runtime-allocation.json"), release_sha256=sha(root/"payload/production.json"))
    write(root/"registration.json", rec)
    assert registered_jobs(tmp_path, spec) == ["first","late"]
    node = {"platform":{"started":1000}, "terminal":False, "run_seconds":500}
    assert allocation_until(node,spec,{"allocated_physical_boards":0},1100) == 1500
    write(root/"submitted.json", {"id":"different"})
    with pytest.raises(ValueError, match="registration"):
        registered_jobs(tmp_path, spec)


def test_releasing_surplus_keeps_a_serving_node_and_resets_when_new_work_arrives():
    from tide_cloud_controller import surplus_allocations
    nodes = {k:{"ready":True,"platform":{"started":i}, "queue":{"tasks":[]}} for i,k in enumerate(("a","b","c"),1)}
    state = {"drained":{}, "attempts":{}}
    assert surplus_allocations(nodes, [], state, 1) == set()
    assert surplus_allocations(nodes, [], state, 602) == {"b","c"}
    assert surplus_allocations(nodes, [{"backend":"npu"}], state, 603) == set()
    state["attempts"]["old"] = {"backend":"npu","job":"b","status":"unconfirmed"}
    assert surplus_allocations(nodes, [], state, 604) == set()
    assert surplus_allocations(nodes, [], state, 1210) == {"a","c"}


def test_retention_is_hot_read_bound_to_granted_ids_and_survives_recovery(tmp_path, monkeypatch):
    import tide_cloud_allocation as allocation
    import tide_cloud_controller as controller
    import json

    class East:
        def put_bytes(self, key, body, *, overwrite):
            assert key == allocation.RETENTION_KEY and overwrite
            self.body = body

        def get_bytes(self, key):
            assert key == allocation.RETENTION_KEY
            return self.body

    east = East()
    jobs = {"older":"first-id", "held":"retained-id", "spare":"other-id"}
    write(tmp_path / "payload/production.json", {"jobs": list(jobs)})
    for name, job_id in jobs.items():
        write(tmp_path / "allocations" / name / "submitted.json", {"id":job_id})
    monkeypatch.setattr(allocation.Store, "named", lambda target: east)
    monkeypatch.setattr(controller, "snapshot", lambda store, key: json.loads(store.get_bytes(key)))
    with pytest.raises(ValueError, match="registered allocation"):
        allocation.set_retention(tmp_path, ["unknown-id"])
    policy = allocation.set_retention(tmp_path, ["retained-id"])
    assert json.loads((tmp_path / "allocation-retention.json").read_bytes()) == policy

    ctl = controller.Controller.__new__(controller.Controller)
    ctl.east, ctl.area = east, tmp_path
    ctl.state = {"production_sha256":policy["production_sha256"], "attempts":{}, "drained":{}}
    nodes = {name:dict(id=job_id, ready=True, terminal=False, platform={"started":i}, queue={"tasks":[]})
             for i,(name, job_id) in enumerate(jobs.items(), 1)}
    held = ctl.allocation_retention(nodes)["held"]
    assert held == {"held":"retained-id"}
    assert controller.surplus_allocations(nodes, [], ctl.state, 1, held) == set()
    assert controller.surplus_allocations(nodes, [], ctl.state, 610, held) == {"older", "spare"}
    assert controller.surplus_allocations(nodes, [{"backend":"npu"}], ctl.state, 611, held) == set()

    # A replacement controller can restore the hold with just the campaign identity and East authority.
    del ctl.state["allocation_retention"]
    (tmp_path / "allocation-retention.json").unlink()
    assert ctl.allocation_retention(nodes)["held"] == held
    nodes["held"]["id"] = "replacement"
    assert ctl.allocation_retention(nodes)["held"] == {}
    nodes["held"]["id"] = "retained-id"
    east.body = b"null"
    snap = ctl.allocation_retention(nodes)
    assert not snap["verified"] and snap["held"] == held
    east.body = json.dumps({**policy, "production_sha256":"different"}).encode()
    assert not ctl.allocation_retention(nodes)["verified"]
    allocation.set_retention(tmp_path, [])
    snap = ctl.allocation_retention(nodes)
    assert snap["verified"] and snap["held"] == {} and ctl.state["errors"] == {}


@pytest.mark.parametrize(("campaign", "handoff", "tail", "surplus", "held", "expected"), [
    (None, False, False, False, True, None),
    (None, False, True, False, True, None),
    (None, False, False, True, True, None),
    ("completed", False, False, False, True, None),
    ("awaiting_scientific_review", False, False, False, True, None),
    ("canary_needs_review", False, False, False, True, None),
    ("completed", False, False, False, False, "completed"),
    (None, False, True, False, False, "confirmation_tail"),
    (None, False, False, True, False, "surplus_idle_capacity"),
    ("completed", True, False, False, True, "allocation_limit_handoff"),
    ("campaign_deadline", False, False, False, True, "campaign_deadline"),
    ("physical_board_budget", False, False, False, True, "physical_board_budget"),
])
def test_project_release_decisions(campaign, handoff, tail, surplus, held, expected):
    from tide_cloud_controller import allocation_drain_reason
    assert allocation_drain_reason(campaign, protected=held, handoff_complete=handoff, tail=tail,
                                   surplus=surplus) == expected


def test_fragment_billing_uses_granted_width_for_active_and_finished_allocations(tmp_path):
    from tide_cloud_controller import stage_resource_report

    nodes = {}
    for name, boards, elapsed, started, terminal in [
        ("whole", 8, 100, 1000, False), ("fragment", 4, 50, 1050, False),
        ("released", 1, 20, 1010, True), ("pending", 2, 0, 0, False)
    ]:
        nodes[name] = dict(id=name, physical_boards=boards, elapsed_seconds=elapsed, terminal=terminal,
                           platform=dict(phase="Running" if started and not terminal else "Pending", started=started),
                           ready=bool(started and not terminal), queue=None)
    data = stage_resource_report(tmp_path, dict(remaining_device_seconds=2000, deadline_unix=2000), nodes)
    assert data["cloud_device_seconds"] == 1020 and data["remaining_device_seconds"] == 980
    assert data["active_nodes"] == 2 and data["allocated_physical_boards"] == 12
    assert data["physical_boards_per_node"] is None and data["physical_boards_by_job"]["fragment"] == 4


@pytest.mark.parametrize("partly_filled", [False, True])
def test_late_allocation_claims_new_work_first_and_only_recovers_unstarted_reservations(tmp_path, monkeypatch, partly_filled):
    from concurrent.futures import ThreadPoolExecutor
    import tide_cloud_submit
    from tide_cloud_controller import Controller, formal_queue_counts
    from tide_local_cpu import LOCAL_CPU

    ctl = Controller.__new__(Controller)
    ctl.area, ctl.withdrawals = tmp_path, {}
    tasks, claims = [], {}
    for idx, (key, state) in enumerate((("wait", "queued"), ("live", "running"), ("launch", "starting")), 1):
        row = {"id":key, "fingerprint":key, "phase":"b", "backend":"npu", "hbm_mib":32768}
        claims[key] = {"row":row, "backend":"npu", "job":"old", "task":key, "attempt":key,
                       "digest":"a"*64, "fingerprint":key, "status":"dispatched", "reserved_evaluation_tokens":32}
        tasks.append({"id":idx, "generation":0, "key":key, "state":state})
    worker = {"cards":{"0":{"chips":{"0":{"health":"OK", "total":64*2**30, "used":0}}}}}
    nodes = {k:{"name":k, "ready":True, "queue":{"workers":[worker], "tasks":tasks if k == "old" else []}}
             for k in ("old", "new")}
    if partly_filled:
        claims["already"] = {"row":{"phase":"b"}, "job":"new", "backend":"npu", "status":"dispatched"}
        nodes["new"]["queue"]["tasks"].append({"key":"already", "state":"running"})
    ctl.state = {"attempts":claims, "drained":{}, "errors":{}, "retries":{}}
    requests = []
    def remote(node, _claims, *, files):
        requests.append((node["name"], files))
    monkeypatch.setattr(tide_cloud_submit, "remote_call", remote)
    with ThreadPoolExecutor(1) as ctl.background:
        ctl.balance_queued(nodes, [{"backend":"npu", "hbm_mib":1024}])
        assert ctl.withdrawals == {}
        ctl.balance_queued(nodes, [])
        ctl.withdrawals["old"].result()
    name, request = requests[0]
    assert name == "old" and request["action"] == "withdraw_queued"
    assert [(r["attempt"],r["id"]) for r in request["items"]] == [("wait",1)]
    assert ctl.state["retries"] == {} and claims["wait"]["status"] == "dispatched"
    ctl.record_reconciliation(claims["wait"], nodes["old"], {"status":"never_started"})
    retry = ctl.state["retries"]["wait"]
    assert retry["preferred_job"] == "new" and retry["reserved_evaluation_tokens"] == 32
    assert claims["live"]["status"] == "dispatched" and "rebalance_to" not in claims["launch"]
    nodes["old"]["queue"]["tasks"][0]["state"] = "cancelled"
    claims["cpu"] = {"row":{"phase":"b"}, "backend":"cpu", "job":LOCAL_CPU}
    assert formal_queue_counts(claims, nodes, {"jobs":[{"job_key":"cpu","state":"running"}]}) == {
        "npu":{"running":1 + int(partly_filled), "starting":1}, "cpu":{"running":1}}


def test_handoff_uses_the_earliest_real_ceiling_and_observed_close_cost(tmp_path):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from tide_cloud_controller import allocation_until
    from tide_cloud_evidence import handoff_measurements
    now = 1795880800
    node = {"platform":{"started":(now-60)*1000},"terminal":False,"queue":{"deadline":now+800}}
    spec = {"run_seconds":1000,"deadline_unix":now+1300}
    assert allocation_until(node,spec,{"remaining_device_seconds":6400,"allocated_physical_boards":16},now) == now+400
    assert allocation_until(node,spec,{"remaining_device_seconds":6400,"allocated_physical_boards":8},now) == now+800
    node["terminal"] = True
    assert allocation_until(node,spec,{},now) is None
    write(tmp_path/"cpu-handoff/node-signals.json", {"signal":{"at":now-900}})
    steps = tmp_path/"attempts/long/steps.jsonl"
    steps.parent.mkdir(parents=True)
    steps.write_text('{"seconds":15}\n{"seconds":180}\n')
    times = handoff_measurements(tmp_path, {"attempts":{"signal":{"backend":"cpu","finished":now-100},
                                                       "long":{"backend":"npu","status":"accepted"}}})
    assert times["lead_seconds"] == 800+180+150


def test_node_hydrates_a_sha_bound_original_parent_and_distinct_signal_endpoint(tmp_path, monkeypatch):
    import tide_cloud_node
    root = tmp_path / "payload"
    monkeypatch.setattr(tide_cloud_node, "ROOT", root)
    base = root / "bases/source"
    write(base / "base.json", {"identity":"source", "files":{}, "paths":{}, "roots":{}})
    area = tmp_path / "shared/attempts/one"
    obs = tmp_path / "obs"
    objects = obs / "inputs/objects"
    objects.mkdir(parents=True)
    source = b'{"id":"task"}\n'
    parent, endpoint = b"phase-start", b"stopped-state"
    digest = lambda b: hashlib.sha256(b).hexdigest()
    for raw in (parent, endpoint):
        (objects / digest(raw)).write_bytes(raw)
    d = {"task":"task", "source":"source", "original_path":"/previous/task.json", "task_bytes":base64.b64encode(source).decode(),
         "fingerprint":digest(source), "references":{"/previous/parent.pt":{"name":"evidence/parent.pt", "sha256":digest(parent),
          "size":len(parent)}}, "resume":{"sha256":digest(endpoint), "size":len(endpoint)}}
    packed = hydrate(area, obs, d)
    frozen = Frozen(packed)
    assert frozen.request("task", d["fingerprint"])[0]["id"] == "task"
    assert sha(frozen.path("/previous/parent.pt")) == digest(parent)
    assert sha(packed / "runtime-endpoint.pt") == digest(endpoint)
    assert hydrate(area, obs, d) == packed


def test_east_claim_and_regional_retry_spend_one_reservation(tmp_path):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow client is installed on the ModelArts controller")
    from tide_cloud_dispatch import publish_claim

    class Store:
        def __init__(self):
            self.objects = {}
            self.offline = False

        def get_bytes(self, key):
            return self.objects[key]

        def put_bytes(self, key, data):
            if self.offline:
                raise ConnectionError(key)
            if key in self.objects and self.objects[key] != data:
                raise FileExistsError(key)
            self.objects[key] = data

    east, region = Store(), Store()
    task = tmp_path / "original-task.json"
    write(task, {"phase":"a2", "evaluation_budget_key":"model", "evaluation_token_limit":132})
    fp = sha(task)
    d = {"attempt":"a1", "fingerprint":fp, "job":"node-a",
         "task_bytes":base64.b64encode(task.read_bytes()).decode()}
    row = {"id":"native-id", "backend":"cpu", "path":str(task)}
    plan = {"evaluation":{"additional_reservation":32}}
    state = {"attempts":{}, "budget":{"evaluation":{"model":100}, "preparation":0,
                                      "preparation_limit":1, "preparation_prior":{}}}
    region.offline = True
    with pytest.raises(ConnectionError):
        publish_claim(tmp_path, region, east, "scratch", state, row, d, plan)
    assert state["budget"]["evaluation"] == {"model":132}
    assert state["attempts"]["a1"]["status"] == "claimed"
    region.offline = False
    publish_claim(tmp_path, region, east, "scratch", state, row, d, plan)
    assert state["budget"]["evaluation"] == {"model":132}
    assert state["attempts"]["a1"]["status"] == "dispatched"
    with pytest.raises(ValueError, match="already claimed"):
        publish_claim(tmp_path, region, east, "scratch", state, row, {**d, "attempt":"a2", "job":"node-b"}, plan)
    other = {**d, "attempt":"a2", "fingerprint":"0"*64}
    with pytest.raises(ValueError, match="evaluation_token_limit"):
        publish_claim(tmp_path, region, east, "scratch", state, row, other, plan)

    # Restore after East accepted the claim but before the old host persisted its state.
    replacement = {"attempts":{}, "budget":{"evaluation":{"model":100}, "preparation":0,
                                             "preparation_limit":1, "preparation_prior":{}}}
    winning = publish_claim(tmp_path, region, east, "other-node", replacement, row, {**d, "job":"node-b"}, plan,
                            transport="ssh")
    assert winning["status"] == "claimed" and winning["job"] == "node-a"
    publish_claim(tmp_path, region, east, "scratch", replacement, row, d, plan)
    assert replacement["budget"]["evaluation"]["model"] == 132
    assert "other-node/inputs/authority/a1.json" not in region.objects


def test_split_restored_b_claims_without_refunding_a_or_counting_carried_credit(tmp_path):
    from copy import deepcopy
    from tide_cloud_dispatch import reopen_b_evaluation_blocks, split_evaluation_budget

    path = tmp_path / "formal.json"
    task = {"id":"model-b-seed", "phase":"b", "evaluation_budget_key":"model", "target_tokens":12*2**20}
    write(path, task)
    fp = sha(path)
    row = {"id":task["id"], "fingerprint":fp, "phase":"b", "path":str(path)}
    claims = {str(i):{"attempt":str(i), "row":{**row, "reserved_evaluation_tokens":credit}, "fingerprint":fp, "task":task["id"],
                      "reserved_evaluation_tokens":extra, "status":status}
              for i,(credit,extra,status) in enumerate([(0,213024,"interrupted"),(213024,32,"dispatched")])}
    state = {"attempts":claims, "budget":{"evaluation":{"model":854496+213056, "other":17}}}
    invalid = deepcopy(state)
    invalid["budget"]["evaluation"]["model"] = 213055
    with pytest.raises(ValueError, match="combined ledger"):
        split_evaluation_budget(invalid, None)
    assert "b_evaluation" not in invalid["budget"] and invalid["budget"]["evaluation"]["model"] == 213055
    from unittest.mock import Mock
    remote = Mock()
    remote.get_bytes.return_value = path.read_bytes()
    path.unlink()
    assert split_evaluation_budget(state, remote) and not split_evaluation_budget(state, remote)
    assert remote.get_bytes.call_count == 2
    write(path, task)
    assert state["budget"]["evaluation"] == {"model":854496, "other":17}
    assert state["budget"]["b_evaluation"][task["id"]] == {
        "fingerprint":fp, "phase":"b", "planned_tokens":213024, "reserved_tokens":213056}
    assert state["attempts"] == claims

    rows = {fp:row, "real-a":{"phase":"a3"}, "new-limit":row, "prep":row}
    blocked = {fp:"evaluation_token_limit:model", "real-a":"evaluation_token_limit:model",
               "new-limit":"evaluation_token_limit:b/model-b-seed", "prep":"preparation_token_limit"}
    reopen_b_evaluation_blocks(blocked, rows)
    assert set(blocked) == {"real-a","new-limit","prep"}


def test_b_claims_charge_frozen_schedules_separately_and_only_retry_verified_work(tmp_path):
    from copy import deepcopy
    from pilotlab.runtime_migration3 import evaluation_plan
    from tide_cloud_dispatch import evaluation_budget_summary, reserve_claim

    class East:
        def __init__(self):
            self.data = {}

        def put_bytes(self, key, value):
            if key in self.data:
                raise FileExistsError(key)
            self.data[key] = value

        def get_bytes(self, key):
            return self.data[key]

    east = East()
    state = {"budget":{"evaluation":{"model":1048576}, "preparation":0, "preparation_prior":{},
                       "preparation_limit":0}, "attempts":{}, "retries":{}}
    old = deepcopy(state)

    def submit(task, attempt, *, authority=state, credit=0, history=(), retry=False):
        path = tmp_path / (task["id"] + ".json")
        write(path, task)
        fp = sha(path)
        row = {"id":task["id"], "phase":task["phase"], "path":str(path), "backend":"npu", "fingerprint":fp,
               "reserved_evaluation_tokens":credit}
        if retry:
            authority["retries"][fp] = row
        plan = {"evaluation":evaluation_plan(task, history, credit), "reserved_evaluation_tokens":credit}
        d = {"attempt":attempt, "job":"node", "fingerprint":fp}
        return reserve_claim(tmp_path, east, authority, row, d, plan)

    formal = {"id":"model-b-seed", "phase":"b", "evaluation_budget_key":"model", "evaluation_token_limit":1048576,
              "target_tokens":12*2**20, "eval_interval_tokens":2**20, "eval_tokens":16384}
    first = submit(formal, "first")
    assert submit(formal, "first") is first
    # East has the claim, but the restored client has the ledger from before dispatch.
    assert submit(formal, "first", authority=old) == first
    assert old["budget"] == state["budget"]
    first["status"] = "not_started"
    moved = submit(formal, "second", credit=213024, retry=True)
    assert moved["reserved_evaluation_tokens"] == 0
    moved["status"] = "interrupted"
    # The worker scored 100 initial tokens before it could train or finish the observation.
    history = [{"training":{"from_tokens":0}, "checkpoint":{"tokens":0}, "evaluation":{"tokens":100}}]
    state["retries"].clear()
    with pytest.raises(ValueError, match="evaluation_token_limit:b/"):
        submit(formal, "resume", credit=213024, history=history)
    resumed = submit(formal, "resume", credit=213024, history=history, retry=True)
    assert resumed["reserved_evaluation_tokens"] == 132
    with pytest.raises(ValueError, match="different frozen task bytes"):
        submit({**formal, "eval_tokens":32768}, "changed")
    repeat = {**formal, "phase":"b_repeat", "id":"model-b_repeat-seed2", "eval_tokens":8192,
              "evaluation_budget_key":"model-repeat-seed2", "evaluation_token_limit":262144}
    assert submit(repeat, "repeat")["reserved_evaluation_tokens"] == 106528
    for parent in (formal, repeat):
        confirm = {**parent, "phase":"b_confirmation", "id":parent["id"]+"-confirmation",
                   "evaluation_start_tokens":12*2**20, "eval_tokens":256, "allow_confirmation":True,
                   "confirmation_tokens":131072}
        assert submit(confirm, confirm["id"])["reserved_evaluation_tokens"] == 131616
    report = evaluation_budget_summary(state["budget"])
    assert report["stage_a_reserved_tokens"] == 1048576
    assert report["stage_b"]["b"] == {"tasks":1, "reserved_tokens":213156, "retry_overhead_tokens":132}
    assert report["stage_b"]["b_confirmation"]["reserved_tokens"] == 2*131616


def test_preparation_cloud_hours_merge_two_chips_on_one_physical_board(tmp_path, monkeypatch):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    import tide_cloud_evidence as evidence
    monkeypatch.setattr(evidence, "REPO", tmp_path)
    write(tmp_path / ".local/pilot-r3/budget.json", {"segments":{"original":{"preparation_device_seconds":20}},
                                                     "preparation_max_device_seconds":480})
    state = {"attempts":{k:{"row":{"phase":phase}, "backend":backend}
                         for k,phase,backend in (("one","preflight","npu"),("two","preflight","npu"),
                                                 ("cpu","preflight","cpu"),("formal","b","npu"))}}
    nodes = {"job":{"queue":{"tasks":[{"key":key,"state":"running","physical_card":1,"started":begin}
                                      for key,begin in (("one",10),("two",15),("cpu",0),("formal",1))]}}}
    observation = evidence.preparation_budget(state, nodes, 30)
    assert observation["remaining_seconds"] == 440
    assert {x["key"] for x in observation["registrations"]} == {"one","two"}
    next_observation = evidence.preparation_budget(state, {"job":{"queue":None}}, 60)
    assert next_observation["remaining_seconds"] == 440 and not next_observation["registrations"]


def test_only_completed_publications_can_advance_reserved_attempts(tmp_path):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from concurrent.futures import Future
    from tide_cloud_controller import Controller
    from tide_portable import read
    ctl = Controller.__new__(Controller)
    ctl.area = tmp_path
    ctl.state = {"attempts":{k:{"fingerprint":k, "status":"claimed"} for k in ("slow","ready","retry")},
                 "retries":{k:{} for k in ("slow","ready","retry")}}
    ctl.publications = {k:Future() for k in ctl.state["attempts"]}
    ctl.publications["ready"].set_result({"status":"awaiting_submission", "published":10})
    ctl.publications["retry"].set_exception(TimeoutError("regional write"))
    ctl.finish_publications()
    saved = read(tmp_path / "state.json")
    assert saved["attempts"]["ready"]["status"] == "awaiting_submission"
    assert saved["attempts"]["slow"]["status"] == saved["attempts"]["retry"]["status"] == "claimed"
    assert set(saved["retries"]) == {"slow", "retry"} and set(ctl.publications) == {"slow"}
    assert "publish:retry" in saved["errors"]
    ctl.publications["retry"] = Future()
    ctl.publications["retry"].set_result({"status":"awaiting_submission", "published":20})
    ctl.finish_publications()
    assert "publish:retry" not in ctl.state["errors"] and ctl.state["retries"] == {"slow":{}}


def test_slow_ingress_batch_leaves_a_second_slot_on_its_node(tmp_path):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from concurrent.futures import Future
    from types import SimpleNamespace
    from tide_cloud_controller import Controller
    ctl = Controller.__new__(Controller)
    ctl.area, ctl.region, ctl.publications, ctl.submissions = tmp_path, None, {}, {}
    ctl.submission_pool = SimpleNamespace(submit=lambda *args: Future())
    attempts = {str(i):{"attempt":str(i), "job":"n", "transport":"ssh", "status":"awaiting_submission",
                        "row":{"priority":i}} for i in range(17)}
    ctl.state = {"attempts":attempts}
    nodes = {"n":{"ready":True, "id":"node-id", "queue":{"tasks":[]}}}
    ctl.deliver(nodes)
    slow, fast = list(ctl.submissions)
    assert slow[2] == tuple(map(str,range(16,10,-1))) and fast[2] == tuple(map(str,range(10,4,-1)))
    ctl.deliver(nodes)
    assert list(ctl.submissions) == [slow,fast]
    ctl.submissions[fast].set_result({a:{"status":"submitted"} for a in fast[2]})
    ctl.deliver(nodes)
    assert all(attempts[a]["status"] == "dispatched" for a in fast[2])
    assert list(ctl.submissions) == [slow, ("n","ssh",tuple(map(str,range(4,-1,-1))))]


def test_positive_no_start_proof_reuses_eval_reservation_and_removes_the_global_claim(tmp_path):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from concurrent.futures import Future
    from tide_cloud_controller import Controller
    ctl = Controller.__new__(Controller)
    future = Future()
    future.set_result({"status":"never_started"})
    ctl.relay_work = {"attempt":future}
    ctl.state = {"retries":{}, "blocked":{}}
    claim = {"status":"dispatched", "reserved_evaluation_tokens":32,
             "row":{"fingerprint":"fingerprint", "reserved_evaluation_tokens":32800}}
    ctl.reconcile("attempt", {"name":"node-one"}, claim, {"state":"failed"})
    assert claim["status"] == "not_started"
    retry = ctl.state["retries"]["fingerprint"]
    assert retry["reserved_evaluation_tokens"] == 32832
    assert retry["unstarted_on"] == ["node-one"]
    assert retry["preparation_already_reserved"]


def test_temporary_capacity_or_an_unsettled_first_update_keeps_the_allocations():
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from tide_cloud_controller import idle_review_reason
    data = {"attempts":{}, "accepted":{}, "blocked":{}, "canaries":{"2237":{}, "2907":{}}}
    ready = {"ready":True, "terminal":False}
    forecast = {"phase":"stage-a-gate", "blocked":["conservative makespan estimate exceeds the absolute campaign deadline"]}
    assert idle_review_reason(forecast, data, {"one":ready, "two":{"ready":False,"terminal":False}}, 2) is None
    nodes = {"one":ready, "two":ready}
    assert idle_review_reason(forecast, data, nodes, 2) == "awaiting_scientific_review"
    stale = {"phase":"stage-b-capacity", "blocked":["awaiting measured idle chip for the Stage B capacity probe: m"]}
    assert idle_review_reason(stale, data, nodes, 2) is None
    data["canaries"] = {}
    claim = {"fingerprint":"m", "row":{"legacy_id":2237}, "status":"failed", "needs_relay":True}
    data["attempts"]["one"] = claim
    assert idle_review_reason(forecast, data, nodes, 2) is None
    claim["needs_relay"] = False
    data["accepted"]["m"] = {"runq_status":"failed"}
    assert idle_review_reason(forecast, data, nodes, 2) == "canary_needs_review"


def test_live_heartbeat_reads_metadata_and_body_in_one_get():
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from contextlib import contextmanager
    from io import BytesIO
    from tide_cloud_controller import snapshot
    body = b'{"at":30}'

    class UpdatingStatus:
        @contextmanager
        def response(self, method, key):
            assert (method, key) == ("GET", "heartbeat")
            yield BytesIO(body)

        def metadata(self, response):
            return {"size":len(body), "sha256":hashlib.sha256(body).hexdigest()}

    assert snapshot(UpdatingStatus(), "heartbeat") == {"at":30}


def test_early_control_fill_observes_processes_and_counts_pending_reservations_once():
    import time
    from tide_cloud_controller import empty_chip_budgets, stage_a_chip_room

    chips = {str(i):dict(total=64*2**30, used=2**30, health="OK", processes=[]) for i in range(6)}
    chips["0"]["processes"] = [{"pid":8}]
    node = {"name":"n","queue":{"at":time.time(), "workers":[{"state":"serving","cards":{
        "0":{"process_table_observed":True, "chips":chips}}}], "tasks":[
        {"key":"run","backend":"npu","state":"running","chip":{"physical":1}},
        {"key":"wait","backend":"npu","state":"starting"}]}}
    claims = {k:{"attempt":k,"job":"n","backend":"npu","status":"dispatched"} for k in ("wait","inflight")}
    assert empty_chip_budgets(node, claims) == [63*1024]*2
    assert stage_a_chip_room(node, claims, 2) == 0
    node["queue"]["tasks"][0]["key"] = "k8a3-active"
    assert stage_a_chip_room(node, claims, 2) == 1
    chips["2"]["admissible_bytes"] = 2*2**30
    assert empty_chip_budgets(node, claims) == [2*1024, 63*1024]
    node["queue"]["workers"][0]["cards"]["0"]["process_table_observed"] = False
    assert empty_chip_budgets(node, claims) == []


def test_waiting_npu_window_follows_physical_chip_map_and_cpu_follows_threads():
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    from tide_cloud_controller import queued_window
    worker = {"capacity":{"threads":40}, "cards":{"0":{"chips":{"0":{}, "1":{}}},
                                                  "1":{"chips":{"2":{}, "3":{}}}}}
    node = {"queue":{"workers":[worker]}}
    assert queued_window(node, "npu", 4) == 4
    assert queued_window(node, "cpu", 4) == 10
    assert queued_window(node, "cpu", 4, running_npu_threads=16) == 6
    assert queued_window(node, "cpu", 4, running_npu_threads=40) == 1


def test_restored_inputs_clear_only_their_node_error_even_with_a_full_queue(tmp_path, monkeypatch):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    import tide_cloud_controller as controller
    ctl = controller.Controller.__new__(controller.Controller)
    ctl.area, ctl.spec, ctl.stage_futures = tmp_path, {}, {}
    ctl.state = {"errors":{"staging:one:fp":"timeout", "staging:two:fp":"timeout", "publish:fp":"timeout"}}
    monkeypatch.setattr(controller, "descriptor", lambda *_: ({}, {}))
    monkeypatch.setattr(controller, "objects_needed", lambda *_: {"a":(5, None), "b":(6, None)})
    rows = {"fp":{}}
    nodes = {"one":{"prefix":"job-1"}, "two":{"prefix":"job-2"}}
    for name in nodes:
        write(tmp_path / "staged" / name / "a", {"sha256":"a", "size":5, "key":"job-1/inputs/objects/a", "etag":"v1"})
        write(tmp_path / "staged" / name / "b", {"sha256":"b", "size":6, "key":"job-2/inputs/objects/b", "etag":"v2"})
    ctl.reconcile_staging_errors(rows, nodes)
    assert len(ctl.state["errors"]) == 3
    write(tmp_path / "staged/one/b", {"sha256":"b", "size":6, "key":"job-1/inputs/objects/b", "etag":"v3"})
    ctl.reconcile_staging_errors(rows, nodes)
    assert ctl.state["errors"] == {"staging:two:fp":"timeout", "publish:fp":"timeout"}
    ctl.local_return = {"retire":{"two":"allocated"}}
    nodes["two"].update(id="allocated",terminal=True)
    ctl.state["attempts"] = {"a":{"fingerprint":"fp","job":"another","status":"interrupted"}}
    ctl.reconcile_staging_errors(rows, nodes)
    assert ctl.state["errors"] == {"publish:fp":"timeout"}
    assert ctl.state["retired_staging_errors"]["staging:two:fp"]["allocation"] == "allocated"


def test_output_hash_uses_a_pinned_cloud_body_with_a_local_fallback(monkeypatch):
    if not shutil.which("maflow") and not (Path.home() / ".local/bin/maflow").is_file():
        pytest.skip("maflow account client")
    import tide_cloud_submit
    from tide_cloud_results import readback
    digest = "a"*64
    node = {"id":"allocated-job"}

    class Store:
        def head(self, key):
            return {"etag":"v1", "version":"1", "size":70}

        def stream(self, key, *, expected, etag):
            assert expected == digest and etag == "v1"
            return self.head(key)

    def remote(node, store, key, checksum, size):
        return {"sha256":checksum, "size":size}
    monkeypatch.setattr(tide_cloud_submit, "verify_object", remote)
    assert readback(Store(), "key", digest, 70, node)["verified_on"] == "guiyang/allocated-job"
    def unavailable(*args):
        raise ConnectionError()
    monkeypatch.setattr(tide_cloud_submit, "verify_object", unavailable)
    assert readback(Store(), "key", digest, 70, node)["verified_on"] == "client"


def test_local_stage_a_keeps_long_seeds_apart_and_excludes_stage_b():
    from tide_local_cpu import stage_a_placements
    card = dict(core=0, aicpu_percent_chip=0, health="OK", processes=[], total=64*2**30, used=5*2**30)
    base = dict(backend="npu", phase="a3", hbm_mib=61952, ram_mib=4096)
    rows = [dict(base, id="long"), dict(base, id="short", hbm_mib=1024), dict(base,id="formal",phase="b"),
            dict(base, id="ctrl-preflight-stage-b-shape", phase="preflight")]
    policy = dict(pinned={"long":{"chip":5,"hbm_mib":4096}}, other_chips=[2,7], minimum_hbm_mib=4096,
                  minimum_ram_mib=6144, max_aicore_percent=15, max_aicpu_percent=20)
    cards = {"5":card, "7":card, "2":{**card, "aicpu_percent_chip":90}}
    selected = list(stage_a_placements(rows, policy, [], cards))
    assert [(r["id"],r["local_chip"],r["hbm_mib"]) for r in selected] == [("long",5,4096),("short",7,4096)]
    assert list(stage_a_placements(rows, policy, [{"row":r} for r in selected], cards)) == []


def test_returning_formals_use_measured_hbm_and_preserve_other_owners():
    from tide_local_cpu import stage_a_placements
    card = dict(core=0, aicpu_percent_chip=0, health="OK", processes=[], total=64*2**30, used=22*2**30)
    policy = dict(pinned={}, other_chips=[2], minimum_hbm_mib=4096, minimum_ram_mib=6144,
                  max_aicore_percent=15, max_aicpu_percent=20)
    row = dict(backend="npu", phase="b", hbm_mib=60416, ram_mib=6144, id="return", fingerprint="one")
    rows = [dict(row,id="older",fingerprint="two",hbm_mib=8192),row]
    cards = {str(i):card for i in range(4)}
    cards["0"] = {**card,"aicpu_percent_chip":80}
    selected = list(stage_a_placements(rows,policy,[],cards,returning={"one":{"hbm_mib":11264}},occupied={1}))
    assert [(r["id"],r["local_chip"],r["hbm_mib"]) for r in selected] == [("return",3,11264)]


def test_stage_scope_blocks_claim_replays_and_calibration_on_restart(tmp_path):
    from tide_cloud_allocation import stage_a_only
    from tide_cloud_controller import Controller
    from tide_calibration import serve
    control = tmp_path / "control"
    production = control / "payload/production.json"
    write(production, {})
    binding = sha(production)
    assert not stage_a_only(control, binding)
    path = control / "execution-scope.json"
    scope = dict(schema="tide-r3-execution-scope/v1", production_sha256=binding, stage="a")
    write(path, scope)
    assert stage_a_only(control, binding)
    with pytest.raises(ValueError):
        stage_a_only(control, "another-production")
    ctl = Controller.__new__(Controller)
    ctl.stage_a_only = True
    ctl.publish_local([(dict(id="formal", phase="b"),"old"),
                       (dict(id="model-preflight-stage-b-shape",phase="preflight"),None)])
    serve(tmp_path / "calibration", control)
    assert not (tmp_path / "calibration/dispatch.json").exists()
    write(path, {**scope, "stage":"all"})
    assert not stage_a_only(control, binding)
