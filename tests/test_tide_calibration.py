from pathlib import Path
import sys
import time
from contextlib import nullcontext
from types import ModuleType
import json

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tide_calibration import Coordinator, board_room, calibration_load, own_progress, pending_boards
from tide_calibration_finish import archive_record, persistent_reversals, seal_cohort
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL, SEEDS, freeze_rule, pairs, raw
from tide_calibration_products import replay_documents, withdraw_unstarted
from tide_portable import sha, write
from tide_segmented_worker import block_chain,wait_for_selection


def test_inspect_allocation_during_a_missing_queue_observation(monkeypatch):
    import base64
    import subprocess
    import zlib
    import tide_calibration as calibration
    node = dict(name='allocation', id='platform', runq_sha256='frozen', queue=None)
    monkeypatch.setattr(calibration, 'pinned_ssh', lambda _: ['ssh'])
    def run(cmd, *, input, **kwargs):
        request = json.loads(zlib.decompress(base64.b64decode(input)))
        assert request['payload']['runq'] == 'frozen'
        return subprocess.CompletedProcess(cmd, 0, b'{"read":true}', b'')
    monkeypatch.setattr(calibration.subprocess, 'run', run)
    assert calibration.remote(node, {'action':'a3_handoff_inspect'}, {}) == {'read':True}
    with pytest.raises(ValueError, match='runq identity'):
        calibration.remote({**node, 'queue':{'runq_sha256':'other'}}, {'action':'a3_handoff_inspect'}, {})


def recipe():
    cases={f's{i}-g{b}r{w}':{'prefix_case':None} for i in range(3) for b,w in ((2,1),(16,2))}
    cases['s2-prefix']={}
    cases['s2-g16r2']['prefix_case']='s2-prefix'
    cases['s2-g2r1']['prefix_case']='s2-prefix'
    return dict(original_batch=2,candidates=[(16,2)],formal_sha256='native',cases=cases)


def test_local_calibration_keeps_same_plan_and_latest_recoverable_rank(tmp_path):
    from types import SimpleNamespace
    from tide_calibration_local import LocalCalibration
    from tide_portable import read
    study=LocalCalibration.__new__(LocalCalibration)
    study.cache=tmp_path/'cache'
    study.cache.mkdir()
    blob=tmp_path/'rank.pt'
    blob.write_bytes(b'checkpoint')
    checksum=sha(blob)
    blob.rename(study.cache/checksum)
    study.ctl=SimpleNamespace(area=tmp_path)
    area=tmp_path/'model'
    write(area/'plan.json',{'model':'a'})
    claim=dict(binding='h',case='s0',until=100)
    rank=dict(sha256=checksum,task_id='task',tokens=70,coverage='docs',path='/cloud/rank.pt')
    saved=dict(plan=sha(area/'plan.json'),case='s0',tokens=70,coverage='docs',ranks=[rank])
    study.saved={('h','s0'):[dict(saved,tokens=65),saved]}
    case=dict(start=50,ranks=1,task='task')
    study.install_resume(area,claim,case)
    path=area/'out/s0/resume.json'
    local=read(path)
    assert local==dict(saved,ranks=[dict(rank,path=str(study.cache/checksum))])
    write(path,dict(local,tokens=75))
    study.install_resume(area,claim,case)
    assert read(path)['tokens']==75
    path.unlink()
    study.saved[('h','s0')]=[dict(saved,plan='different')]
    with pytest.raises(ValueError,match='different calibration parent'):
        study.install_resume(area,claim,case)


def sample(limit):
    points={}
    for i,seed in enumerate(SEEDS[:2]):
        for b,w in ((2,1),(16,2)):
            points[f's{i}-g{b}r{w}@{limit}']=dict(seed=seed,model='m',parent=str(seed),coverage='docs'+str(seed),stream_rng='rng',
                tokens=limit,selection_tokens=16384,plan='frozen',nll=4+i*.08+(0.04 if b==16 else 0),rate=b*10,
                chip_hours=1,peak_mib=16000)
    return points


def test_quality_compares_both_seeds_speed_and_the_actual_documents():
    p=recipe();end=sample(SCREEN)
    rule=freeze_rule(p,end,SCREEN)
    assert rule['batch']==16 and all(x['delta_nll']>.02 for x in rule['pairs'])
    assert freeze_rule(p,end,SCREEN,{(16,2)}) is None
    end['s1-g16r2@'+str(SCREEN)]['rate']=18
    assert freeze_rule(p,end,SCREEN) is None
    del end['s1-g16r2@'+str(SCREEN)]
    assert freeze_rule(p,end,SCREEN) is None
    end['s0-g16r2@'+str(SCREEN)]['coverage']='different'
    with pytest.raises(ValueError,match='exposures'):pairs(p,end,SCREEN,0)


def test_archived_short_fork_precedes_follow_and_each_audited_model_advances_independently(tmp_path):
    c=Coordinator.__new__(Coordinator);c.area=tmp_path;c.spec=lambda _:recipe();c.save=lambda:None
    row=dict(binding='h',formal=True,family='tide',legacy_hours=100)
    end={'h':sample(SCREEN)};decisions={}
    never=c.frontier('m',row,end,decisions,True)
    assert not any(limit==FOLLOW for _,_,limit in never) and not decisions
    for name in end['h']:write(tmp_path/'published/h'/(name+'.json'),{})
    jobs=c.frontier('m',row,end,decisions,True)
    assert {name for _,name,limit in jobs if limit==FOLLOW}=={'s0-g2r1','s1-g2r1','s0-g16r2','s1-g16r2'}
    end['h'].update(sample(FOLLOW));end['h']['s2-prefix@'+str(MI)]={'tokens':MI}
    jobs=c.frontier('m',row,end,decisions,True)
    assert decisions['h']['batch']==16 and any(j[1:]==('s2-g16r2',FORMAL) for j in jobs)
    old=decisions['h'].copy()
    assert c.frontier('m',row,end,decisions,True)=={(-250,'s2-g16r2',FORMAL)} and decisions['h']==old
    provisional={**row,'formal':False}
    assert not any(case.startswith('s2-') for _,case,_ in c.frontier('m',provisional,end,{},True))


def test_exhausted_candidate_uses_the_audited_recipe_and_records_the_reason(tmp_path):
    c=Coordinator.__new__(Coordinator);c.area=tmp_path;c.spec=lambda _:recipe();c.save=lambda:None
    d={};row=dict(binding='h',formal=True,family='tide',legacy_hours=100)
    jobs=c.frontier('m',row,{},d,True,{('h','s0-g16r2',SCREEN)})
    assert d['h']['basis']=='audited_original_no_feasible_paired_alternative' and d['h']['batch']==2
    assert {case for _,case,_ in jobs}=={'s2-prefix'}


def test_audited_near_complete_formal_prefix_can_run_before_the_suffix_is_chosen(tmp_path):
    c=Coordinator.__new__(Coordinator);c.area=tmp_path
    spec=recipe();spec['cases']['s2-prefix']={'parent':{'sha256':'formal-parent'},'start':MI-85504}
    c.spec=lambda _:spec
    row=dict(binding='h',formal=True,family='tide',legacy_hours=52)
    jobs=c.frontier('m',row,{},{})
    assert min(jobs)[1:]==('s2-prefix',MI)
    assert not any(name.startswith('s2-g') for _,name,_ in jobs)
    spec['cases']['s2-prefix']['start']=MI//4
    assert not min(c.frontier('m',row,{},{}))[1].startswith('s2-')


def test_ranking_vote_requires_both_seeds_and_the_same_two_configurations():
    r=dict(subject='m',control='c',tokens=FOLLOW,subject_batch=16,subject_ranks=2,control_batch=32,control_ranks=1,
           original_gap=-.2,switched_gap=.05,reversal=True,seed=SEEDS[0])
    assert not persistent_reversals([r,{**r,'seed':SEEDS[1],'subject_batch':8}])
    assert not persistent_reversals([r,{**r,'seed':SEEDS[1],'original_gap':.1}])
    assert persistent_reversals([r,{**r,'seed':SEEDS[1]}])=={('m',FOLLOW,16,2),('c',FOLLOW,32,1)}


def test_confirmation_seals_all_new_formals_and_all_final_relations(tmp_path):
    sub=[{'id':f'm{i}'} for i in range(344)]
    controls=[{'id':'control'}]
    matches=[dict(subject_id=m['id'],control_id='control',kind=k) for m in sub for k in ('dense_total','dense_active','moe_joint')]
    write(tmp_path/'model-manifest.json',dict(subjects=sub,models=sub+controls))
    write(tmp_path/'control-catalog.json',dict(models=controls,matches=matches))
    write(tmp_path/'stage-a-report.json',dict(status='passed'))
    rows={m['id']:dict(formal=True,binding=m['id']) for m in sub+controls}
    d={m:dict(model_binding=m,old_formal_sha256='old',batch=16,ranks=2) for m in rows}
    name='s2-g16r2@'+str(FORMAL)
    end={m:{name:dict(model=m,seed=SEEDS[2],tokens=FORMAL,selection_tokens=16384,nll=4.,plan=m,batch=16,world=2,
                      checkpoints=[{'sha256':'a'},{'sha256':'b'}])} for m in rows}
    assert seal_cohort(tmp_path,rows,d,{**end,'m2':{}},'manifest','audit') is None
    assert len(seal_cohort(tmp_path,rows,d,end,'manifest','audit')['models'])==345
    end['m2'][name]['seed']=SEEDS[0]
    with pytest.raises(ValueError,match='formal'):seal_cohort(tmp_path,rows,d,end,'manifest','audit')
    write(tmp_path/'control-catalog.json',dict(models=controls,matches=matches[1:]+matches[-1:]))
    with pytest.raises(ValueError,match='catalog'):seal_cohort(tmp_path,rows,d,end,'manifest','audit')


def test_publication_marker_is_written_only_after_an_identical_east_readback(tmp_path):
    class Store:
        def put_bytes(self,k,b):self.body=b
        def get_bytes(self,k):return self.body if self.ok else b'wrong'
    s=Store();s.ok=False;f=tmp_path/'held'/'model.json'
    with pytest.raises(ValueError,match='differs'):archive_record(s,'entry',f,{'nll':4})
    assert not f.exists()
    s.ok=True;archive_record(s,'entry',f,{'nll':4})
    assert f.exists() and s.body==raw({'nll':4})


def test_rank_placement_requires_distinct_boards_and_live_host_and_chip_capacity():
    chip=dict(health='OK',processes=[],used=1024**3,total=32*1024**3,core=0)
    card=dict(process_table_observed=True,chips={'0':chip,'1':chip})
    node={'queue':dict(at=time.time(),host_admission=dict(free_threads=8,free_ram_mib=32768),
                       workers=[dict(state='serving',cards={'0':card,'1':card})])}
    assert board_room(node,set(),12000,2,16000)==[0,1]
    assert not board_room(node,{0},12000,2,16000)
    assert not board_room(node,set(),32000,2,16000)
    assert not board_room(node,set(),12000,2,17000)
    assert not board_room(node,set(),12000,2,16000,measured_reservations=True)
    chip['admissible_bytes']=10*1024**3
    assert not board_room(node,set(),12000,2,16000,measured_reservations=True)
    chip['admissible_bytes']=20*1024**3
    assert board_room(node,set(),12000,2,16000,measured_reservations=True)==[0,1]
    node['queue']['at']-=250
    assert not board_room(node,set(),12000,1,100)


def test_retry_cannot_inherit_a_prior_ranks_progress_before_its_first_update():
    claim=dict(job='car-4',case='s0-g32r4',at=100,queue=[{'id':9}])
    progress=dict(allocation='car-4',case='s0-g32r4',job='9',at=102,tokens=SCREEN)
    assert own_progress(claim,progress)
    assert not own_progress(claim,{**progress,'allocation':'car-2r'})
    assert not own_progress(claim,{**progress,'job':'8'})
    assert not own_progress(claim,{**progress,'at':99})
    assert not own_progress({**claim,'queue':[{}]},progress)


def test_shared_chip_usage_counts_ranks_separately_from_distinct_allocation_chips():
    def claim(job, allocation, rank, state):
        return dict(job=job,allocation=allocation,binding='plan',case='s0-prefix',at=1,boards=[0],
                    queue=[dict(id=rank,state=state,chip=dict(physical=1))],
                    progress=dict(allocation=job,job=str(rank),case='s0-prefix',at=2,tokens=256))
    jobs={rank:claim(job,allocation,rank,state) for rank,job,allocation,state in (
          (10,'a','alpha','running'),(11,'a','alpha','running'),(12,'b','beta','running'),
          (13,'b','beta','completed'),(14,'b','beta','queued'))}
    load=calibration_load(jobs,lambda _:dict(cases={'s0-prefix':{'start':0}}))
    assert load['training_chips']==2 and load['training_ranks']==3 and load['requested_ranks']==5
    assert load['counts']=={'training':3,'checking':1,'submitted':1}


def test_small_fill_preserves_the_large_boards_needed_together():
    def card(n):
        chip=dict(health='OK',processes=[],used=0,total=n*1024**3,admissible_bytes=n*1024**3)
        return dict(process_table_observed=True,chips={'0':chip})
    node={'queue':dict(at=time.time(),host_admission=dict(free_threads=64,free_ram_mib=256000),
                       workers=[dict(state='serving',cards={'0':card(60),'1':card(58),'2':card(24)})])}
    assert board_room(node,set(),10240,1,16000)==[2]
    assert board_room(node,set(),53000,2,32000,measured_reservations=True)==[0,1]


def test_queued_rank_with_a_chip_reservation_keeps_the_sibling_chip_available():
    def card(board):
        return dict(process_table_observed=True,chips={str(i):dict(physical=i,health='OK',processes=[],used=0,
                    total=60*1024**3,admissible_bytes=60*1024**3) for i in (board*2,board*2+1)})
    hold=dict(job=548,card=4,chip=8,shared=False)
    worker=dict(state='serving',cards={'4':card(4),'5':card(5)},chip_reservations=[hold])
    node={'queue':dict(at=time.time(),tasks=[dict(key='first-r0',id=548,state='queued')],workers=[worker],
                       host_admission=dict(free_threads=32,free_ram_mib=256000))}
    claims=[dict(key='first',boards=[4])]
    assert not pending_boards(node,claims)
    assert set(board_room(node,pending_boards(node,claims),56000,2,64000,measured_reservations=True))=={4,5}
    worker['cards']['4']['chips']['9']['admissible_bytes']=0
    assert not board_room(node,pending_boards(node,claims),56000,2,64000,measured_reservations=True)
    hold['shared']=True
    assert pending_boards(node,claims)=={4} and not board_room(node,set(),10240,2,16000)
    hold.update(shared=False,job=549)
    assert pending_boards(node,claims)=={4}


def test_formal_document_replay_detects_another_training_stream():
    from pilotlab.worker import digest_tree
    class Store:
        def sample_batch(self,split,batch,n,rng):
            assert split=='train'
            return rng.integers(100,size=(batch,n+1))
    s=Store();rng=np.random.default_rng(42)
    parent={'tokens':8,'stream':{'cursor':4,'rng':rng.bit_generator.state}}
    block=s.sample_batch('train',4,4,rng)
    rec=dict(tokens=24,coverage=block_chain('00'*32,block),stream_rng=digest_tree(rng.bit_generator.state))
    case=dict(start=8,batch=4);task=dict(sequence_length=2,stream_chunks=2)
    assert np.array_equal(replay_documents(s,task,case,rec,parent),block)
    with pytest.raises(ValueError,match='replay'):replay_documents(s,task,case,{**rec,'coverage':'changed'},parent)


def test_slow_selection_has_its_own_generation_scoped_host_barrier(tmp_path,monkeypatch):
    import tide_segmented_worker as worker
    calls=[]
    def finish(_):
        calls.append('rank zero completed selection')
        wait_for_selection(tmp_path,'plan','case',2,SCREEN,0,time.time()+2)
    monkeypatch.setattr(worker.time,'sleep',finish)
    wait_for_selection(tmp_path,'plan','case',1,SCREEN,0,time.time()+2)
    wait_for_selection(tmp_path,'plan','case',2,SCREEN,1,time.time()+2)
    assert len(calls)==1
    with pytest.raises(ValueError,match='another generation'):
        wait_for_selection(tmp_path,'different','case',2,SCREEN,1,time.time()+2)


def test_relocating_queued_gang_leaves_every_started_rank_running(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,'path',list(sys.path))
    db=type('DB',(),{'close':lambda self:None})()
    entries={};changed=[]
    for name in ('runqlib','runqlib.store','runqlib.runtime'):
        monkeypatch.setitem(sys.modules,name,ModuleType(name))
    store=sys.modules['runqlib.store']
    store.connect=lambda _:db;store.lookup=lambda _,key:entries[key];store.write=lambda _:nullcontext()
    sys.modules['runqlib.runtime'].change=lambda db,i,*args,**kwargs:changed.append(i)
    work=tmp_path/'work';area=tmp_path/'model'
    (work/'tide-runq-state').mkdir(parents=True);(work/'tide-runq-state/queue.sqlite3').touch()
    script=tmp_path/'tide_calibration_node.py';script.write_text('frozen')
    write(area/'plan.json',{'bundle':{script.name:sha(script)}})
    key='sc30-example';claim=dict(key=key,job='node',allocation='id',binding='h',plan=sha(area/'plan.json'),boards=[0,1],case='s0-g16r2',until=SCREEN)
    write(area/'claims'/(key+'.json'),claim)
    observed=[]
    for i in (0,1):
        full=key+'-r'+str(i);obs=dict(id=i+1,generation=0)
        observed.append(obs)
        argv=[str(script),'rank',str(area),claim['case'],str(SCREEN),key,str(i)]
        entries[full]=dict(**obs,job_key=full,state='queued',started=None,pid=None,ticks=None,spec=json.dumps({'command':{'argv':argv}}))
    p=dict(key=key,binding='h',job='node',id='id',queue=observed)
    entries[key+'-r1']['state']='starting'
    assert not withdraw_unstarted(work,area,p)['withdrawn'] and not changed
    entries[key+'-r1']['state']='queued'
    assert withdraw_unstarted(work,area,p)['withdrawn'] and changed==[1,2]


def test_a3_fork_pairs_require_same_ordered_exposure_and_same_batch_updates():
    from tide_a3_handoff_study import compare

    cpu = dict(plan="binding", parent="cpu-checkpoint", seed=1, target=32768, boundary=24576,
               batch=2, coverage="documents", stream_rng="end", updates=[dict(step=7, tokens=32768,
               input_sha256="input", lr=.001, loss=3.0, grad_norm=2.0)], timing=dict(rate=10), activity=dict(backbone_total_parameters=100,
               mean_active_backbone_parameters=30, measured_external_tokens=256),
               selection=dict(tokens=16384, split="selection", nll=5.0))
    npu = {**cpu, "timing":dict(rate=20), "memory":dict(npu_peak_reserved_bytes=3*2**30),
           "updates":[dict(cpu["updates"][0],loss=3.25,grad_norm=1.5)],
           "selection":{**cpu["selection"], "nll":5.04}}
    pair = compare(cpu,npu)
    assert pair["speedup"] == 2 and pair["delta_nll"] == pytest.approx(.04)
    assert pair["max_abs_update_deltas"] == {"loss":.25, "grad_norm":.5}
    with pytest.raises(ValueError, match="update inputs"):
        compare(cpu,{**npu, "updates":[dict(cpu["updates"][0], input_sha256="another")]})
    with pytest.raises(ValueError, match="ordered training"):
        compare(cpu,{**npu, "batch":4, "coverage":"other-documents"})
