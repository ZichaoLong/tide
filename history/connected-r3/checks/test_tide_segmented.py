import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import tide_segmented_study as study
from tide_portable import sha, write
from tide_segmented_archive import STUDIES, archive_endpoint, archive_inputs, restore_endpoint
from tide_segmented_worker import block_chain, segmented_steps, switch_tokens


class MemoryStore:
    def __init__(self):
        self.bodies={}

    def head(self,k):
        b=self.bodies.get(k)
        if b is not None:
            return dict(size=len(b),sha256=hashlib.sha256(b).hexdigest())

    def put_file(self,k,path,sha256):
        assert sha(path)==sha256
        self.bodies[k]=path.read_bytes()

    def put_bytes(self,k,data):
        self.bodies[k]=data

    def get_bytes(self,k,**_):
        return self.bodies[k]

    def download(self,k,path,sha256):
        path.write_bytes(self.bodies[k])
        assert sha(path)==sha256


def test_switch_is_at_natural_reset_and_keeps_replica_independent_coverage():
    assert switch_tokens(828672,1,4,128,4)==829440
    assert switch_tokens(2**20,2,4,128,4)==2**20
    data=np.arange(24).reshape(4,6)
    origin='00'*32
    assert block_chain(origin,data)==block_chain(block_chain(origin,data[:2]),data[2:])
    assert block_chain(origin,data)!=block_chain(origin,data[::-1])
    task=dict(batch_size=2,sequence_length=128,stream_chunks=4)
    case=dict(start=2**20,batch=4,target=2**21)
    assert segmented_steps(task,case,2**21)==4096+2048
    with pytest.raises(ValueError):
        segmented_steps(task,case,2**20+128)


def test_parallel_logits_keep_rank_local_measured_work_outside_the_gradient_return(monkeypatch):
    import torch
    import benchmark_tide_data_parallel as bench
    from pilotlab.models import LMOutput
    class Model(torch.nn.Module):
        def forward(self,x,state,record_work=False):
            return LMOutput(x*2,state+x,{'tokens':len(x)} if record_work else None)
    class LocalDDP(torch.nn.Module):
        def __init__(self,module,**kwargs):
            super().__init__()
            self.module=module
        def forward(self,*args):
            return self.module(*args)
    monkeypatch.setattr(bench,'DistributedDataParallel',LocalDDP)
    m=bench.ParallelTide(Model(),torch.device('cpu'))
    x=torch.ones(4,requires_grad=True)
    sample=m(x,x,record_work=True)
    sample.logits.sum().backward()
    assert torch.all(x.grad==2) and not sample.state.requires_grad and sample.work=={'tokens':4}
    assert m(x,x).work is None


def rank_files(area):
    key='m388-s1-candidate'
    case=dict(task='m388-s1',kind='candidate',family='388',start=study.MI,target=study.MI*2,batch=4,ranks=2,
              eval_tokens=16384,parent={'sha256':'p'})
    (area/'objects').mkdir(parents=True)
    (area/'objects/p.pt').write_bytes(b'p')
    case['parent']['sha256']=sha(area/'objects/p.pt')
    (area/'objects/p.pt').rename(area/'objects'/(case['parent']['sha256']+'.pt'))
    task=area/'frozen/tasks/m388-s1.json'
    write(task,dict(seed=1,batch_size=1,sequence_length=128,stream_chunks=4))
    write(area/'frozen/freeze.json',{'files':{'tasks/m388-s1.json':{'sha256':sha(task)}}})
    plan=dict(cases={key:case},tasks={'m388-s1':sha(task)},inputs={},freeze_sha256=sha(area/'frozen/freeze.json'))
    write(area/'plan.json',plan)
    digest=sha(area/'plan.json')
    out=area/'out'/key
    (out/'checkpoints').mkdir(parents=True)
    base=dict(plan=digest,case=key,parent=case['parent']['sha256'],coverage='blocks',tokens=case['target'],steps=10240,
              seed=1,world=2,batch=4)
    parts=[]
    for i in range(2):
        dest=out/'checkpoints'/f'g1-t2097152-r{i}.pt'
        dest.write_bytes(bytes([i]))
        parts.append(dict(sha256=sha(dest),path=str(dest),task_id=case['task'],tokens=case['target'],
                          parameters='common',coverage='blocks'))
        write(out/f'done-{i}.json',{**base,'rank':i,'elapsed_seconds':3+i})
    write(out/'resume.json',{**base,'ranks':parts})
    write(out/'selection-2097152.json',{**base,'rank':0,'selection':dict(split='selection',tokens=16384,
          requested_tokens=16384,status='completed',nll=5.0),'elapsed_seconds':3})
    return plan,key,digest,out


def test_archive_restores_distinct_rank_owners_in_a_new_directory(tmp_path):
    area=tmp_path/'source'
    plan,key,digest,out=rank_files(area)
    assert study.result(area,plan,key,2*study.MI)['elapsed_seconds']==4
    store=MemoryStore()
    archive_inputs(area,store,STUDIES+'/'+digest)
    entry=archive_endpoint(area,plan,key,store,STUDIES+'/'+digest)
    dest=tmp_path/'another-host'
    restored=restore_endpoint(dest,digest,key,store)
    assert restored==entry
    info=json.loads((dest/'out'/key/'resume.json').read_bytes())
    assert [Path(p['path']).read_bytes() for p in info['ranks']]==[b'\x00',b'\x01']
    assert all(Path(p['path']).is_relative_to(dest) for p in info['ranks'])
    assert sha(dest/'receipts'/key/'resume.json')==sha(out/'resume.json')
    done=out/'done-1.json'
    bad=json.loads(done.read_bytes())
    for field,value in (('seed',2),('parent','wrong'),('steps',10241),('rank',0)):
        write(done,{**bad,field:value})
        with pytest.raises(ValueError):
            study.result(area,plan,key,2*study.MI)


def test_full_arm_requires_both_seed_screens_and_one_slot():
    plan={'full_priority':['388','475'],'nll_margin':0.02,'families':{'388':{},'475':{}}}
    p={role+f:{'status':'passed','pairs':{}} for role in ('m','c') for f in plan['full_priority']}
    assert study.choose_full(plan,p)=='388'
    p['c388']['status']='quality_outside_margin'
    assert study.choose_full(plan,p)=='475'
    p['m475']['status']='quality_pass_speed_below_target'
    assert study.choose_full(plan,p) is None
    p['m388']['pairs']['1/2']={'small_nll':4.1,'switched_nll':3.99}
    p['c388']['pairs']['1/2']={'small_nll':4.0,'switched_nll':4.0}
    effect=study.control_effects(plan,p)['388/1/2']
    assert effect['rank_reversed'] and effect['close_rank']
    assert effect['difference_in_differences']==pytest.approx(-0.11)


def test_retry_preserves_first_runq_request_and_reserved_rank(tmp_path,monkeypatch):
    key='m388-s1-short'
    plan=dict(cases={key:dict(task='m388-s1',ranks=1,family='388',kind='short',start=0,target=8192)},families={},
              seeds=[1],inputs={},full_priority=[],deadline=study.time.time()+5000,study='test')
    write(tmp_path/'plan.json',plan)
    state=dict(plan=sha(tmp_path/'plan.json'),submissions={})
    captured=[]
    now=[1000.]
    monkeypatch.setattr(study.time,'time',lambda:now[0])
    monkeypatch.setattr(study.time,'sleep',lambda _:None)
    monkeypatch.setattr(study,'place',lambda *args:[0])
    queue={'jobs':[], 'limits':{'threads':320,'ram':None}, 'requested_threads':0,'available_ram_bytes':2**40}
    def rq(verb,*args):
        if verb=='status':
            return queue
        if verb=='devices':
            return {'cards':{}}
        captured.append(args)
        if len(captured)==1:
            raise RuntimeError('lost ack')
        return {'id':33}
    monkeypatch.setattr(study,'rq',rq)
    with pytest.raises(RuntimeError,match='lost ack'):
        study.tick(tmp_path,plan,state)
    now[0]+=18
    study.tick(tmp_path,plan,json.loads((tmp_path/'dispatch.json').read_bytes()))
    assert len(captured)==2 and captured[0]==captured[1]
    assert 'reserved' in study.LIVE


def test_prefix_failure_is_terminal_for_dependent_cases(tmp_path,monkeypatch):
    cases={'c388-s1-prefix':dict(task='c388-s1',family='388',ranks=1,kind='prefix'),
           'c388-s1-candidate':dict(task='c388-s1',family='388',ranks=1,kind='candidate',prefix_case='c388-s1-prefix')}
    plan=dict(cases=cases,families={},seeds=[1],inputs={},full_priority=[],study='x')
    write(tmp_path/'plan.json',plan)
    state=dict(plan=sha(tmp_path/'plan.json'),submissions={'c388-s1-prefix':dict(terminal='rank_failed',cards=[0],
               generation=1,created=0,jobs={'0':1})})
    monkeypatch.setattr(study.time,'sleep',lambda _:None)
    monkeypatch.setattr(study,'rq',lambda key:{'jobs':[],'limits':{'threads':320,'ram':None},
        'requested_threads':0,'available_ram_bytes':2**40} if key=='status' else {'cards':{}})
    assert study.tick(tmp_path,plan,state)['cases']=={'c388-s1-prefix':'rank_failed','c388-s1-candidate':'prefix_failed'}


def test_substantial_saving_uses_fastest_real_baseline_and_remaining_study_budget():
    family='388'
    plan=dict(full_priority=[family],seeds=[1,2],deadline=110*3600,cases={'prefix':dict(conditional_full=True,
              family=family,kind='prefix',target=study.MI,start=study.MI//2)})
    policy=dict(minimum_speedup=1.5,minimum_hours_saved=24,maximum_switch_hours=96,
                native_a3={f'm388-s{i}':{'tokens_per_second':18.} for i in (1,2)})
    pairs={f'{i}/{2*study.MI}':dict(remaining_from_switch_hours=80) for i in (1,2)}
    packed=dict(m388=dict(status='quality_pass_speed_below_target',pairs=pairs),c388=dict(status='passed'))
    check=lambda live,now: all(r['qualifies'] for r in study.substantial_savings(plan,packed,policy,live,now)[family])
    assert check({},0) and not check({family:40.},0) and not check({},40*3600)


def test_formal_comparison_waits_for_native_endpoint_and_rejects_wrong_production(tmp_path):
    from tide_segmented_formal import status
    area,control=tmp_path/'fork',tmp_path/'prod'
    case='m388-s11-full'
    write(area/'plan.json',dict(production_sha256='prod',families={'388':{'formal_sha256':'fp'}},
                                cases={case:dict(family='388',kind='full',ranks=2)}))
    write(area/'dispatch.json',dict(full_family='388'))
    assert status(area,control)['state']=='awaiting_full_fork'
    for i in range(2):
        write(area/'out'/case/f'done-{i}.json',{})
    assert status(area,control)['state']=='awaiting_runq_wall'
    write(area/'out'/case/'runq-timing.json',{})
    write(control/'state.json',dict(production_sha256='prod',accepted={}))
    assert status(area,control)['state']=='awaiting_original_formal'
    write(control/'state.json',dict(production_sha256='wrong',accepted={}))
    with pytest.raises(ValueError,match='production'):
        status(area,control)
