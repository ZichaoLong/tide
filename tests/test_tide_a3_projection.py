"""Independent fork reports may add speculative work but cannot open the native gate."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pilotlab.cloud_campaign3 import CloudCampaign, projected_extra
from tide_a3_projection import agreement, endpoint
from tide_portable import read, sha, write


def test_two_mi_estimates_use_live_progress_and_the_matching_selection_time(tmp_path):
    import json
    from tide_a3_handoff_study import endpoint_times
    task=tmp_path/'task.json'
    write(task,dict(target_tokens=2000))
    source=dict(task=task,original_output=tmp_path)
    log=[dict(step=i,tokens=400+i*100,time_unix=20+i*10,loss=5.,grad_norm=1.) for i in range(3)]
    (tmp_path/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in log))
    cpu=dict(short=dict(selection=dict(seconds=12)))
    cloud=dict(short=dict(selection=dict(seconds=5)),
               progress=dict(at=54,tokens=1000,target=2000,timing=dict(rate=20)))
    arms={'cpu-b2':cpu,'npu-b2':{'short':cloud['short'],'progress':dict(target=900)},'npu-b4':cloud}
    result=endpoint_times(source,arms,{})
    assert set(result)=={'native-cpu-b2','npu-b4'}
    assert result['native-cpu-b2']['estimated']==192
    assert result['npu-b4']['estimated']==109
    cloud['full']=dict(finished=107)
    actual=endpoint_times(source,arms,dict(status='completed',validation_final={'status':'completed'},finished_unix=190))
    assert actual['npu-b4']==dict(finished=107,tokens=2000,target=2000)
    assert actual['native-cpu-b2']['finished']==190


def test_only_complete_bound_full_endpoint_enters_projection(tmp_path):
    p=tmp_path
    task=dict(seed=1,sequence_length=128,target_tokens=2**21)
    write(p/'task.json',task)
    ident=dict(seed=1,native_id='native',parent={'sha256':'parent'},fingerprint=sha(p/'task.json'))
    write(p/'plan.json',dict(seed=1,task='native',parent=ident['parent'],fingerprint=ident['fingerprint']))
    h=sha(p/'plan.json')
    key=f'k8a3-{h[:16]}-npu-b4-full-g1'
    write(p/(key+'.json'),dict(key=key,ack={'key':key},job='car',allocation='gui'))
    queue={key:dict(key=key,state='completed',rc=0,id=5,chip={'physical':2})}
    docs=dict(coverage='blocks',stream_rng='rng')
    write(p/'expected-documents.json',dict(parent='parent',endpoints={str(2**21):docs}))
    r=dict(**docs,plan=h,parent='parent',seed=1,site='car',runq=5,chip='2',batch=4,backend='npu:0',target=2**21,finished=300,
           timing=dict(to_tokens=2**21),checkpoint=dict(tokens=2**21,size_bytes=100,sha256='weights'),
           activity=dict(measured_external_tokens=512),selection=dict(status='completed',split='selection',tokens=16384,nll=5.))
    write(p/'npu-b4/full.json',r)
    assert endpoint(p,ident,queue) is None
    marker=dict(endpoint=sha(p/'npu-b4/full.json'),size=100,sha256='weights',verified_sha256='weights',
                checkpoint_location='guiyang',object='r3/objects/sha256/weights')
    write(p/'published/npu-b4-full.json',marker)
    assert endpoint(p,ident,{}) is None
    assert endpoint(p,ident,queue)['report_sha256']==marker['endpoint']
    write(p/'published/npu-b4-full.json',{**marker,'queue':queue[key]})
    assert endpoint(p,ident,{})['report_sha256']==marker['endpoint']
    write(p/'expected-documents.json',dict(parent='parent',endpoints={str(2**21):{**docs,'coverage':'different'}}))
    with pytest.raises(ValueError,match='provenance'):
        endpoint(p,ident,queue)


def test_native_dispatch_adds_only_new_controls_and_reconciles_per_relationship(tmp_path):
    early=dict(through='a3',production_sha256='batch',models=[{'id':'old'}],allocations={'car':'uuid'},admitted=['old'])
    path=tmp_path/'early-control-full.json'
    write(path,early)
    kinds=('dense_total','dense_active','moe_joint')
    matches=[dict(subject_id='m',kind=k,control_id=c) for k,c in zip(kinds,('old','new','old'))]
    spec=dict(schema='tide-r3-k8-control-projection/v1',native_first=False,production_sha256='batch',
              early_sha256=sha(path),models=[{'id':'new'}],matches=matches)
    write(tmp_path/'early-control-k8.json',spec)
    calls=[]
    owner=SimpleNamespace(output=tmp_path,subjects=[{'id':'m'}],selected={},models=[{'id':'m'}],
                          run_flow=lambda model,**kw:calls.append((model['id'],kw)),
                          report_forecast=lambda resources:None,manifest=lambda:{},
                          rolling_formal=lambda *args:([],[]),response=lambda phase:phase)
    assert CloudCampaign.stages(owner,{})=='stage-a-subjects'
    assert calls==[('m',{}),('old',{'early_allocations':early['allocations'],'through':'a3'}),
                  ('new',{'early_allocations':early['allocations'],'through':'a3'})]
    assert read(path)==early and not (tmp_path/'selected.json').exists()
    assert projected_extra(early,{**spec,'native_first':True},sha(path),['m'])==[]
    same=[{**r,'control_id':'old'} for r in matches]
    assert projected_extra(early,{**spec,'models':[],'matches':same},sha(path),['m'])==[]
    diff=agreement(matches,same)
    assert diff['unchanged']==2 and diff['projected_only']==['new'] and diff['changed'][0]['kind']=='dense_active'
    assert agreement(matches,matches)['changed']==[]


def test_native_catalog_reconciliation_survives_restart_and_keeps_both_catalogs(tmp_path,monkeypatch):
    import tide_a3_handoff_study as study
    from tide_a3_projection import update
    root=tmp_path/'study'
    control=tmp_path/'control'
    area=control/'campaign/campaign'
    parents={'seeds':{'1':{},'2':{}}}
    assert update(root,control,parents,{},{})['verified_seeds']==[]
    for name in ('inputs.json','matching.json'):
        write(root/'projection'/name,{'test':name})
    matches=[dict(subject_id='m',kind=k,control_id='first') for k in ('dense_total','dense_active','moe_joint')]
    projected=dict(models=[],matches=matches,native_first=False,
                   endpoints=[dict(seed=s,nll=5.1,activity={'measured_external_tokens':512}) for s in (1,2)])
    path=area/'early-control-k8.json'
    write(path,projected)
    calls=[]
    class Archive:
        def put_file(self,key,path,sha256):
            assert sha(path)==sha256
            calls.append(key)
    monkeypatch.setattr(study,'Store',SimpleNamespace(named=lambda name:Archive()))
    assert update(root,control,parents,{},{})['state']=='waiting_for_native_catalog'
    assert len(calls)==3 and not (area/'control-catalog.json').exists()
    native_matches=[{**r,'control_id':'final'} if r['kind']=='dense_active' else r for r in matches]
    native_report=area/'control-matching.json'
    models=[{'id':'first'},{'id':'final'}]
    write(native_report,dict(qualified=True,matches=native_matches,controls=models))
    frozen=dict(matching_report=str(native_report),matching_report_sha256=sha(native_report),models=models,matches=native_matches)
    write(area/'control-catalog.json',frozen)
    native={}
    for s in ('1','2'):
        result=root/s/'native.json'
        write(result,{'seed':s})
        native[s]=dict(native_result=str(result),nll=5.0,activity=100,measured_tokens=256)
    rec=update(root,control,parents,{},native)
    assert rec['state']=='reconciled' and rec['changed']==1 and rec['native_added']==['final']
    assert update(root,control,parents,{},native)==rec and len(calls)==4
    assert read(path)==projected and read(area/'control-catalog.json')==frozen
