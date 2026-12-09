"""Open new control work from the two independent k8 endpoints and compare the native catalog."""
import math
from collections import Counter
from pathlib import Path

from tide_portable import read, require, sha, write


def endpoint(directory, original, queues):
    """Require the finished runq owner, archived checkpoint, and independent native stream replay."""
    marker=directory/'published/npu-b4-full.json'
    if not marker.is_file():
        return None
    plan=directory/'plan.json'
    binding=sha(plan)
    p=read(plan)
    key=f'k8a3-{binding[:16]}-npu-b4-full-g1'
    ref=read(marker)
    job=ref.get('queue') or queues.get(key,{})
    if job.get('state')!='completed' or 'verified_sha256' not in ref:
        return None
    require(job['key']==key and job['rc']==0 and ref['verified_sha256']==ref['sha256'],
            'missing completed runq or checkpoint readback')
    claim=read(directory/(key+'.json'))
    require(claim['key']==claim['ack']['key']==key and p['parent']['sha256']==original['parent']['sha256']
            and p['task']==original['native_id'] and p['fingerprint']==original['fingerprint'],
            'different full fork or native source')
    report=directory/'npu-b4/full.json'
    r=read(report)
    task=read(directory/'task.json')
    cp=r['checkpoint']
    ev=r['selection']
    expected=read(directory/'expected-documents.json')
    require(sha(report)==ref['endpoint'] and sha(directory/'task.json')==p['fingerprint']
            and r['plan']==binding and r['parent']==expected['parent']==p['parent']['sha256']
            and r['seed']==p['seed']==task['seed']==original['seed'] and r['site']==claim['job']
            and r['runq']==job['id'] and int(r['chip'])==job['chip']['physical']
            and r['batch']==4 and r['backend']=='npu:0' and r['target']==task['target_tokens']==2**21
            and r['timing']['to_tokens']==cp['tokens']==r['target'] and cp['size_bytes']==ref['size']
            and r['activity']['measured_external_tokens']==4*task['sequence_length']
            and ev['status']=='completed' and ev['split']=='selection' and ev['tokens']==16384 and math.isfinite(ev['nll'])
            and cp['sha256']==ref['sha256'] and ref['checkpoint_location']=='guiyang'
            and ref['object'].endswith('/objects/sha256/'+cp['sha256'])
            and all(r[k]==v for k,v in expected['endpoints'][str(r['target'])].items()),
            'independent full endpoint lacks matching provenance')
    return dict(seed=r['seed'],batch=r['batch'],target=r['target'],activity=r['activity'],nll=ev['nll'],
                report_sha256=ref['endpoint'],checkpoint_sha256=cp['sha256'],archive_receipt_sha256=sha(marker),
                plan_sha256=binding,parent=r['parent'],original_task_sha256=p['fingerprint'],
                coverage=r['coverage'],stream_rng=r['stream_rng'],allocation=claim['allocation'],
                queue_key=key,runq=job['id'],chip=int(r['chip']),finished=r['finished'])


def relationships(rows):
    return [{k:r[k] for k in ('subject_id','kind','control_id')} for r in rows]


def agreement(projected, actual):
    def relation(rows):
        mapping={(r['subject_id'],r['kind']):r['control_id'] for r in rows}
        require(len(rows)==len(mapping),'duplicate control relationship')
        return mapping
    before,after=relation(projected),relation(actual)
    require(before.keys()==after.keys(),'different subject relationships in final catalog')
    changed=[dict(subject_id=s,kind=k,projected=before[s,k],native=after[s,k])
             for s,k in sorted(before) if before[s,k]!=after[s,k]]
    return dict(relationships=len(after),unchanged=len(after)-len(changed),changed=changed,
                native_added=sorted(set(after.values())-set(before.values())),
                projected_only=sorted(set(before.values())-set(after.values())))


def project(root, control, parents, endpoints, filename='early-control-k8.json'):
    from prepare_tide_control_fill import bind_catalog_runtime
    bind_catalog_runtime(control)
    from pilotlab.catalog3 import project_control_catalog
    from pilotlab.cloud_campaign3 import CloudCampaign
    from pilotlab.gate3 import combine_activity
    from pilotlab.scheduler3 import freeze_json
    area=control/'campaign/campaign'
    early_path=area/'early-control-full.json'
    early=read(early_path)
    require(early['through']=='a3' and early['production_sha256']==parents['production']
            and parents['production']==sha(control/'payload/production.json'), 'different early control campaign')
    campaign=CloudCampaign(area,[],{})
    mid=parents['model']
    ordered=sorted(campaign.subjects,key=lambda m:m['id'])
    require(len(ordered)==344 and mid in {m['id'] for m in ordered},'different R3 subject cohort')
    activities={m['id']:campaign.selected[m['id']]['activity'] for m in ordered if m['id']!=mid}
    points=sorted(endpoints,key=lambda r:r['seed'])
    require([r['seed'] for r in points]==sorted(int(k) for k in parents['seeds']), 'missing prescribed fork seed')
    fork=dict(**combine_activity([r['activity'] for r in points]),endpoints=points,
              aggregation='token-weighted independent NPU batch 4 A3 endpoints')
    inputs=dict(subjects=ordered,native_activities=activities,projected_subject=mid,fork_activity=fork,
                window=campaign.protocol['sequence_length'])
    input_path=freeze_json(root/'projection/inputs.json',inputs)
    catalog=project_control_catalog(ordered,activities,mid,fork,window=inputs['window'])
    require(catalog['structurally_covered'] and len(catalog['matches'])==3*len(ordered),str(catalog['reasons'][:3]))
    full_path=freeze_json(root/'projection/matching.json',catalog)
    known={m['id'] for m in early['models']}
    added=[m for m in catalog['controls'] if m['id'] not in known]
    native=read(area/'selected.json')
    record=dict(schema='tide-r3-k8-control-projection/v1',production_sha256=parents['production'],
                at=max(p['finished'] for p in points),
                early_sha256=sha(early_path),inputs_sha256=sha(input_path),report_sha256=sha(full_path),
                matcher_sha256=catalog['catalog_source_sha256'],input_sha256=catalog['input_sha256'],
                projected_subject=mid,models=added,matches=relationships(catalog['matches']),
                endpoints=points,native_first=mid in native)
    return freeze_json(area/filename,record)


def update(root,control,parents,queues,native_final,*,local=False):
    from tide_a3_handoff_study import ARTIFACTS, Store
    campaign=control/'campaign/campaign'
    filename='early-control-k8-local.json' if local else 'early-control-k8.json'
    source=campaign/filename
    final_file=campaign/'control-catalog.json'
    if not source.exists():
        if local:
            from tide_a3_local_full import sealed_endpoint
            observed=[sealed_endpoint(root/seed,z) for seed,z in parents['seeds'].items()]
        else:
            observed=[endpoint(root/seed,z,queues) for seed,z in parents['seeds'].items()]
        points=[p for p in observed if p]
        if len(points)!=len(observed):
            return dict(state='waiting_for_batch4',verified_seeds=[r['seed'] for r in points],
                        native_catalog=final_file.is_file())
        project(root,control,parents,points,filename)
    draft=read(source)
    ids=sorted({r['control_id'] for r in draft['matches']})
    status=dict(state='waiting_for_native_catalog',verified_seeds=[p['seed'] for p in draft['endpoints']],
                relationships=len(draft['matches']),controls=len(ids),new_controls=[m['id'] for m in draft['models']],
                released_early=[] if draft['native_first'] else [m['id'] for m in draft['models']],
                native_first=draft['native_first'],projection_sha256=sha(source))
    other=campaign/('early-control-k8.json' if local else 'early-control-k8-local.json')
    if other.exists():
        status['shared_new_controls']=sorted(set(status['new_controls']) &
                                             {m['id'] for m in read(other)['models']})
    observed={}
    if status['released_early']:
        for claim in read(control/'state.json')['attempts'].values():
            if not claim['row'].get('early_control_allocations'):
                continue
            mid=next((cid for cid in status['released_early'] if claim['task'].startswith(cid+'-')),None)
            if mid is not None:
                observed.setdefault(mid,Counter())[claim['status']]+=1
    status['observed_early_attempts']=observed
    archive=[root/'projection/inputs.json',root/'projection/matching.json',source]
    if final_file.exists() and len(native_final)==len(parents['seeds']):
        native=read(final_file)
        report=Path(native['matching_report'])
        require(report==campaign/'control-matching.json' and sha(report)==native['matching_report_sha256'],
                'unbound native matching report')
        full=read(report)
        require(full['qualified'] and full['matches']==native['matches'] and full['controls']==native['models'],
                'native matching is incomplete')
        compared=agreement(draft['matches'],native['matches'])
        path=root/'projection/native-comparison.json'
        record=dict(**compared,native_catalog_sha256=sha(final_file),native_report_sha256=sha(report),
                    projection_sha256=sha(source),seeds={})
        for p in draft['endpoints']:
            n=native_final[str(p['seed'])]
            record['seeds'][str(p['seed'])]=dict(native_result_sha256=sha(n['native_result']),fork_nll=p['nll'],
                        native_nll=n['nll'],delta_nll=p['nll']-n['nll'],fork_activity=p['activity'],
                        native_activity=n['activity'],native_measured_tokens=n['measured_tokens'])
        from pilotlab.scheduler3 import freeze_json
        freeze_json(path,record)
        archive.append(path)
        status.update(state='reconciled',unchanged=compared['unchanged'],changed=len(compared['changed']),
                      native_added=compared['native_added'],projected_only=compared['projected_only'])
    done=root/'projection/archived.json'
    archived=read(done) if done.exists() else {}
    for path in archive:
        h=sha(path)
        if archived.get(path.name)!=h:
            prefix=ARTIFACTS+'/local-full' if local else ARTIFACTS
            Store.named('east').put_file(f'{prefix}/projection/{h}/{path.name}',path,sha256=h)
            archived[path.name]=h
            write(done,archived)
    return status
