"""Run the two late k8 CPU checkpoint continuations on local pairs of NPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from tide_a3_handoff_study import ARTIFACTS, CONTROL, REPO, ROOT, SEEDS, capture
from tide_a3_chip_trial import rq
from tide_cloud_allocation import Store, object_key
from tide_portable import read, relative, require, sha, write
from tide_segmented_archive import archive_endpoint, put_object
from tide_segmented_worker import segmented_steps, switch_tokens

LOCAL = ROOT / 'local-full'
CODE = ('tide_segmented_worker.py', 'probe_cpu_npu_handoff.py', 'benchmark_tide_data_parallel.py',
        'tide_portable.py', 'tide_segmented_local.sh')
MIB = 2**20
HBM_MIB = 28672
TARGET = 2**21


def prepare(seed):
    native = capture()['seeds'][str(seed)]
    folder = LOCAL / str(seed)
    if (folder / 'plan.json').is_file():
        return
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL) as work:
        stage = Path(work) / 'stage'
        stage.mkdir(mode=0o700)
        job = rq('show', native['local_runq'])
        require(job['state']=='running' and job['job_key']==native['attempt'], 'native CPU attempt changed')
        source = Path(native['original_output'])
        for _ in range(5):
            cp = read(source / 'checkpoint.json')['current']
            try:
                os.link(cp['path'],stage/'parent.pt')
                break
            except FileNotFoundError:
                continue
        require(sha(stage/'parent.pt')==cp['sha256'] and (stage/'parent.pt').stat().st_size==cp['size_bytes'],
                'unverified live CPU checkpoint')
        # A native receipt collector can retire its frozen directory as soon as CPU training ends.
        shutil.copytree(native['frozen'],stage/'frozen',copy_function=os.link)
        for name in CODE:
            shutil.copyfile(REPO/'scripts'/name,stage/name)
        frozen = stage/'frozen'
        task = read(native['task'])
        require(sha(native['task'])==native['fingerprint'] and task['seed']==seed and
                task['batch_size']==2 and task['target_tokens']==TARGET, 'different A3 task')
        key = 'k8-local-'+str(seed)
        case = dict(task=task['id'],kind='full',ranks=2,batch=4,start=cp['tokens'],target=TARGET,
                    parent={**cp,'path':str(folder/'parent.pt'),'task_id':task['id']}, parent_backend='cpu',
                    milestones=[TARGET],milestone_eval_tokens=16384)
        plan = dict(cases={key:case},tasks={task['id']:native['fingerprint']},batches=[2,4],timed_updates=32,
                    deadline=min(read(ROOT/str(seed)/'plan.json')['deadline'], int(time.time())+4*3600),
                    collective_timeout_seconds=300,freeze_sha256=sha(frozen/'freeze.json'),
                    code={name:sha(stage/name) for name in CODE})
        write(stage/'plan.json',plan)
        write(stage/'source.json',{**native,'parent':cp,'snapshot':str(folder/'parent.pt'),'frozen':str(folder/'frozen')})
        os.rename(stage,folder)


def devices():
    probe = rq('devices','--utilization')
    status = rq('status')
    candidates = {}
    for card in (2,4,5,8,11,6,7,9,10):
        c=probe['cards'][str(card)]
        q=status['cards'][str(card)]
        if (c['health']=='OK' and isinstance(c['processes'],list)
                and isinstance(c.get('aicpu_percent_chip'),int) and c['core'] is not None
                and min(q['available_bytes'],c['total']-c['used'])>=HBM_MIB*MIB):
            candidates[card]=dict(core=c['core'],aicpu=c['aicpu_percent_chip'],free_mib=(c['total']-c['used'])//MIB,
                                  external=q['external'],workers=q['active_workers'])
    return candidates


def submit():
    from tide_cloud_allocation import local_npu_enabled
    require(local_npu_enabled(), 'R3 uses Guiyang for NPU training')
    os.chdir(REPO)
    for seed in SEEDS:
        prepare(seed)
    selection=LOCAL/'placements.json'
    if not selection.exists():
        first,second=devices(),devices()
        eligible=[n for n,c in second.items() if n in first and c['core']<=5 and first[n]['core']<=5
                  and max(c['aicpu'],first[n]['aicpu'])<=35
                  and [p['identity'] for p in first[n]['external']]==[p['identity'] for p in c['external']]
                  and all(p.get('identity') for p in c['external'])]
        eligible.sort(key=lambda n:(second[n]['workers']>0,max(first[n]['aicpu'],second[n]['aicpu']),
                                    len(second[n]['external']),-second[n]['free_mib']))
        require(len(eligible)>=4,'fewer than four admitted local chips')
        cards=eligible[:4]
        write(selection,dict(at=time.time(),cards={str(seed):cards[2*i:2*i+2] for i,seed in enumerate(SEEDS)},
                             samples=[first,second],hbm_mib=HBM_MIB))
    choices=read(selection)
    for i,seed in enumerate(SEEDS):
        folder=LOCAL/str(seed)
        plan=read(folder/'plan.json')
        binding=sha(folder/'plan.json')
        case=next(iter(plan['cases']))
        require(all(sha(folder/n)==h for n,h in plan['code'].items()), 'worker source changed')
        for rank,card in enumerate(choices['cards'][str(seed)]):
            path=folder/f'job-{rank}.json'
            if path.is_file():
                continue
            key=f'k8-local-full-{binding[:20]}-r{rank}'
            # Stable timeout is relative to submission; the worker also enforces the absolute plan deadline.
            args=['submit','--backend','npu','--target',f'npu:{card}','--key',key,'--priority',950000,
                  '--threads',4,'--ram-mib',32768,'--hbm-mib',HBM_MIB,'--estimated-seconds',10800,
                  '--timeout',14400,'--','/bin/bash',folder/'tide_segmented_local.sh',folder,binding,case,rank,1,45840+64*i]
            job=rq(*args)
            write(path,dict(id=job['id'],key=key,card=card,rank=rank,plan=binding))


def documents(seed):
    from tide_a3_handoff_study import expected_documents
    folder=LOCAL/str(seed)
    expected_documents(read(folder/'source.json'),folder)


def archive_inputs(folder, store):
    marker=folder/'inputs-verified.json'
    if marker.is_file():
        require(read(marker)['plan']==sha(folder/'plan.json') and read(marker)['sha256']==sha(folder/'inputs.json'),
                'archived inputs no longer match their plan')
        return
    plan=read(folder/'plan.json')
    digest=sha(folder/'plan.json')
    src=read(folder/'source.json')
    frozen=read(folder/'frozen/freeze.json')
    files={f'frozen/{name}':entry['sha256'] for name,entry in frozen['files'].items()}
    files.update(plan['code'])
    files.update({'frozen/freeze.json':plan['freeze_sha256'],'parent.pt':src['parent']['sha256']})
    for name in ('plan.json','source.json','expected-documents.json','job-0.json','job-1.json'):
        files[name]=sha(folder/name)
    def put(item):
        name,h=item
        put_object(store,relative(folder,name),h)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(put,files.items()))
    parent=store.stream(object_key(files['parent.pt']),expected=files['parent.pt'])
    require(parent['size']==src['parent']['size_bytes'],'CPU parent length differs in East')
    index=folder/'inputs.json'
    write(index,dict(plan=digest,files=files))
    key=f'{ARTIFACTS}/local-full/{digest}/inputs.json'
    store.put_file(key,index,sha256=sha(index))
    store.stream(key,expected=sha(index))
    write(marker,dict(plan=digest,key=key,sha256=sha(index)))


def science(folder,source,jobs):
    plan=read(folder/'plan.json')
    binding=sha(folder/'plan.json')
    case_id,case=next(iter(plan['cases'].items()))
    out=folder/'out'/case_id
    expected=read(folder/'expected-documents.json')
    original=capture()['seeds'][str(source['seed'])]
    require(all(source[k]==original[k] for k in ('seed','fingerprint','native_id','attempt','local_runq')) and
            case['task']==source['native_id'] and plan['tasks'][case['task']]==source['fingerprint']
            and source['parent']['sha256']==case['parent']['sha256']==expected['parent'],
            'different native CPU source')
    task=read(source['task'])
    require(sha(source['task'])==source['fingerprint'] and task['target_tokens']==case['target']==TARGET and
            case['batch']==4 and case['ranks']==2 and case['milestone_eval_tokens']==16384,'different local A3 recipe')
    docs=expected['endpoints'][str(TARGET)]
    bound=switch_tokens(case['start'],task['batch_size'],4,task['sequence_length'],task['stream_chunks'])
    states=[read(out/f'boundary-r{i}.json') for i in range(2)]
    require(states[0]==states[1] and states[0]['tokens']==bound, 'different restored rank state')
    resume=read(out/'resume.json')
    require(resume['plan']==binding and resume['case']==case_id and resume['tokens']==TARGET and
            resume['coverage']==docs['coverage'] and len(resume['ranks'])==2,'wrong rank checkpoint set')
    activities=[]
    ranks=[]
    for i,job in enumerate(jobs):
        claim=read(folder/f'job-{i}.json')
        require(job['state']=='completed' and job['rc']==0 and job['finished'] and
                job['id']==claim['id'] and job['job_key']==claim['key']==f'k8-local-full-{binding[:20]}-r{i}'
                and job['physical_card']==claim['card'],'different local runq completion')
        training=read(out/f'training-{i}.json')
        done=read(out/f'done-{i}.json')
        for r in (training,done):
            require(r['plan']==binding and r['case']==case_id and r['parent']==expected['parent'] and
                    r['world']==2 and r['rank']==i and r['batch']==4 and r['seed']==source['seed'] and
                    int(r['physical_device'])==claim['card'] and int(r['job'])==job['id'] and
                    r['prefix_tokens']==bound and r['tokens']==TARGET and r['steps']==segmented_steps(task,case,TARGET),
                    'incorrect final training identity')
        a=training['activity']
        require(all(training[k]==v for k,v in docs.items()) and a['measured_external_tokens']==2*task['sequence_length']
                and 0<a['mean_active_backbone_parameters']<=a['backbone_total_parameters'],'invalid local activity sample')
        activities.append(a)
        ranks.append({k:job[k] for k in ('id','job_key','physical_card','started','finished','state','rc')})
    require(activities[0]['backbone_total_parameters']==activities[1]['backbone_total_parameters'],'inconsistent backbone size')
    evfile=out/f'selection-{TARGET}.json'
    report=read(evfile)
    ev=report['selection']
    require(report['plan']==binding and int(report['job'])==jobs[0]['id'] and report['seed']==source['seed']
            and report['tokens']==TARGET and all(report[k]==v for k,v in docs.items()) and ev['status']=='completed'
            and ev['split']=='selection' and ev['tokens']==16384 and math.isfinite(ev['nll']), 'invalid local selection')
    activity=dict(backbone_total_parameters=activities[0]['backbone_total_parameters'],measured_external_tokens=4*task['sequence_length'],
                  mean_active_backbone_parameters=sum(a['mean_active_backbone_parameters'] for a in activities)/2)
    return dict(seed=source['seed'],batch=4,target=TARGET,activity=activity,nll=ev['nll'],
                report_sha256=sha(evfile),checkpoint_sha256=sha(out/'resume.json'),
                rank_checkpoints=[r['sha256'] for r in resume['ranks']],plan_sha256=binding,parent=expected['parent'],
                original_task_sha256=source['fingerprint'],coverage=docs['coverage'],stream_rng=docs['stream_rng'],
                site='local-npu',ranks=ranks,switch_tokens=bound,finished=max(j['finished'] for j in jobs))


def seal(folder,source,jobs,store):
    record=science(folder,source,jobs)
    binding=record['plan_sha256']
    plan=read(folder/'plan.json')
    case_id=next(iter(plan['cases']))
    out=folder/'out'/case_id
    remote=f'{ARTIFACTS}/local-full/{binding}'
    write(out/'runq-timing.json',dict(ranks=record['ranks']))
    archived=archive_endpoint(folder,plan,case_id,store,remote)
    require(archived['rank_checkpoints']==record['rank_checkpoints'], 'wrong archived checkpoints')
    for part in read(out/'resume.json')['ranks']:
        h=part['sha256']
        body=store.stream(object_key(h),expected=h)
        require(body['size']==Path(part['path']).stat().st_size,'different archived rank checkpoint length')
    proof={'plan':binding,'index':archived,'files':{}}
    for name in ('training-0.json','training-1.json','boundary-r0.json','boundary-r1.json','small-batch-boundary.json'):
        path=out/name
        proof['files'][name]=sha(path)
        store.put_file(f'{remote}/evidence/{name}',path,sha256=sha(path))
    boundary=read(out/'small-batch-boundary.json')
    path=out/'checkpoints/small-batch-boundary.pt'
    put_object(store,path,boundary['sha256'])
    store.stream(object_key(boundary['sha256']),expected=boundary['sha256'])
    write(folder/'verified-archive.json',proof)
    receipt=sha(folder/'verified-archive.json')
    store.put_file(remote+'/verified-archive.json',folder/'verified-archive.json',sha256=receipt)
    record['archive_receipt_sha256']=receipt
    write(folder/'endpoint.json',record)
    store.put_file(remote+'/endpoint.json',folder/'endpoint.json',sha256=sha(folder/'endpoint.json'))
    store.stream(remote+'/endpoint.json',expected=sha(folder/'endpoint.json'))
    write(folder/'sealed.json',dict(endpoint=sha(folder/'endpoint.json'),archive=receipt,plan=binding))


def sealed_endpoint(folder,source):
    marker=folder/'sealed.json'
    if not marker.is_file():
        return None
    ref=read(marker)
    r=read(folder/'endpoint.json')
    require(ref['endpoint']==sha(folder/'endpoint.json') and
            ref['archive']==r['archive_receipt_sha256']==sha(folder/'verified-archive.json') and
            ref['plan']==r['plan_sha256']==sha(folder/'plan.json') and source['fingerprint']==r['original_task_sha256']
            and r['parent']==source['parent']['sha256'] and r['seed']==source['seed'] and r['site']=='local-npu',
            'unbound local projection endpoint')
    return r


def progress(folder,jobs):
    plan=read(folder/'plan.json')
    key,case=next(iter(plan['cases'].items()))
    out=folder/'out'/key
    rows=[read(out/f'progress-{i}.json') for i in range(2) if (out/f'progress-{i}.json').is_file()]
    status=dict(jobs=[{k:j.get(k) for k in ('id','state','rc','physical_card','reason')} for j in jobs],
                target=TARGET,start=case['start'],batch=4,per_rank_batch=2)
    if len(rows)==2:
        sample=min(rows,key=lambda r:r['tokens'])
        require(all(r['plan']==sha(folder/'plan.json') and int(r['job'])==j['id'] for r,j in zip(rows,jobs)),
                'unrelated rank progress')
        work=sample['tokens']-sample['prefix_tokens']
        if work>0:
            rate=work/max(r['elapsed_seconds'] for r in rows)
            ref=read(ROOT/'chip-comparison-final.json')
            evaluate=next(r['eval_seconds'] for r in ref['rows'] if r['ranks']==2)
            status.update(at=sample['at'],tokens=sample['tokens'],rate=rate,
                          estimated=sample['at']+(TARGET-sample['tokens'])/rate+evaluate)
    training=[out/f'training-{i}.json' for i in range(2)]
    if all(path.is_file() for path in training):
        finals=[read(path) for path in training]
        require(all(r['plan']==sha(folder/'plan.json') and r['tokens']==TARGET for r in finals),'different timed window')
        status.update(tokens=TARGET,rate=(TARGET-finals[0]['prefix_tokens'])/max(r['timed_seconds'] for r in finals))
    failures=list(out.glob('failure-*.json'))
    if failures:
        status['failure']=read(failures[0])['trace'].strip().splitlines()[-1][:500]
    if failures or any(j['state'] in ('failed','cancelled') for j in jobs):
        status.pop('estimated',None)
    return status


def watch():
    from tide_cloud_allocation import local_npu_enabled
    if not local_npu_enabled():
        return
    from tide_a3_projection import update
    from tide_cpu_affinity import review
    parents=capture()
    parents={**parents,'seeds':{str(s):read(LOCAL/str(s)/'source.json') for s in SEEDS}}
    until=min(read(ROOT/str(s)/'plan.json')['deadline'] for s in SEEDS)+1800
    with (LOCAL/'observer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<until:
            try:
                store=Store.named('east')
                states={}
                all_terminal=True
                any_failed=False
                for seed,src in parents['seeds'].items():
                    folder=LOCAL/seed
                    jobs=[rq('show',read(folder/f'job-{i}.json')['id']) for i in range(2)]
                    states[seed]=progress(folder,jobs)
                    terminal=all(j['state'] in ('completed','failed','cancelled') for j in jobs)
                    all_terminal &= terminal
                    any_failed |= any(j['state'] in ('failed','cancelled') for j in jobs)
                    archive_inputs(folder,store)
                    if all(j['state']=='completed' for j in jobs) and not sealed_endpoint(folder,src):
                        seal(folder,src,jobs,store)
                    finished=sealed_endpoint(folder,src)
                    if finished:
                        states[seed].update(nll=finished['nll'],finished=finished['finished'])
                native=read(ROOT/'status.json').get('native_final',{})
                matching=update(LOCAL,CONTROL,parents,{},native,local=True)
                status=dict(at=time.time(),seeds=states,control_projection=matching)
                status['cpu_placement']={}
                for group in ('cpu-placement','b-cpu-placement','b-numa-placement'):
                    if (ROOT/group/'plan.json').is_file():
                        try:
                            status['cpu_placement'][group]=review(ROOT/group)
                        except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                            status['cpu_placement'][group]={'error':str(exc)[-300:]}
                write(LOCAL/'status.json',status)
                if matching['state']=='reconciled' or (all_terminal and any_failed):
                    return
            except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                previous=read(LOCAL/'status.json') if (LOCAL/'status.json').is_file() else {}
                write(LOCAL/'status.json',{**previous,'last_retry':time.time(),'error':str(exc)[-650:]})
            time.sleep(35)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('submit','documents','watch'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args()
    if args.action=='documents':
        if args.seed is None:
            p.error('--seed is required for documents')
        documents(args.seed)
    elif args.action=='watch':
        watch()
    else:
        LOCAL.mkdir(mode=0o700,parents=True,exist_ok=True)
        with (LOCAL/'submit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            submit()
