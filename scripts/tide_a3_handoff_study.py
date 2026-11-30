"""Submit and compare the independent k8 A3 checkpoint forks."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tide_cloud_allocation import REPO, PREFIX, Store, object_key
from tide_portable import read, require, sha, write

ROOT=REPO/'.local/r3-k8-handoff-20261130'
CONTROL=REPO/'.local/modelarts-r3/control'
MODEL='low-activity-multiscale_timed-mixed-n16-d128-k8-c75f97de35'
SEEDS=(2026112001,2026112002)
FILES=('tide_a3_handoff.py','tide_portable.py','tide_segmented_worker.py','probe_cpu_npu_handoff.py','runtime_migration3.py')
ARTIFACTS=PREFIX+'/stage-a-handoffs/k8-20261130'


def capture():
    parents=ROOT/'parents.json'
    if parents.exists():
        return read(parents)
    state=read(CONTROL/'state.json')
    seeds={}
    for key,c in state['attempts'].items():
        if not (c['task'].startswith(MODEL+'-a3-') and c['status']=='dispatched' and c['job']=='tide-r3-local-cpu'):
            continue
        t=read(c['row']['path'])
        require(t['device']=='cpu' and t['batch_size']==2 and sha(c['row']['path'])==c['fingerprint'],'native task differs')
        a=CONTROL/'local-work/attempts'/key
        dest=ROOT/str(t['seed'])
        dest.mkdir(mode=0o700,parents=True,exist_ok=True)
        for _ in range(4):
            cp=read(a/'output/checkpoint.json')['current']
            path=dest/(cp['sha256']+'.pt')
            try:
                os.link(cp['path'],path)
                break
            except FileExistsError:
                break
            except FileNotFoundError:
                continue
        require(path.stat().st_size==cp['size_bytes'] and sha(path)==cp['sha256'],'cannot pin native checkpoint')
        task=dest/'task.json'
        shutil.copyfile(c['row']['path'],task)
        require(sha(task)==c['fingerprint'],'native request changed')
        seeds[str(t['seed'])]=dict(seed=t['seed'],native_id=c['task'],attempt=key,local_runq=c['local_runq_id'],
            fingerprint=c['fingerprint'],source=c['row']['source'],original_output=str(a/'output'),frozen=str(a/'frozen'),
            snapshot=str(path),task=str(task),parent=cp)
    require(set(map(int,seeds))==set(SEEDS),'both live native seeds required')
    record=dict(schema='tide-r3-k8-parents/v1',at=time.time(),production=state['production_sha256'],model=MODEL,seeds=seeds)
    write(parents,record)
    return record


def prepare():
    parents=capture()
    require(parents['production']==sha(CONTROL/'payload/production.json') and parents['model']==MODEL,'different production')
    for seed,z in parents['seeds'].items():
        area=ROOT/seed
        plan=area/'plan.json'
        if plan.exists():
            continue
        release=area/'release'
        release.mkdir(mode=0o700,exist_ok=True)
        for name in FILES:
            folder='pilotlab' if name=='runtime_migration3.py' else 'scripts'
            shutil.copyfile(REPO/folder/name,release/name)
        cp=z['parent']
        write(plan,dict(schema='tide-r3-a3-backend-fork/v1',seed=z['seed'],model=MODEL,task=z['native_id'],
                production=parents['production'],fingerprint=z['fingerprint'],source=z['source'],
                base_manifest=sha(CONTROL/'payload/bases'/z['source']/'base.json'),
                parent={k:cp[k] for k in ('tokens','steps','size_bytes','sha256','state_sha256')},
                code={n:sha(release/n) for n in FILES},batches=[2,4],timed_updates=32,
                deadline=read(REPO/'.local/r3-calibration-20261130/config.json')['target']))


def arm_id(backend,batch):
    return f'{backend}-b{batch}'


def run_key(binding,backend,batch,until,generation):
    return f'k8a3-{binding[:16]}-{arm_id(backend,batch)}-{until}-g{generation}'


def submit_cpu(z):
    root=ROOT/str(z['seed'])
    plan=root/'plan.json'
    key=run_key(sha(plan),'cpu',2,'short',1)
    cmd=['runq','--json','submit','--key',key,'--target','cpu','--backend','cpu','--threads','4','--ram-mib','32768',
         '--env','OMP_NUM_THREADS=4','--env','MKL_NUM_THREADS=4','--env','OPENBLAS_NUM_THREADS=1',
         '--env','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--estimated-seconds','1800','--',
         str(REPO/'.venv-pilot-r3/bin/python'),'-B','-u',str(root/'release/tide_a3_handoff.py'),str(plan),
         sha(plan),z['frozen'],z['snapshot'],str(root/'cpu-b2'),'2','short']
    rec=json.loads(subprocess.check_output(cmd,cwd=ROOT,timeout=20))
    write(root/'cpu-submission.json',dict(key=key,reply=rec))
    return rec


def cloud_files(seed):
    release=ROOT/str(seed)/'release'
    files={n:(release/n).read_text() for n in FILES}
    for n in ('tide_a3_handoff_node.py','tide_calibration_node.py','tide_cloud_node.py','tide_cloud_blobs.py',
              'tide_cloud_relay.py','tide_calibration_products.py'):
        files[n]=(Path(__file__).resolve().parent/n).read_text()
    return files


def submit_cloud(batch,until,generation,seeds=SEEDS):
    from tide_calibration import remote
    from tide_cloud_blobs import signed_get
    from tide_cloud_controller import queue_over_ssh
    cfg=read(REPO/'.local/r3-calibration-20261130/config.json')
    status=read(CONTROL/'status.json')
    nodes={n:status['nodes'][n].copy() for n in cfg['jobs'] if status['nodes'][n]['ready']}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={n:pool.submit(queue_over_ssh,n,node['id']) for n,node in nodes.items()}
        for n,query in futures.items():
            nodes[n].update(queue=query.result(),runq_sha256=cfg['runq'])
    occupied=set()
    hbm=(40 if batch==2 else 48)*1024
    claims=[]
    for seed,z in capture()['seeds'].items():
        root=ROOT/seed
        plan=root/'plan.json'
        key=run_key(sha(plan),'npu',batch,until,generation)
        file=root/(key+'.json')
        if int(seed) not in seeds:
            if file.exists():
                other=read(file)
                occupied.add((other['job'],other['board']))
            continue
        if file.is_file():
            claim=read(file)
            occupied.add((claim['job'],claim['board']))
            if claim.get('ack'):
                continue
        else:
            prior=list(root.glob(run_key(sha(plan),'npu',batch,'short',1)+'.json'))
            allowed=[read(prior[0])['job']] if until=='full' and prior else list(nodes)
            candidates=[]
            for n in allowed:
                q=nodes[n]['queue']
                if not q or q['host_admission']['free_threads']<4 or q['host_admission']['free_ram_mib']<32768:
                    continue
                for w in q['workers']:
                    held={r['card'] for r in w['chip_reservations']}
                    for b,card in w['cards'].items():
                        board=int(b)
                        if (n,board) in occupied or board in held or not card['process_table_observed']:
                            continue
                        for ch in card['chips'].values():
                            room=min(ch.get('admissible_bytes',0),ch['total']-ch['used'])
                            if ch['health']=='OK' and isinstance(ch['processes'],list) and room>=hbm*2**20:
                                candidates.append((bool(ch['processes']),len(ch['processes']),ch['core'] or 0,
                                                   -room,not n.endswith('car-4'),n,board,ch['physical']))
            require(candidates,'no available board for '+key)
            *_,n,board,observed_chip=min(candidates)
            claim=dict(key=key,job=n,allocation=nodes[n]['id'],board=board,observed_chip=observed_chip,
                       hbm_mib=hbm,at=time.time(),seconds=1800 if until=='short' else 8*3600)
            write(file,claim)
            occupied.add((n,board))
        claims.append((file,z,claim,plan))
    def launch(item):
        file,z,claim,plan=item
        req=dict(action='a3_handoff_submit',binding=sha(plan),batch=batch,until=until,
                 plan_bytes=base64.b64encode(plan.read_bytes()).decode(),task_bytes=base64.b64encode(Path(z['task']).read_bytes()).decode(),
                 grant=signed_get(Store.named('guiyang'),object_key(z['parent']['sha256'])),**claim)
        result=remote(nodes[claim['job']],req,cloud_files(z['seed']))
        write(file,{**claim,'ack':result})
        return claim['job'],claim['board'],result['key']
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(launch,claims):
            print(*result,flush=True)


def native_window(z, ref):
    begin=ref['timing']['from_tokens']
    end=ref['timing']['to_tokens']
    logs=Path(z['original_output'])/'steps.jsonl'
    with logs.open() as stream:
        rows=[json.loads(line) for line in stream if line.endswith('\n')]
    native={r['tokens']:r for r in rows if begin<=r['tokens']<=end}
    if begin not in native or end not in native:
        return {'state':'awaiting_native_steps'}
    aligned=[(r,native[r['tokens']]) for r in ref['updates']]
    require(all(r['step']==n['step'] and r['reset']==n['state_reset'] and r['lr']==n['lr'] for r,n in aligned),
            'native CPU journal differs in stream boundary, exposure or LR')
    return dict(state='measured',steps=len(aligned),rate=(end-begin)/(native[end]['time_unix']-native[begin]['time_unix']),
                max_loss_delta=max(abs(r['loss']-n['loss']) for r,n in aligned),
                max_grad_norm_delta=max(abs(r['grad_norm']-n['grad_norm']) for r,n in aligned))


def compare(reference,candidate):
    require(all(reference[k]==candidate[k] for k in ('plan','parent','seed','target','boundary','coverage','stream_rng')),
            'forks do not share parent, ordered training documents or endpoint')
    if reference['batch']==candidate['batch'] and reference['updates']:
        require([(r['step'],r['tokens'],r['input_sha256'],r['lr']) for r in reference['updates']]==
                [(r['step'],r['tokens'],r['input_sha256'],r['lr']) for r in candidate['updates']],
                'same-batch update inputs differ')
    a,b=reference['selection'],candidate['selection']
    require(a['tokens']==b['tokens']==16384 and a['split']==b['split']=='selection' and
            reference['activity']['backbone_total_parameters']==candidate['activity']['backbone_total_parameters'],
            'selection or model scope differs')
    x=reference['activity']['mean_active_backbone_parameters']
    y=candidate['activity']['mean_active_backbone_parameters']
    return dict(reference_batch=reference['batch'],batch=candidate['batch'],seed=candidate['seed'],tokens=candidate['target'],
                selection_tokens=b['tokens'],reference_nll=a['nll'],nll=b['nll'],delta_nll=b['nll']-a['nll'],
                reference_rate=reference['timing']['rate'],rate=candidate['timing']['rate'],
                speedup=candidate['timing']['rate']/reference['timing']['rate'],peak_gib=candidate['memory']['npu_peak_reserved_bytes']/2**30,
                reference_activity=x,activity=y,relative_activity_change=y/x-1,
                activity_sample_tokens=[reference['activity']['measured_external_tokens'],candidate['activity']['measured_external_tokens']],
                ordered_documents=candidate['coverage'])


def collect():
    from tide_calibration import remote
    from tide_local_cpu import queue
    cfg=read(REPO/'.local/r3-calibration-20261130/config.json')
    nodes=read(CONTROL/'status.json')['nodes']
    parents=capture()['seeds']
    status=dict(at=time.time(),seeds={},pairs=[],failures=[],native_final={},queues={})
    local={j['id']:j for j in queue()['jobs'] if (j.get('job_key') or '').startswith('k8a3-')}
    for seed,z in parents.items():
        root=ROOT/seed
        plan=root/'plan.json'
        trials=sorted(root.glob('k8a3-*.json'))
        local_claim=read(root/'cpu-submission.json')
        local_job=local.get(local_claim['reply']['id'],{})
        if not local_job:
            local_job=json.loads(subprocess.check_output(['runq','--json','show',str(local_claim['reply']['id'])],timeout=10))
        status['queues'][local_claim['key']]={k:local_job.get(k) for k in ('id','state','started','finished')}
        arms={'cpu-b2':{p.stem:read(p) for p in (root/'cpu-b2').glob('*.json')
                         if p.stem in ('progress','short-training','short')}}
        cpu_errors=[read(p) for p in (root/'cpu-b2').glob('failure-*.json')]
        status['failures'].extend(cpu_errors)
        for claimfile in trials:
            claim=read(claimfile)
            if not claim.get('ack'):
                continue
            batch=4 if '-npu-b4-' in claim['key'] else 2
            arm=arm_id('npu',batch)
            node={**nodes[claim['job']],'runq_sha256':cfg['runq']}
            q=next((j for j in (node.get('queue') or {}).get('tasks',[]) if j['key']==claim['key']),{})
            status['queues'][claim['key']]={k:q.get(k) for k in ('id','state','chip','started','finished')}
            if arm in arms and 'full' in arms[arm]:
                continue
            r=remote(node,dict(action='a3_handoff_inspect',binding=sha(plan),batch=batch),cloud_files(seed))
            saved=root/arm
            for name,body in r['files'].items():
                require(body['plan']==sha(plan),'remote observation belongs to another seed')
                write(saved/name,body)
            status['failures'].extend(r['failures'])
            arms[arm]={Path(n).stem:v for n,v in r['files'].items()}
        info={}
        for arm,items in arms.items():
            info[arm]={k:{f:v.get(f) for f in ('target','tokens','timing','runq','site','chip','board','selection','activity')}
                       for k,v in items.items() if k in ('progress','short','full','short-training','full-training')}
        cpu=arms['cpu-b2'].get('short-training')
        if cpu:
            info['native_window']=native_window(z,cpu)
        result=read(Path(z['original_output'])/'result.json')
        if result.get('status')=='completed' and result.get('validation_final',{}).get('status')=='completed':
            require(result['task_sha256']==z['fingerprint'] and result['training']['tokens']==2**21,'different native result')
            activity=result['work'][-1]['work']['activity']
            status['native_final'][seed]=dict(nll=result['validation_final']['nll'],activity=activity['mean_active_backbone_parameters'],
                        measured_tokens=activity['measured_external_tokens'],native_result=str(Path(z['original_output'])/'result.json'))
        status['seeds'][seed]=info
        for until in ('short','full'):
            for a,b in (('cpu-b2','npu-b2'),('npu-b2','npu-b4')):
                if until in arms.get(a,{}) and until in arms.get(b,{}):
                    status['pairs'].append(dict(reference=a,candidate=b,stage=until,**compare(arms[a][until],arms[b][until])))
            if until=='full' and seed in status['native_final']:
                baseline=status['native_final'][seed]
                for b in ('npu-b2','npu-b4'):
                    if until in arms.get(b,{}):
                        v=arms[b][until]
                        status['pairs'].append(dict(reference='native-cpu',candidate=b,stage=until,seed=int(seed),
                                 tokens=v['target'],delta_nll=v['selection']['nll']-baseline['nll'],
                                 relative_activity_change=v['activity']['mean_active_backbone_parameters']/baseline['activity']-1))
    write(ROOT/'status.json',status)
    return status


def persist_endpoints(status):
    from tide_calibration import remote
    from tide_calibration_finish import upload_grant
    cfg=read(REPO/'.local/r3-calibration-20261130/config.json')
    nodes=read(CONTROL/'status.json')['nodes']
    east,region=Store.named('east'),Store.named('guiyang')
    for seed,z in capture()['seeds'].items():
        root=ROOT/seed
        plan=root/'plan.json'
        for arm in ('cpu-b2','npu-b2','npu-b4'):
            batch=int(arm[-1])
            for until in ('short','full'):
                report=root/arm/(until+'.json')
                marker=root/'published'/(arm+'-'+until+'.json')
                if marker.exists() or not report.exists():
                    continue
                r=read(report)
                cp=r['checkpoint']
                h=cp['sha256']
                obj=object_key(h)
                require(r['plan']==sha(plan) and cp['tokens']==r['target'],'invalid endpoint identity')
                if arm.startswith('cpu'):
                    cpu=read(root/'cpu-submission.json')
                    if (status['queues'].get(cpu['key']) or {}).get('state')!='completed':
                        continue
                    if not east.head(obj):
                        east.put_file(obj,cp['path'],sha256=h)
                    location='east'
                else:
                    key=run_key(sha(plan),'npu',batch,until,1)
                    node={**nodes[r['site']],'runq_sha256':cfg['runq']}
                    if (status['queues'].get(key) or {}).get('state')!='completed':
                        continue
                    res=remote(node,dict(action='a3_handoff_publish',binding=sha(plan),batch=batch,until=until,checksum=h,
                               upload=None if region.head(obj) else upload_grant(region,h)),cloud_files(seed))
                    require(res['sha256']==h and res['size']==cp['size_bytes'] and region.head(obj)['size']==cp['size_bytes'],
                            'missing regional endpoint checkpoint')
                    location='guiyang'
                east.put_file(f'{ARTIFACTS}/{seed}/plan.json',plan)
                east.put_file(f'{ARTIFACTS}/{seed}/{arm}/{until}.json',report)
                record=dict(endpoint=sha(report),sha256=h,size=cp['size_bytes'],checkpoint_location=location,object=obj)
                write(marker,record)


def archive_inputs():
    marker=ROOT/'inputs-published.json'
    if marker.exists():
        return
    east=Store.named('east')
    inputs={}
    for seed,z in capture()['seeds'].items():
        root=ROOT/seed
        plan=read(root/'plan.json')
        require(east.head(object_key(plan['parent']['sha256']))['size']==plan['parent']['size_bytes'],
                'missing archived CPU parent')
        for name,h in plan['code'].items():
            key=f'{ARTIFACTS}/code/{h}/{name}'
            if key not in inputs:
                east.put_file(key,root/'release'/name,sha256=h)
                inputs[key]=h
        for name in ('task.json','plan.json'):
            path=root/name
            key=f'{ARTIFACTS}/{seed}/{name}'
            east.put_file(key,path)
            inputs[key]=sha(path)
    write(marker,inputs)


def forecast(z,batch):
    from tide_hybrid_forecast import recent_window
    root=ROOT/str(z['seed'])
    trial=read(root/arm_id('npu',batch)/'short.json')
    key=run_key(trial['plan'],'npu',batch,'short',1)
    claimed=read(root/(key+'.json'))['at']
    w=recent_window(Path(z['original_output'])/'steps.jsonl')
    task=read(z['task'])
    remain=task['target_tokens']-w['total_tokens']
    native_seconds=remain/w['tokens_per_second']
    # Include the observed queue/startup, periodic saves, selection and result close.
    overhead=max(0.,trial['finished']-claimed-trial['timing']['seconds'])
    seconds=(task['target_tokens']-trial['target'])/trial['timing']['rate']+overhead
    return dict(cpu_seconds=native_seconds,npu_seconds=seconds,overhead=overhead,seconds_saved=native_seconds-seconds,
                native_rate=w['tokens_per_second'],candidate_rate=trial['timing']['rate'],at=time.time())


def advance_study(status):
    cfg=read(REPO/'.local/r3-calibration-20261130/config.json')
    parents=capture()['seeds']
    for seed,z in parents.items():
        root=ROOT/seed
        timed=root/'npu-b2/short-training.json'
        if timed.exists() and not any(read(f).get('ack') for f in root.glob('k8a3-*-npu-b4-short-g*.json')):
            r=read(timed)
            require(all(r['portable_fields'].values()) and len(r['updates'])==32 and r['timing']['rate']>0,
                    'base NPU fork did not reach 32 verified updates')
            submit_cloud(4,'short',1,[int(seed)])
    for batch in (2,4):
        arm=arm_id('npu',batch)
        decision=ROOT/(arm+'-decision.json')
        if not decision.is_file():
            pairs=[p for p in status['pairs'] if p['stage']=='short' and p['candidate']==arm]
            if len(pairs)!=2 or not all((ROOT/seed/'published'/(arm+'-short.json')).is_file() for seed in parents):
                continue
            two={seed:forecast(z,batch) for seed,z in parents.items()}
            use=[int(seed) for seed,v in two.items() if v['seconds_saved']>0 and
                 v['at']+v['npu_seconds']<cfg['target']]
            write(decision,dict(at=time.time(),estimates=two,pairs=pairs,full_seeds=use,
                        purpose='independent A3 comparison with native CPU; no production replacement'))
        use=read(decision)['full_seeds']
        if use and not all(any(read(f).get('ack') for f in (ROOT/str(s)).glob('k8a3-*-'+arm+'-full-g*.json')) for s in use):
            submit_cloud(batch,'full',1,use)


def transfer_outputs():
    import ma_oms
    from tide_cloud_allocation import PROJECT
    east=Store.named('east')
    for until in ('short','full'):
        marker=ROOT/('east-'+until+'.json')
        if marker.is_file():
            continue
        expected=[(s,b) for b in (2,4) for s in SEEDS]
        if until=='full':
            decisions=[ROOT/(arm_id('npu',b)+'-decision.json') for b in (2,4)]
            if not all(f.is_file() for f in decisions):
                continue
            expected=[(s,b) for b,f in zip((2,4),decisions) for s in read(f)['full_seeds']]
        files=[ROOT/str(s)/'published'/(arm_id('npu',b)+'-'+until+'.json') for s,b in expected]
        if not all(f.is_file() for f in files):
            continue
        rows=[read(f) for f in files]
        tag='tide-k8-a3-20261130-'+until
        if ma_oms.receipt_path(tag).is_file():
            rec=read(ma_oms.receipt_path(tag))
            if rec.get('task_id') and rec.get('phase')!='verified':
                rec=ma_oms.status(tag)
                if rec.get('last',{}).get('status')!=5:
                    continue
                ma_oms.wait(tag,timeout=30)
        missing=[r for r in rows if not east.head(r['object'])]
        if missing:
            ma_oms.submit('guiyang','east',[r['object'] for r in missing],operation_id=tag,project=PROJECT,
                          hashes={r['object']:r['sha256'] for r in missing})
            continue
        write(marker,dict(at=time.time(),checkpoints=rows,operation=tag if ma_oms.receipt_path(tag).is_file() else None))


def watch():
    with (ROOT/'controller.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline=min(read(ROOT/str(s)/'plan.json')['deadline'] for s in SEEDS)+1800
        while time.time()<deadline:
            try:
                archive_inputs()
                status=collect()
                advance_study(status)
                persist_endpoints(status)
                transfer_outputs()
                # Publish new paired results promptly even while the native CPU seeds are running.
                pairfile=ROOT/'pairs.json'
                if not pairfile.exists() or read(pairfile)!=status['pairs']:
                    write(pairfile,status['pairs'])
                store=Store.named('east')
                remote_pairs=f'{ARTIFACTS}/pairs/{sha(pairfile)}.json'
                if not store.head(remote_pairs):
                    store.put_file(remote_pairs,pairfile)
                if all((ROOT/('east-'+phase+'.json')).is_file() for phase in ('short','full')) and len(status['native_final'])==2:
                    final=dict(at=time.time(),state='completed',pairs=status['pairs'],native_final=status['native_final'])
                    write(ROOT/'final.json',final)
                    store.put_file(ARTIFACTS+'/final.json',ROOT/'final.json')
                    return
                write(ROOT/'controller.json',dict(state='running',at=time.time(),pairs=len(status['pairs'])))
            except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                write(ROOT/'controller.json',dict(state='retrying',at=time.time(),error=str(exc)[-900:]))
            time.sleep(45)
        write(ROOT/'controller.json',dict(state='deadline',at=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','cpu','npu','collect','watch'])
    p.add_argument('--batch',type=int,choices=(2,4),default=2)
    p.add_argument('--until',choices=('short','full'),default='short')
    p.add_argument('--generation',type=int,default=1)
    p.add_argument('--seed',type=int,choices=SEEDS,action='append')
    args=p.parse_args()
    prepare()
    if args.action=='cpu':
        for z in capture()['seeds'].values():
            print(json.dumps(submit_cpu(z)))
    if args.action=='npu':
        submit_cloud(args.batch,args.until,args.generation,args.seed or SEEDS)
    if args.action=='collect':
        status=collect()
        print(json.dumps({'at':status['at'],'pairs':status['pairs'],'failures':status['failures']},ensure_ascii=False))
    if args.action=='watch':
        watch()
