"""Measure the late k8 batches sequentially inside one local runq chip allocation."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from tide_portable import read, require, sha, write


def rq(*argv):
    if argv[0] == 'submit':
        from tide_cloud_allocation import local_npu_enabled
        require(local_npu_enabled(), 'R3 uses Guiyang for NPU training')
    return json.loads(subprocess.check_output(['runq', '--json', *map(str, argv)], timeout=30))


def occupancy(card, unit):
    snapshot = rq('devices', '--card', card)
    chip = snapshot['cards'][str(card)]
    processes = chip['processes']
    require(chip['health'] == 'OK' and isinstance(processes, list), 'missing chip process table')
    return dict(at=snapshot['at'], free_mib=(chip['total']-chip['used'])//2**20,
                own_mib=sum(r['bytes'] or 0 for r in processes if unit and r['unit']==unit)//2**20,
                others=[r['pid'] for r in processes if not unit or r['unit']!=unit])


def submit(area, card):
    from tide_a3_handoff_study import ROOT, REPO, FILES, capture
    seed = 2026112001
    z = capture()['seeds'][str(seed)]
    source = ROOT/str(seed)
    planfile = area/'plan.json'
    if not planfile.is_file():
        area.mkdir(mode=0o700, parents=True, exist_ok=True)
        plan = read(source/'plan.json')
        for name in (*FILES, Path(__file__).name):
            path = (Path(__file__).parent/name if name in ('tide_a3_handoff.py', Path(__file__).name)
                    else source/'release'/name)
            shutil.copyfile(path, area/name)
        plan.update(site='local-npu-comparison', batches=[2, 4, 8], original_plan=sha(source/'plan.json'),
                    frozen=z['frozen'], snapshot=z['snapshot'], card=card,
                    deadline=min(plan['deadline'], int(time.time())+5400),
                    code={n:sha(area/n) for n in (*FILES,Path(__file__).name)})
        write(planfile,plan)
    plan=read(planfile)
    require(plan['card']==card, 'already bound to another chip')
    key='k8-a3-samechip-'+sha(planfile)[:20]
    if (area/'submission.json').exists():
        return read(area/'submission.json')
    sample=occupancy(card,None)
    require(not sample['others'] and sample['own_mib']==0 and sample['free_mib']>60000, 'chip already in use')
    room = sample['free_mib']-64
    # Freeze the request as well as the runq key so a lost acknowledgement can be retried.
    request=area/'request.json'
    if not request.exists():
        write(request,dict(key=key,card=card,hbm_mib=room,baseline=sample))
    rec=read(request)
    setup=('set -eo pipefail\nsource /usr/share/Modules/init/bash\nmodule purge\n'
           'module load ascend/dev-workspace-9.2.0\nexec "$@"')
    reply=rq('submit','--key',key,'--target','npu:'+str(card),'--backend','npu','--threads',4,
             '--ram-mib',32768,'--hbm-mib',rec['hbm_mib'],'--timeout',5400,'--estimated-seconds',3600,
             '--env','OMP_NUM_THREADS=4','--env','OPENBLAS_NUM_THREADS=1','--env','MKL_NUM_THREADS=4',
             '--','/bin/bash','-c',setup,'k8-trial',REPO/'.venv-pilot-r3/bin/python','-B','-u',
             area/Path(__file__).name,'worker',area,'--binding',sha(planfile))
    write(area/'submission.json',reply)
    return reply


def observe(command,path,record,card,unit):
    record.update(started=time.time(),samples=[occupancy(card,unit)])
    require(not record['samples'][0]['others'],'another process on the benchmark chip at admission')
    write(path,record)
    with subprocess.Popen(command) as child:
        while child.poll() is None:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                record['samples'].append(occupancy(card,unit))
                write(path,record)
        record.update(rc=child.returncode,finished=time.time())
        record['samples'].append(occupancy(card,unit))
        write(path,record)
        require(child.returncode==0, f"batch {record['batch']} exited {child.returncode}")


def run(area,binding):
    planfile=area/'plan.json'
    plan=read(planfile)
    require(sha(planfile)==binding and all(sha(area/n)==h for n,h in plan['code'].items()),
            'chip comparison release changed')
    card=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'])
    unit=rq('show',os.environ['RUNQ_JOB_ID'])['unit']
    require(card==plan['card'] and unit and os.environ['RUNQ_DEVICE']=='npu:0','wrong placement')
    for batch in plan['batches']:
        out=area/('b'+str(batch))
        out.mkdir(mode=0o700,exist_ok=True)
        record=dict(binding=binding,runq=int(os.environ['RUNQ_JOB_ID']),unit=unit,card=card,batch=batch)
        command=[sys.executable,'-B','-u',str(area/'tide_a3_handoff.py'),str(planfile),binding,
                 plan['frozen'],plan['snapshot'],str(out),str(batch),'short']
        observe(command,out/'observations.json',record,card,unit)


def submit_pair(area, cards):
    from tide_a3_handoff_study import capture, REPO
    from tide_segmented_worker import switch_tokens
    z=capture()['seeds']['2026112001']
    area.mkdir(mode=0o700, parents=True, exist_ok=True)
    planfile=area/'plan.json'
    case_id='k8-s2026112001'
    if not planfile.exists():
        require(len(cards)==len(set(cards))==2,'two independent chips required')
        baseline=[occupancy(card,None) for card in cards]
        require(all(not s['others'] and s['free_mib']>60000 and not s['own_mib'] for s in baseline),
                'two empty chips required at trial admission')
        cp=z['parent']
        task=read(z['task'])
        boundary=switch_tokens(cp['tokens'],task['batch_size'],8,task['sequence_length'],task['stream_chunks'])
        target=boundary+8192
        case=dict(task=z['native_id'],kind='short',ranks=2,batch=8,start=cp['tokens'],target=target,
                  parent={**cp,'path':z['snapshot'],'task_id':z['native_id']},parent_backend='cpu',
                  milestones=[target],milestone_eval_tokens=16384)
        code=('tide_segmented_worker.py','probe_cpu_npu_handoff.py','benchmark_tide_data_parallel.py',
              'tide_portable.py','tide_segmented_local.sh',Path(__file__).name)
        for name in code:
            shutil.copyfile(Path(__file__).parent/name,area/name)
        frozen=Path(z['frozen'])
        if not (area/'frozen').exists():
            (area/'frozen').symlink_to(frozen,target_is_directory=True)
        write(planfile,dict(cases={case_id:case},tasks={z['native_id']:z['fingerprint']},deadline=int(time.time())+3600,
              project_root=str(REPO),
              collective_timeout_seconds=360,freeze_sha256=sha(frozen/'freeze.json'),baseline=baseline,
              cards=cards,code={n:sha(area/n) for n in code}))
    plan=read(planfile)
    require(cards==plan['cards'] and all(sha(area/n)==h for n,h in plan['code'].items()),'paired trial changed')
    binding=sha(planfile)
    replies=[]
    for rank,card in enumerate(cards):
        key=f'k8-a3-dual-{binding[:20]}-r{rank}'
        reply=rq('submit','--key',key,'--target','npu:'+str(card),'--backend','npu','--threads',4,
                 '--ram-mib',32768,'--hbm-mib',plan['baseline'][rank]['free_mib']-64,'--timeout',3600,
                 '--estimated-seconds',1800,'--',sys.executable,'-B','-u',area/Path(__file__).name,
                 'rank',area,'--binding',binding,'--rank',rank)
        write(area/f'rank-{rank}.json',{**reply,'key':key})
        replies.append(reply)
    return replies


def advance_pair(root):
    area=root/'two-chip'
    single=root/'same-chip'
    if not (single/'plan.json').is_file():
        return {}
    if all((area/f'rank-{i}.json').exists() for i in range(2)):
        return dict(state='submitted',cards=read(area/'plan.json')['cards'])
    if time.time()>=read(single/'plan.json')['deadline']:
        return dict(state='admission_deadline')
    if not (single/'b4/short.json').is_file():
        return dict(state='waiting_for_measured_microbatch4')
    if (area/'plan.json').exists():
        cards=read(area/'plan.json')['cards']
    else:
        devices=rq('devices')['cards']
        cards=[i for i in (2,4,5) if (c:=devices.get(str(i),{})).get('health')=='OK' and
               c.get('processes')==[] and c['total']-c['used']>60000*2**20][:2]
        if len(cards)<2:
            return dict(state='waiting_for_two_empty_chips',available=cards)
    submit_pair(area,cards)
    return dict(state='submitted',cards=cards)


def run_rank(area,binding,rank):
    plan=read(area/'plan.json')
    require(sha(area/'plan.json')==binding and all(sha(area/n)==h for n,h in plan['code'].items()),
            'paired worker code or plan changed')
    card=plan['cards'][rank]
    require(str(card)==os.environ['ASCEND_RT_VISIBLE_DEVICES'] and os.environ['RUNQ_DEVICE']=='npu:0',
            'different paired chip allocation')
    job=rq('show',os.environ['RUNQ_JOB_ID'])
    case_id=next(iter(plan['cases']))
    os.chdir(plan['project_root'])
    command=['/bin/bash',area/'tide_segmented_local.sh',area,binding,case_id,str(rank),'1','45120']
    record=dict(binding=binding,runq=job['id'],unit=job['unit'],card=card,batch=8,rank=rank)
    observe(command,area/f'observations-{rank}.json',record,card,job['unit'])


def comparison(root):
    """Report each completed timed window, its quality endpoint and observed chip occupancy."""
    area=root/'same-chip'
    if not (area/'expected-documents.json').is_file():
        return {}
    expected=read(area/'expected-documents.json')
    target,docs=next(iter(expected['endpoints'].items()))
    target=int(target)
    plan=read(area/'plan.json')
    binding=sha(area/'plan.json')
    rows=[]
    def sample_info(paths):
        samples=[s for p in paths if p.is_file() for s in read(p)['samples']]
        return dict(samples=len(samples),samples_with_other_pids=sum(bool(s['others']) for s in samples))
    for batch in plan['batches']:
        out=area/('b'+str(batch))
        row=dict(batch=batch,ranks=1,cards=[plan['card']],state='waiting',**sample_info([out/'observations.json']))
        if (out/'observations.json').exists():
            row.update(state='running',runq=[read(out/'observations.json')['runq']])
        report=out/'short.json'
        training=out/'short-training.json'
        if training.is_file():
            r=read(report if report.is_file() else training)
            require(r['plan']==binding and r['parent']==expected['parent'] and r['target']==target and
                    r['batch']==batch and int(r['chip'])==plan['card'] and r['runq']==row['runq'][0] and
                    r['timing']['to_tokens']-r['boundary']==8192 and r['timing']['from_tokens']==r['boundary']
                    and len(r['updates'])==8192//(128*batch) and all(r[k]==v for k,v in docs.items()),
                    'single-chip window differs from frozen document replay')
            row.update(state='evaluating',training_tokens=8192,updates=len(r['updates']),rate=r['timing']['rate'],
                       seconds=r['timing']['seconds'],peak_gib=[r['memory']['npu_peak_reserved_bytes']/2**30])
            if report.exists():
                ev=r['selection']
                require(ev['split']=='selection' and ev['tokens']==16384 and ev['status']=='completed' and
                        math.isfinite(ev['nll']) and r['checkpoint']['tokens']==target,'incomplete single-chip selection')
                row.update(state='completed',nll=ev['nll'],eval_seconds=ev['seconds'],checkpoint=r['checkpoint']['sha256'],
                           report_sha256=sha(report),activity=r['activity'])
        failures=list(out.glob('failure-short-*.json'))
        if failures and row['state']!='completed':
            trace=read(failures[-1])['trace']
            row.update(state='capacity_error' if 'out of memory' in trace.lower() else 'failed',
                       error=trace.strip().splitlines()[-1][:1000],failure_sha256=sha(failures[-1]))
            reserved=re.search(r'([0-9.]+) GiB reserved in total by PyTorch',row['error'])
            if row['state']=='capacity_error' and reserved:
                row['oom_reserved_gib']=float(reserved[1])
        rows.append(row)
    paired=root/'two-chip'
    if (paired/'plan.json').exists():
        pp=read(paired/'plan.json')
        case_id,case=next(iter(pp['cases'].items()))
        out=paired/'out'/case_id
        observations=[paired/f'observations-{i}.json' for i in range(2)]
        row=dict(batch=8,ranks=2,cards=pp['cards'],state='running',**sample_info(observations))
        ranks=[paired/f'rank-{i}.json' for i in range(2)]
        row['runq']=[read(f)['id'] for f in ranks if f.exists()]
        if all((out/f'training-{i}.json').exists() for i in range(2)):
            rr=[read(out/f'training-{i}.json') for i in range(2)]
            require(all(r['plan']==sha(paired/'plan.json') and r['case']==case_id and r['parent']==expected['parent']
                        and r['prefix_tokens']==target-8192 and r['tokens']==target and r['steps']-r['prefix_steps']==8
                        and r['batch']==8 and r['world']==2 and r['rank']==i and int(r['job'])==row['runq'][i]
                        and int(r['physical_device'])==pp['cards'][i] and all(r[k]==v for k,v in docs.items())
                        for i,r in enumerate(rr)), 'paired rank training identity differs')
            wall=max(r['timed_seconds'] for r in rr)
            row.update(state='evaluating',training_tokens=8192,updates=8,rate=8192/wall,seconds=wall,
                       peak_gib=[r['memory']['npu_peak_reserved_bytes']/2**30 for r in rr])
            if all('activity' in r for r in rr):
                activities=[r['activity'] for r in rr]
                require(all(a['measured_external_tokens']==512 for a in activities) and
                        len({a['backbone_total_parameters'] for a in activities})==1,'wrong per-rank work sample')
                row['activity']=dict(backbone_total_parameters=activities[0]['backbone_total_parameters'],
                    measured_external_tokens=1024,mean_active_backbone_parameters=sum(
                        a['mean_active_backbone_parameters'] for a in activities)/2)
            done=[out/f'done-{i}.json' for i in range(2)]
            if all(f.exists() for f in done):
                path=out/f'selection-{target}.json'
                selection=read(path)
                ev=selection['selection']
                resume=read(out/'resume.json')
                require(selection['plan']==rr[0]['plan'] and selection['coverage']==docs['coverage']
                        and selection['stream_rng']==docs['stream_rng'] and ev['tokens']==16384 and
                        ev['status']=='completed' and ev['split']=='selection' and math.isfinite(ev['nll']) and
                        resume['plan']==rr[0]['plan'] and resume['tokens']==target and len(resume['ranks'])==2
                        and len({p['parameters'] for p in resume['ranks']})==1
                        and all(read(f)['job']==r['job'] and read(f)['tokens']==target for r,f in zip(rr,done)),
                        'unverified paired rank or quality endpoint')
                row.update(state='completed',nll=ev['nll'],eval_seconds=ev['seconds'],report_sha256=sha(path),
                           peak_gib=[read(f)['memory']['npu_peak_reserved_bytes']/2**30 for f in done])
        failed=sorted(out.glob('failure-*.json'))
        if failed and row['state']!='completed':
            row.update(state='failed',error=read(failed[0])['trace'].strip().splitlines()[-1][:1000])
        rows.append(row)
    return dict(schema='tide-r3-k8-chip-comparison/v1',seed=plan['seed'],site=plan['site'],parent=expected['parent'],
                boundary=target-8192,target=target,selection_tokens=16384,coverage=docs['coverage'],stream_rng=docs['stream_rng'],
                single_plan=binding,rows=rows)


def archive(root):
    from tide_a3_handoff_study import ARTIFACTS, Store, object_key
    summary=comparison(root)
    require(summary and all(r['state'] in ('completed','capacity_error','failed') for r in summary['rows']),
            'chip measurements still running')
    east=Store.named('east')
    ledger=root/'chip-archive.json'
    manifest=read(ledger) if ledger.exists() else {}
    def publish(path, key, checksum):
        if manifest.get(key)==checksum:
            return
        east.put_file(key,path,sha256=checksum)
        if key.startswith(object_key('')):
            head=east.head(key)
            east.stream(key,expected=checksum,etag=head['etag'])
        manifest[key]=checksum
        write(ledger,manifest)
    for name in ('same-chip','two-chip'):
        area=root/name
        if not (area/'plan.json').is_file():
            continue
        plan=read(area/'plan.json')
        prefix=f"{ARTIFACTS}/chip-trials/{sha(area/'plan.json')}"
        observations=(list(area.glob('b[248]/observations.json')) if name=='same-chip'
                      else list(area.glob('observations-*.json')))
        require(len(observations)==(len(plan['batches']) if name=='same-chip' else 2) and
                all('rc' in read(p) for p in observations),'waiting for final chip process samples')
        expected_keys=([read(area/'request.json')['key']] if name=='same-chip'
                       else [read(area/f'rank-{i}.json')['key'] for i in range(2)])
        owners={}
        for path in observations:
            obs=read(path)
            job=rq('show',obs['runq'])
            row=next(r for r in summary['rows'] if r['batch']==obs['batch'] and
                     r['ranks']==(1 if name=='same-chip' else 2))
            require(job['job_key'] in expected_keys and job['id'] in row['runq'] and job['physical_card']==obs['card']
                    and job['state'] in ('completed','failed') and job['finished']
                    and (obs['rc']==0)==(row['state']=='completed'),'chip process and experiment verdict disagree')
            owners[job['job_key']]={k:job.get(k) for k in ('id','job_key','state','rc','physical_card','pid','ticks',
                                                          'submitted','started','finished','unit','usage','request')}
        require(set(owners)==set(expected_keys) and all((j['rc']==0)==all(r['state']=='completed'
                for r in summary['rows'] if j['id'] in r['runq']) for j in owners.values()),'unexpected runq exit')
        if not (area/'runq-final.json').is_file():
            write(area/'runq-final.json',owners)
        if name=='same-chip':
            for batch in plan['batches']:
                report=area/('b'+str(batch))/'short.json'
                if report.is_file():
                    cp=read(report)['checkpoint']
                    publish(Path(cp['path']),object_key(cp['sha256']),cp['sha256'])
        else:
            for path in (area/'out').glob('*/resume.json'):
                for cp in read(path)['ranks']:
                    publish(Path(cp['path']),object_key(cp['sha256']),cp['sha256'])
            for path in (area/'out').glob('*/small-batch-boundary.json'):
                h=read(path)['sha256']
                publish(path.parent/'checkpoints/small-batch-boundary.pt',object_key(h),h)
        paths=[*area.glob('*.json'),*(area/n for n in plan['code'])]
        for folder in (area.glob('b[248]') if name=='same-chip' else (area/'out').glob('*')):
            paths.extend(folder.glob('*.json'))
        for path in paths:
            publish(path,f"{prefix}/{path.relative_to(area).as_posix()}",sha(path))
    file=root/'chip-comparison-final.json'
    write(file,summary)
    publish(file,f"{ARTIFACTS}/chip-trials/reports/{sha(file)}.json",sha(file))
    index_sha=sha(ledger)
    index_key=f"{ARTIFACTS}/chip-trials/reports/manifest-{index_sha}.json"
    east.put_file(index_key,ledger,sha256=index_sha)
    east.stream(index_key,expected=index_sha)
    return dict(objects=len(manifest),comparison_sha256=sha(file),manifest_key=index_key,manifest_sha256=index_sha)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('submit','pair','worker','rank','documents','report','archive'))
    p.add_argument('area',type=Path)
    p.add_argument('--card',type=int)
    p.add_argument('--cards',type=int,nargs=2)
    p.add_argument('--binding')
    p.add_argument('--rank',type=int,choices=(0,1))
    a=p.parse_args()
    area=a.area.resolve()
    if a.action=='submit':
        print(json.dumps(submit(area,a.card)))
    elif a.action=='pair':
        print(json.dumps(submit_pair(area,a.cards)))
    elif a.action=='documents':
        from tide_a3_handoff_study import capture,expected_documents
        expected_documents(capture()['seeds']['2026112001'],area,short_only=True)
    elif a.action=='archive':
        print(json.dumps(archive(area)))
    elif a.action=='report':
        print(json.dumps(comparison(area),ensure_ascii=False))
    elif a.action=='rank':
        run_rank(area,a.binding,a.rank)
    else:
        run(area,a.binding)
