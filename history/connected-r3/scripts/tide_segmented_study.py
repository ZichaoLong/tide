"""Place bounded checkpoint forks on local runq and evaluate their paired selection endpoints."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from tide_cloud_allocation import PREFIX, REPO, Store, local_npu_enabled
from tide_portable import read, require, sha, write
from tide_segmented_archive import archive_endpoint, archive_inputs
from tide_segmented_worker import segmented_steps

MI=2**20
LIVE={'queued','reserved','starting','running','stopping'}
FAILED={'rank_failed','gang_admission_timeout','missing_endpoint','prefix_failed','invalid_endpoint'}
PREFIX_OBS=PREFIX+'/segmented/20261129'


def rq(*args):
    if args[0] == 'submit':
        require(local_npu_enabled(), 'R3 uses Guiyang for NPU training')
    r=subprocess.run(['runq','--json',*map(str,args)],capture_output=True,text=True,timeout=45)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout)[-550:])
    return json.loads(r.stdout)


def key_for(case,gen,rank):
    return f'r3-segmented-{case}-g{gen}-r{rank}'


def result(area,plan,case_id,tokens):
    case=plan['cases'][case_id]
    out=area/'out'/case_id
    path=out/f'selection-{tokens}.json'
    if not path.is_file():
        return None
    r=read(path)
    seed=int(case['task'].split('-s')[-1])
    task_path=area/'frozen/tasks'/(case['task']+'.json')
    require(sha(task_path)==plan['tasks'][case['task']], 'changed fork request')
    task=read(task_path)
    parent=case.get('parent')
    if case.get('prefix_case'):
        parent=read(area/'out'/case['prefix_case']/'prefix.json')['checkpoint']
    require(r['plan']==sha(area/'plan.json') and r['case']==case_id and r['rank']==0 and r['tokens']==tokens
            and r['seed']==seed==task['seed'] and r['world']==case['ranks'] and r['batch']==case['batch']
            and r['steps']==segmented_steps(task,case,tokens) and r['parent']==(parent or {}).get('sha256'),
            'selection result has another identity')
    ev=r['selection']
    count=case['eval_tokens'] if tokens==case['target'] and case['kind']!='short' else 4096
    require(ev['split']=='selection' and ev['status']=='completed' and ev['tokens']==count
            and math.isfinite(ev['nll']) and ev['nll']>=0, 'invalid selection result')
    if tokens==case['target']:
        if not all((out/f'done-{i}.json').exists() for i in range(case['ranks'])):
            return None
        resume=read(out/'resume.json')
        require(resume['case']==case_id and resume['tokens']==tokens and resume['plan']==r['plan'] and resume['coverage']==r['coverage']
                and len(resume['ranks'])==case['ranks'],'missing validated common checkpoint')
        walls=[]
        for i,part in enumerate(resume['ranks']):
            done=read(out/f'done-{i}.json')
            require(all(done[k]==r[k] for k in ('plan','case','seed','world','batch','parent','tokens','steps'))
                    and done['rank']==i and part['tokens']==tokens and part['coverage']==r['coverage']
                    and part['task_id']==case['task'] and part['parameters']==resume['ranks'][0]['parameters'],
                    'another rank or trajectory in terminal receipts')
            walls.append(done['elapsed_seconds'])
        r['elapsed_seconds']=max(walls)
        timing=out/'runq-timing.json'
        if timing.exists():
            v=read(timing)
            require(v['plan']==r['plan'] and v['case']==case_id and len(v['ranks'])==case['ranks']
                    and all(str(q['id'])==str(read(out/f'done-{i}.json')['job']) for i,q in enumerate(v['ranks'])),
                    'runq timing belongs to other workers')
            r['runq_wall_seconds']=v['last_exit']-v['first_start']
            require(r['runq_wall_seconds']>0,'invalid runq wall time')
    return r


def paired_endpoint(area,plan,stem,role,tokens):
    cand=result(area,plan,stem+'-candidate',tokens)
    if not cand:
        return None
    if role=='m' and tokens==2*MI:
        ref=plan['baseline_endpoints'][stem]
    else:
        baseline=stem+('-short' if role=='m' else '-baseline')
        b=result(area,plan,baseline,tokens)
        if not b:
            return None
        ref=dict(nll=b['selection']['nll'],parent=b['parent'],coverage=b['coverage'],
                 stream_rng=b['stream_rng'],selection_tokens=b['selection']['tokens'])
    require(ref['parent']==cand['parent'] and ref['coverage']==cand['coverage']
            and ref['stream_rng']==cand['stream_rng'] and ref['selection_tokens']==cand['selection']['tokens'],
            'paired prefix, ordered documents, stream stop or validation exposure differs')
    seconds=cand.get('runq_wall_seconds',cand['elapsed_seconds'])
    rate=(tokens-MI)/seconds
    return dict(delta_nll=cand['selection']['nll']-ref['nll'],small_nll=ref['nll'],
                switched_nll=cand['selection']['nll'],selection_tokens=ref['selection_tokens'],
                elapsed_seconds=seconds,timing_scope='runq_first_start_to_last_exit' if 'runq_wall_seconds' in cand else 'worker_loop',
                wall_tokens_s=rate,remaining_from_switch_hours=11*MI/rate/3600,
                parent=cand['parent'],ordered_training_blocks=cand['coverage'])


def comparisons(area,plan):
    report={}
    for family in plan['families']:
        for role in ('m','c'):
            pairs,errors={},{}
            for seed in plan['seeds']:
                for tokens in (MI+8192,2*MI):
                    key=f'{seed}/{tokens}'
                    try:
                        r=paired_endpoint(area,plan,f'{role}{family}-s{seed}',role,tokens)
                    except (ValueError,KeyError,TypeError,OSError) as exc:
                        errors[key]=str(exc)
                        continue
                    if r:
                        pairs[key]=r
            final=[pairs.get(f'{s}/{2*MI}') for s in plan['seeds']]
            status='invalid_evidence' if errors else 'awaiting_pairs'
            if not errors and all(final):
                status=('awaiting_runq_wall' if any(v['timing_scope']!='runq_first_start_to_last_exit' for v in final)
                        else 'quality_outside_margin' if any(v['delta_nll']>plan['nll_margin'] for v in final)
                        else 'quality_pass_speed_below_target' if any(v['remaining_from_switch_hours']>plan['wall_hours'] for v in final)
                        else 'passed')
            report[role+family]=dict(status=status,pairs=pairs,errors=errors)
    return report


def control_effects(plan, packed):
    effects={}
    for fam in plan['families']:
        subjects,controls=packed['m'+fam]['pairs'],packed['c'+fam]['pairs']
        for key in sorted(subjects.keys() & controls.keys()):
            m,c=subjects[key],controls[key]
            old=m['small_nll']-c['small_nll']
            new=m['switched_nll']-c['switched_nll']
            effects[fam+'/'+key]=dict(small_subject_minus_control=old,switched_subject_minus_control=new,
                difference_in_differences=new-old,rank_reversed=old*new<0,
                close_rank=min(abs(old),abs(new))<=plan['nll_margin'])
    return effects


def choose_full(plan, packed):
    return next((fam for fam in plan['full_priority'] if packed['m'+fam]['status']=='passed'
                 and packed['c'+fam]['status'] in ('passed','quality_pass_speed_below_target')), None)


def speed_policy(area,plan):
    """Freeze the fallback requested for meaningful savings above the 72 h target."""
    root=REPO/'.local/modelarts-r3/control'
    path=area/'speed-policy.json'
    if path.is_file():
        policy=read(path)
        require(policy['plan']==sha(area/'plan.json'),'speed rule bound to another study')
        return policy
    observations={}
    for fam,model in plan['families'].items():
        f=root/'campaign/campaign/model-admissions'/model['model']/'audit.json'
        require(sha(f)==plan['audits'][fam]['audit_sha256'],'different production A3 admission')
        evidence={e['result_sha256']:e for e in read(f)['evidence']}
        for seed in plan['seeds']:
            stem=f'm{fam}-s{seed}'
            digest=plan['baseline_endpoints'][stem]['result_sha256']
            file=evidence[digest]['result_path']
            require(sha(file)==digest,'changed small-batch reference')
            r=read(file)
            observations[stem]=dict(result_sha256=digest,tokens_per_second=r['training']['segment_tokens']/r['wall_seconds'])
    policy=dict(plan=sha(area/'plan.json'),minimum_speedup=1.5,minimum_hours_saved=24,maximum_switch_hours=96,
                native_a3=observations)
    write(path,policy)
    return policy


def substantial_savings(plan,packed,policy,current_rates,now):
    candidates={}
    for fam in plan['full_priority']:
        if (packed['m'+fam]['status']!='quality_pass_speed_below_target' or
                packed['c'+fam]['status'] not in ('passed','quality_pass_speed_below_target')):
            continue
        checks=[]
        for seed in plan['seeds']:
            pair=packed['m'+fam]['pairs'][f'{seed}/{2*MI}']
            ref=max(current_rates.get(fam,0),policy['native_a3'][f'm{fam}-s{seed}']['tokens_per_second'])
            baseline=11*MI/ref/3600
            h=pair['remaining_from_switch_hours']
            # Price the native prefix still needed by the formal seed before claiming the single slot.
            prefix=next(c for c in plan['cases'].values() if c.get('conditional_full') and c['family']==fam and c['kind']=='prefix')
            prefix_hours=(prefix['target']-prefix['start'])/ref/3600
            checks.append(dict(seed=seed,original_hours=baseline,switched_hours=h,prefix_hours=prefix_hours,
                qualifies=baseline>=policy['minimum_speedup']*h and baseline-h>=policy['minimum_hours_saved']
                and h<=policy['maximum_switch_hours'] and (h+prefix_hours)*3600<=plan['deadline']-now))
        candidates[fam]=checks
    return candidates


def terminal_timing(area,plan,state,jobs):
    for k,rec in state['submissions'].items():
        out=area/'out'/k
        path=out/'runq-timing.json'
        if path.exists() or not (out/'done-0.json').exists():
            continue
        ranks=[jobs.get(key_for(k,rec['generation'],i)) for i in range(plan['cases'][k]['ranks'])]
        if all(j and j['state']=='completed' and j['started'] and j['finished'] for j in ranks):
            require(all(int(rec['jobs'][str(i)])==j['id'] and j['finished']>=j['started'] for i,j in enumerate(ranks)),
                    'changed segmented runq identities')
            write(path,dict(plan=state['plan'],case=k,first_start=min(j['started'] for j in ranks),
                last_exit=max(j['finished'] for j in ranks),
                ranks=[{f:j.get(f) for f in ('id','started','finished','submitted','pid','ticks')} for j in ranks]))


def resources(case,stem):
    if stem.startswith('c'):
        return 10240,20480
    # Includes the original small-batch checkpoint and warm-start owners on each rank.
    return (20480 if case['ranks']>1 or case['family']=='475' else 15360),24576


def place(cards,previous,occupied,hbm,world):
    choices=[]
    for key,v in cards.items():
        i=int(key)
        p=previous.get(key,{})
        if i in occupied or not p or any(x.get('health')!='OK' or x.get('core') is None
                or x['core']>20 or x['total']-x['used']<hbm*2**20 for x in (v,p)):
            continue
        choices.append((bool(v.get('processes')),max(v['core'],p['core']),-min(v['total']-v['used'],p['total']-p['used']),i))
    return sorted(x[-1] for x in sorted(choices)[:world]) if len(choices)>=world else []


def eligible(k,c,area,chosen):
    if c.get('conditional_full') and c['family']!=chosen:
        return False
    if c.get('prefix_case'):
        prefix=area/'out'/c['prefix_case']
        if not (prefix/'prefix.json').is_file() or not (prefix/'done-0.json').is_file():
            return False
    return True


def tick(area,plan,state):
    path=area/'dispatch.json'
    binding=sha(area/'plan.json')
    require(state['plan']==binding,'dispatch ledger from another study')
    for name,h in plan['inputs'].items():
        require(sha(area/name)==h,'frozen experiment executable or matching inputs changed')
    queue=rq('status')
    jobs={j.get('job_key'):j for j in queue['jobs'] if j.get('job_key')}
    terminal_timing(area,plan,state,jobs)
    packed=comparisons(area,plan)
    savings={}
    policy=area/'speed-policy.json'
    if policy.is_file():
        forecast=REPO/'.local/modelarts-r3/control/completion-plan.json'
        current={}
        if forecast.exists():
            timing=read(forecast)
            if timing['production_sha256']==plan['production_sha256'] and time.time()-timing['queue_observed']<1200:
                speeds={r.get('fingerprint'):r['tokens_per_second'] for r in timing['tasks'] if r['speed_source']=='live_attempt_wall'}
                current={fam:speeds.get(m['formal_sha256'],0) for fam,m in plan['families'].items()}
        savings=substantial_savings(plan,packed,read(policy),current,time.time())
    if not state.get('full_family'):
        chosen=choose_full(plan,packed)
        reason='both_seeds_within_72h'
        if not chosen:
            chosen=next((fam for fam,checks in savings.items() if all(v['qualifies'] for v in checks)),None)
            reason='both_seeds_substantial_wall_saving'
        if chosen:
            state['full_family']=chosen
            state['full_reason']=reason
            write(path,state)
    first=rq('devices')['cards']
    time.sleep(1.2)
    cards=rq('devices')['cards']
    occupied={j.get('physical_card') for j in jobs.values() if j.get('backend')=='npu' and j['state'] in LIVE}
    from tide_local_cpu import extra_room
    threads_free,ram_bytes=extra_room(queue)
    ram_free=ram_bytes//2**20
    slots=state['submissions']
    statuses={}
    def priority(k):
        c=plan['cases'][k]
        # Open each representative and its control before a second seed takes the same resources.
        role=0 if c['kind']=='full' or c.get('conditional_full') else 1
        seed=plan['seeds'].index(int(c['task'].split('-s')[1])) if not c.get('conditional_full') else 0
        phase={'candidate':0,'short':1,'prefix':2,'baseline':1,'full':0}[c['kind']]
        return role,seed,phase,k
    for index,k in enumerate(sorted(plan['cases'],key=priority)):
        c=plan['cases'][k]
        out=area/'out'/k
        if all((out/f'done-{rank}.json').is_file() for rank in range(c['ranks'])):
            try:
                require(result(area,plan,k,c['target']) is not None,'missing terminal selection')
                statuses[k]='completed'
            except (ValueError,KeyError,OSError) as exc:
                statuses[k]='invalid_endpoint'
                slots.setdefault(k,{})['terminal']='invalid_endpoint'
                write(out/'endpoint-error.json',dict(at=time.time(),reason=str(exc)))
            continue
        if k not in slots:
            if slots.get(c.get('prefix_case'),{}).get('terminal'):
                statuses[k]='prefix_failed'
                continue
            if not eligible(k,c,area,state.get('full_family')):
                parent=slots.get(c.get('prefix_case'),{})
                statuses[k]=('prefix_failed' if parent.get('terminal') else
                             'conditional' if c.get('conditional_full') else 'awaiting_prefix')
                continue
            hbm,ram=resources(c,k)
            if c['ranks']*4>threads_free or c['ranks']*ram>ram_free:
                statuses[k]='awaiting_capacity'
                continue
            target=place(cards,first,occupied,hbm,c['ranks'])
            if not target:
                statuses[k]='awaiting_capacity'
                continue
            slots[k]=dict(cards=target,generation=1,created=time.time(),jobs={},hbm_mib=hbm,ram_mib=ram)
            threads_free-=c['ranks']*4
            ram_free-=c['ranks']*ram
            write(path,state)
        rec=slots[k]
        gen=rec['generation']
        ks=[key_for(k,gen,i) for i in range(c['ranks'])]
        observed=[jobs.get(key) for key in ks]
        bad=[j for j in observed if j and j['state'] in ('failed','cancelled','blocked','unconfirmed')]
        missing=any(j and j['state']=='completed' and not (out/f'done-{i}.json').is_file() for i,j in enumerate(observed))
        overdue=any(j and j['state']=='running' for j in observed) and any(not j or j['state'] in ('reserved','queued') for j in observed) and time.time()-rec['created']>300
        if bad or overdue or missing or rec.get('terminal'):
            for j in observed:
                if j and j['state'] in LIVE:
                    rq('cancel',j['id'])
            rec['terminal']=rec.get('terminal') or ('rank_failed' if bad else 'missing_endpoint' if missing else 'gang_admission_timeout')
            statuses[k]=rec['terminal']
            continue
        occupied.update(rec['cards'])
        for rank,(key,chip,j) in enumerate(zip(ks,rec['cards'],observed)):
            if j:
                rec['jobs'][str(rank)]=j['id']
                continue
            if str(rank) in rec['jobs']:
                raise ValueError('previously registered local runq job disappeared: '+key)
            remaining=int(plan['deadline']-rec['created'])
            require(remaining>0 and time.time()<plan['deadline'],'study deadline')
            args=['submit','--key',key,'--target','npu:'+str(chip),'--backend','npu','--threads','4',
                  '--ram-mib',rec['ram_mib'],'--hbm-mib',rec['hbm_mib'],'--priority',42000,
                  '--timeout',remaining,'--estimated-seconds',min(remaining,math.ceil((c['target']-c['start'])/35)+900),
                  '--metadata',json.dumps(dict(project='tide-learning-lab',study=plan['study'],case=k,rank=rank)),
                  '--','/bin/bash',str(area/'tide_segmented_local.sh'),str(area),binding,k,rank,gen,34000+index*64]
            saved=rec.setdefault('requests',{}).setdefault(str(rank),args)
            write(path,state)
            reply=rq(*saved)
            ident=reply.get('id') or reply.get('job',{}).get('id')
            require(type(ident) is int,'runq did not acknowledge rank: '+str(reply)[:240])
            rec['jobs'][str(rank)]=ident
            write(path,state)
        statuses[k]='running' if all(j and j['state']=='running' for j in observed) else 'dispatched'
    write(path,state)
    summary=dict(schema='tide-segmented-status/v1',at=time.time(),plan=binding,study=plan['study'],cases=statuses,
                 counts=dict(Counter(statuses.values())),comparisons=packed,control_effects=control_effects(plan,packed),
                 full_family=state.get('full_family'),full_reason=state.get('full_reason'),speed_alternative=savings,
                 submissions={k:v['jobs'] for k,v in slots.items()})
    write(area/'status.json',summary)
    return summary


def serve(area):
    if not local_npu_enabled():
        return
    plan=read(area/'plan.json')
    east=Store.named('east')
    state=read(area/'dispatch.json') if (area/'dispatch.json').is_file() else dict(plan=sha(area/'plan.json'),submissions={})
    remote=PREFIX_OBS+'/'+state['plan']
    speed_policy(area,plan)
    east.put_file(remote+'/speed-policy.json',area/'speed-policy.json')
    for p in [area/'plan.json',area/'frozen/freeze.json',*(area/n for n in plan['inputs']),*(area/'frozen/tasks').glob('*.json')]:
        east.put_file(remote+'/'+str(p.relative_to(area)),p)
    archived=set()
    seal_path=area/'recovery-archive.json'
    seals=read(seal_path) if seal_path.is_file() else dict(plan=state['plan'],sealed=[],errors={})
    require(seals['plan']==state['plan'],'endpoint archive belongs to another study')
    pool=ThreadPoolExecutor(max_workers=3)
    pending={}
    while time.time()<plan['deadline']:
        try:
            s=tick(area,plan,state)
            for key, future in list(pending.items()):
                if future.done():
                    try:
                        future.result()
                        seals['sealed'].append(key)
                        seals['errors'].pop(key,None)
                    except Exception as exc:
                        seals['errors'][key]=str(exc)
                    del pending[key]
                    write(seal_path,seals)
            completed=[k for k,v in s['cases'].items() if v=='completed' and (area/'out'/k/'runq-timing.json').exists()]
            for key in ['inputs',*completed]:
                if key not in pending and key not in seals['sealed']:
                    pending[key]=(pool.submit(archive_inputs,area,east,remote) if key=='inputs' else
                                  pool.submit(archive_endpoint,area,plan,key,east,remote))
            for file in (area/'out').glob('*/selection-*.json'):
                if file not in archived:
                    east.put_file(remote+'/'+str(file.relative_to(area)),file)
                    archived.add(file)
            for name in ('dispatch.json','status.json'):
                east.put_file(remote+'/'+name,area/name,overwrite=True)
            if seal_path.exists():
                east.put_file(remote+'/recovery-archive.json',seal_path,overwrite=True)
            if (not pending and not seals['errors'] and len(completed)==s['counts'].get('completed',0) and
                    all(v in {'completed','conditional'} | FAILED for v in s['cases'].values())):
                write(area/'closed.json',dict(at=time.time(),reason='matrix_terminal',counts=s['counts']))
                return
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            write(area/'controller-error.json',dict(at=time.time(),reason=str(exc)))
            print(type(exc).__name__,exc,flush=True)
        time.sleep(30)
    write(area/'closed.json',dict(at=time.time(),reason='study_deadline',archive=seals))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--area',required=True,type=Path)
    args=cli.parse_args()
    area=args.area.resolve()
    with (area/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        serve(area)
