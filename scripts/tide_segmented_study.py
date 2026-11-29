"""Place bounded checkpoint forks on local runq and evaluate their paired selection endpoints."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from tide_cloud_allocation import PREFIX, Store
from tide_portable import read, require, sha, write

MI=2**20
LIVE={'queued','starting','running','stopping'}
PREFIX_OBS=PREFIX+'/segmented/20261129'


def rq(*args):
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
    require(r['plan']==sha(area/'plan.json') and r['case']==case_id and r['rank']==0 and r['tokens']==tokens,
            'selection result has another identity')
    ev=r['selection']
    require(ev['split']=='selection' and ev['status']=='completed' and math.isfinite(ev['nll']), 'invalid selection result')
    if tokens==case['target']:
        if not all((out/f'done-{i}.json').exists() for i in range(case['ranks'])):
            return None
        resume=read(out/'resume.json')
        require(resume['tokens']==tokens and resume['plan']==r['plan'] and resume['coverage']==r['coverage']
                and len(resume['ranks'])==case['ranks'],'missing validated common checkpoint')
        r['elapsed_seconds']=max(read(out/f'done-{i}.json')['elapsed_seconds'] for i in range(case['ranks']))
    return r


def comparisons(area,plan):
    report={}
    for family in plan['families']:
        for role in ('m','c'):
            pairs={}
            for seed in plan['seeds']:
                stem=f'{role}{family}-s{seed}'
                candidate=stem+'-candidate'
                for tokens in (MI+8192,2*MI):
                    cand=result(area,plan,candidate,tokens)
                    if not cand:
                        continue
                    if role=='m' and tokens==2*MI:
                        ref=plan['baseline_endpoints'][stem]
                    else:
                        baseline=stem+('-short' if role=='m' else '-baseline')
                        b=result(area,plan,baseline,tokens)
                        if not b:
                            continue
                        ref=dict(nll=b['selection']['nll'],parent=b['parent'],coverage=b['coverage'],
                                 stream_rng=b['stream_rng'],selection_tokens=b['selection']['tokens'])
                    require(ref['parent']==cand['parent'] and ref['coverage']==cand['coverage']
                            and ref['stream_rng']==cand['stream_rng'] and ref['selection_tokens']==cand['selection']['tokens'],
                            'paired prefix, ordered documents, stream stop or validation exposure differs')
                    rate=(tokens-MI)/cand['elapsed_seconds']
                    pairs[f'{seed}/{tokens}']=dict(delta_nll=cand['selection']['nll']-ref['nll'],
                        small_nll=ref['nll'],switched_nll=cand['selection']['nll'],selection_tokens=ref['selection_tokens'],
                        elapsed_seconds=cand['elapsed_seconds'],wall_tokens_s=rate,remaining_from_switch_hours=11*MI/rate/3600,
                        parent=cand['parent'],ordered_training_blocks=cand['coverage'])
            final=[pairs.get(f'{s}/{2*MI}') for s in plan['seeds']]
            status='awaiting_pairs'
            if all(final):
                status=('quality_outside_margin' if any(v['delta_nll']>plan['nll_margin'] for v in final)
                        else 'quality_pass_speed_below_target' if any(v['remaining_from_switch_hours']>plan['wall_hours'] for v in final)
                        else 'passed')
            report[role+family]=dict(status=status,pairs=pairs)
    return report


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
    if c.get('prefix_case') and not (area/'out'/c['prefix_case']/'prefix.json').is_file():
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
    packed=comparisons(area,plan)
    if not state.get('full_family'):
        for fam in plan['full_priority']:
            if packed['m'+fam]['status']=='passed' and packed['c'+fam]['status'] in (
                    'passed','quality_pass_speed_below_target'):
                state['full_family']=fam
                write(path,state)
                break
    first=rq('devices')['cards']
    time.sleep(1.2)
    cards=rq('devices')['cards']
    occupied={j.get('physical_card') for j in jobs.values() if j.get('backend')=='npu' and j['state'] in LIVE}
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
            statuses[k]='completed'
            continue
        if k not in slots:
            if not eligible(k,c,area,state.get('full_family')):
                statuses[k]='conditional' if c.get('conditional_full') else 'awaiting_prefix'
                continue
            hbm,ram=resources(c,k)
            target=place(cards,first,occupied,hbm,c['ranks'])
            if not target:
                statuses[k]='awaiting_capacity'
                continue
            slots[k]=dict(cards=target,generation=1,created=time.time(),jobs={},hbm_mib=hbm,ram_mib=ram)
            write(path,state)
        rec=slots[k]
        gen=rec['generation']
        ks=[key_for(k,gen,i) for i in range(c['ranks'])]
        observed=[jobs.get(key) for key in ks]
        bad=[j for j in observed if j and j['state'] in ('failed','cancelled','blocked','unconfirmed')]
        overdue=any(j and j['state']=='running' for j in observed) and any(not j or j['state']=='queued' for j in observed) and time.time()-rec['created']>300
        if bad or overdue or rec.get('terminal'):
            for j in observed:
                if j and j['state'] in LIVE:
                    rq('cancel',j['id'])
            rec['terminal']=rec.get('terminal') or ('rank_failed' if bad else 'gang_admission_timeout')
            statuses[k]=rec['terminal']
            continue
        occupied.update(rec['cards'])
        for rank,(key,chip,j) in enumerate(zip(ks,rec['cards'],observed)):
            if j:
                rec['jobs'][str(rank)]=j['id']
                continue
            if str(rank) in rec['jobs']:
                raise ValueError('previously registered local runq job disappeared: '+key)
            remaining=int(plan['deadline']-time.time())
            require(remaining>0,'study deadline')
            args=['submit','--key',key,'--target','npu:'+str(chip),'--backend','npu','--threads','4',
                  '--ram-mib',rec['ram_mib'],'--hbm-mib',rec['hbm_mib'],'--priority',42000,
                  '--timeout',remaining,'--estimated-seconds',min(remaining,math.ceil((c['target']-c['start'])/35)+900),
                  '--metadata',json.dumps(dict(project='tide-learning-lab',study=plan['study'],case=k,rank=rank)),
                  '--','/bin/bash',str(area/'tide_segmented_local.sh'),str(area),binding,k,rank,gen,34000+index*64]
            reply=rq(*args)
            ident=reply.get('id') or reply.get('job',{}).get('id')
            require(type(ident) is int,'runq did not acknowledge rank: '+str(reply)[:240])
            rec['jobs'][str(rank)]=ident
            write(path,state)
        statuses[k]='running' if all(j and j['state']=='running' for j in observed) else 'dispatched'
    write(path,state)
    summary=dict(schema='tide-segmented-status/v1',at=time.time(),plan=binding,study=plan['study'],cases=statuses,
                 counts=dict(Counter(statuses.values())),comparisons=packed,full_family=state.get('full_family'),
                 submissions={k:v['jobs'] for k,v in slots.items()})
    write(area/'status.json',summary)
    return summary


def serve(area):
    plan=read(area/'plan.json')
    east=Store.named('east')
    state=read(area/'dispatch.json') if (area/'dispatch.json').is_file() else dict(plan=sha(area/'plan.json'),submissions={})
    remote=PREFIX_OBS+'/'+state['plan']
    for p in [area/'plan.json',area/'frozen/freeze.json',*(area/n for n in plan['inputs']),*(area/'frozen/tasks').glob('*.json')]:
        east.put_file(remote+'/'+str(p.relative_to(area)),p)
    archived=set()
    while time.time()<plan['deadline']:
        try:
            s=tick(area,plan,state)
            for file in (area/'out').glob('*/selection-*.json'):
                if file not in archived:
                    east.put_file(remote+'/'+str(file.relative_to(area)),file)
                    archived.add(file)
            for name in ('dispatch.json','status.json'):
                east.put_file(remote+'/'+name,area/name,overwrite=True)
            if all(v in ('completed','conditional','rank_failed','gang_admission_timeout') for v in s['cases'].values()):
                return
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            write(area/'controller-error.json',dict(at=time.time(),reason=str(exc)))
            print(type(exc).__name__,exc,flush=True)
        time.sleep(30)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--area',required=True,type=Path)
    args=cli.parse_args()
    area=args.area.resolve()
    with (area/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        serve(area)
