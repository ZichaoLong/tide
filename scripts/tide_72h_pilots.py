"""Read the matched, finite local R3 timing and selection endpoints."""

import json
import math
from pathlib import Path
import subprocess

from tide_portable import read, require, sha


def rank_endpoint(out, label, seed, batch, cards, tokens, selection, parent):
    ranks=[]
    for rank, card in enumerate(cards):
        path=out/f'{label}-t{tokens}-rank{rank}.json'
        if not path.exists():
            return None
        r=read(path)
        ev=r['selection']
        require((r['rank'],r['world'],r['device'],r['global_batch'],r['local_batch'],r['seed'],r['tokens'],r['parent'])
                == (rank,len(cards),str(card),batch,batch//len(cards),seed,tokens,parent)
                and ev['split']=='selection' and ev['tokens']==selection and ev['status']=='completed'
                and math.isfinite(ev['nll']) and r['training_seconds']>0, 'unexpected rank endpoint')
        ranks.append(r)
    first=ranks[0]
    require(all(all(r[k]==first[k] for k in ('initial_parameters','final_parameters','train_window_multiset','schedule_tokens'))
                and abs(r['selection']['nll']-first['selection']['nll']) < 1e-5 for r in ranks),
            'ranks disagree at the selection endpoint')
    return dict(seed=seed,tokens=tokens,selection_tokens=selection,nll=first['selection']['nll'],
                initialization=first['initial_parameters'],train_window_multiset=first['train_window_multiset'],
                schedule_tokens=first['schedule_tokens'],parent=parent,
                training_tokens_s=tokens/max(r['training_seconds'] for r in ranks),
                elapsed_seconds=max(r['elapsed_seconds'] for r in ranks))


def paired(baseline,candidate):
    if not baseline or not candidate:
        return {'state':'awaiting_pair'}
    for k in ('parent','seed','tokens','selection_tokens','initialization','train_window_multiset','schedule_tokens'):
        if baseline[k]!=candidate[k]:
            return {'state':'incomparable','field':k}
    return dict(state='measured',delta_nll=candidate['nll']-baseline['nll'],
                baseline_nll=baseline['nll'],candidate_nll=candidate['nll'])


def quality_results(quality,previous):
    plan=read(quality/'plan.json')
    native=Path(plan['native'])
    study=read(native/'study.json')
    require(sha(native/'study.json')==plan['study_sha256'], 'wrong quality plan')
    parent=study['native'][f"screen-{plan['family']}-g2-s2026112021"]['parent']
    endpoints={}
    pairs={}
    for a in plan['arms']:
        b,n=a['batch'],len(a['cards'])
        for seed in a['seeds']:
            label=f"m{plan['family']}-g{b}-r{n}-s{seed}"
            for t in plan['endpoints']:
                row=rank_endpoint(quality/'out',label,seed,b,a['cards'],t,plan['eval_tokens'],parent)
                if row:
                    endpoints[f'{label}-t{t}']=row
    for seed in plan['seeds']:
        for t in plan['endpoints']:
            reference=f"m{plan['family']}-g{plan.get('original_batch',2)}-r1-s{seed}-t{t}"
            baseline=endpoints.get(reference) or previous.get(reference)
            for a in plan['arms']:
                if len(a['cards'])==1 or seed not in a['seeds']:
                    continue
                key=f"m{plan['family']}-g{a['batch']}-r{len(a['cards'])}-s{seed}-t{t}"
                pairs[key]=paired(baseline,endpoints.get(key))
    return endpoints,pairs


def observe(area):
    studies=[p for p in (area/'quality-v1',area/'quality-388',area/'quality-475-four') if (p/'plan.json').is_file()]
    endpoints,pairs={},{}
    for study_dir in studies:
        measurements, comparisons=quality_results(study_dir,endpoints)
        endpoints.update(measurements)
        pairs.update(comparisons)
    results={}
    extra=area/'native-pilots'
    if (extra/'plan.json').exists():
        for key, spec in read(extra/'plan.json')['cases'].items():
            out=extra/'outputs'/key
            if not (out/'project-verdict.json').exists():
                continue
            verdict=read(out/'project-verdict.json')
            require(verdict['fingerprint']==spec['fingerprint'], 'wrong native trial receipt')
            results[key]={'status':verdict['status']}
            if verdict['status']=='completed':
                r=read(out/'result.json')
                task=read(extra/'frozen/tasks'/(key+'.json'))
                ev=r['validation_final']
                require(r['task_sha256']==sha(extra/'frozen/tasks'/(key+'.json'))==spec['fingerprint']
                        and r['training']['tokens']==task['target_tokens'] and ev['tokens']==task['eval_tokens']
                        and ev['status']=='completed' and ev['split']=='selection' and math.isfinite(ev['nll'])
                        and r['health']['eligible'] and r['recovery']['checkpoint_load']['status']=='exact',
                        'incomplete native development endpoint')
                results[key].update(nll=ev['nll'],training=r['training'],elapsed_seconds=r['wall_seconds'],
                                    initialization=r['initialization']['parameter_sha256'],selection_tokens=ev['tokens'],
                                    parent=spec['parent'],seed=task['seed'])
    try:
        proc=subprocess.run(['runq','--json','status'],capture_output=True,check=True,text=True,timeout=5)
        jobs={j['id']:j['state'] for j in json.loads(proc.stdout)['jobs']}
        job_status={}
        for directory in [*studies,extra]:
            receipts=directory/'submissions.json'
            if receipts.exists():
                for key,r in read(receipts).items():
                    job_id=r.get('id') or json.loads(r['stdout'])['id']
                    job_status[key]={'id':job_id,'state':jobs.get(job_id,'unobserved')}
    except (OSError,ValueError,subprocess.SubprocessError):
        job_status={'observation':'unavailable'}
    return dict(local_queue=job_status, selection_endpoints=endpoints, comparisons=pairs, native_results=results)
