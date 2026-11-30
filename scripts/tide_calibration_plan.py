"""Bind R3 segmented calibration to the audited model, seed, exposure and source."""
import hashlib
import json
import math
from pathlib import Path
from tide_portable import read, require, sha

MI = 2**20
SCREEN = MI + MI//8
FOLLOW = 2*MI
FORMAL = 12*MI
SEEDS = (2026112001, 2026112002, 2026112011)
M388 = 'multiscale_timed-d256-k-mixed9-fa94f99487'
M475 = 'multiscale_timed-d256-x-mixed9-c39d1fad91'
FILES = ('tide_segmented_worker.py','tide_portable.py','benchmark_tide_data_parallel.py',
         'runtime_migration3.py','tide_calibration_node.py','tide_cloud_blobs.py','tide_cloud_relay.py')


def raw(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',',':'), allow_nan=False)+'\n').encode()


def digest(value):
    return hashlib.sha256(raw(value)).hexdigest()


def variants(mid, task, peak):
    small = task['batch_size']
    if mid == M475:
        return [(16,2),(32,4)]
    if mid == M388:
        return [(4,2),(16,4)]
    family = task['model']['family']
    if family != 'tide':
        return [(min(256,small*2),1),(min(256,max(32,small*4)),1)]
    if 'timed' in mid:
        return [(2*small,2),(min(128,8*small),4)]
    return [(max(4,2*small),1),(min(128, max(16,small*4)),2 if peak>10*1024 else 1)]


def request_mib(peak, small, batch, world):
    # RSS is requested separately. Use the single-rank, small-batch observation for warm-start owners.
    return min(60*1024,max(10*1024,math.ceil(max(peak,4096)*max(1,batch/world/small)*1.25+2048)))


def catalog(control):
    root=control/'campaign/campaign'
    inp=read(root/'original-inputs.json')
    selected={}
    for g in inp['groups'].values():
        selected.update(read(g['selected']['path']))
    selected.update(read(root/'selected.json'))
    review=read(inp['review']['path'])
    old=read(review['original_inputs']['r07_selected']['path'])
    selected.update({mid:old[mid] for mid,r in review['subjects'].items() if r['mode']=='carry_recipe'})
    forecast=read(control/'completion-plan.json')
    hours={r['model']:r.get('hours') for r in forecast['tasks'] if r['phase']=='b'}
    return root, selected, hours


def bind_model(control, root, mid, choice, state, bundle, runtime, formal_ok=True):
    from pilotlab.gate3 import manifest_digest, read_evidence
    gate=root/'model-admissions'/mid/'formal.json'
    if formal_ok:
        g=read(gate)
        require(g['status']=='passed' and sha(g['report_path'])==g['report_sha256'] and
                sha(g['manifest_path'])==g['manifest_sha256'], 'formal audit changed')
        task_id,=g['allowed_task_ids']
        file=root/'tasks'/task_id/'task.json'
        task=read(file)
        require(sha(file)==g['task_sha256'][task_id] and task['seed']==SEEDS[2] and task['target_tokens']==FORMAL and
                read(g['manifest_path'])['selection_sha256']==manifest_digest(choice),'formal binding changed')
        proof=sha(gate)
        audited={r['task_sha256']:r['result_sha256'] for r in read(g['report_path'])['evidence']}
    else:
        file=Path((choice.get('calibration_recipe') or choice['confirmation'][0])['task_path'])
        task=read(file)
        proof=manifest_digest(choice)
    base=manifest_digest(task['source_identity'])
    base_file=control/'payload/bases'/base/'base.json'
    require(base_file.is_file() and read(base_file)['identity']==base,'frozen base unavailable')
    original=task['batch_size']
    parents={}; peak=0
    early='calibration_recipe' in choice
    for e in choice['anchors'] if early else choice['selection_a2']:
        a,out,measured=read_evidence(e);cp=out['checkpoint']
        require((not formal_ok or audited.get(measured['task_sha256'])==measured['result_sha256']) and out['id']==a['id'] and
                out['status']=='completed' and out['model_id']==mid and cp['tokens']==(MI//4 if early else MI),'unbound development endpoint')
        peak=max(peak, math.ceil(out.get('device_memory',{}).get('npu_peak_reserved_bytes',0)/2**20))
        if (a['source_identity']==task['source_identity'] and a['device'].startswith('npu') and a['batch_size']==original
                and a['lr']==task['lr'] and a['seed'] in SEEDS[:2]):
            present=any((d/(cp['sha256']+'.json')).exists() for d in
                        (control/'regional-objects',control.parent/'storage/receipts/east',control/'east-objects'))
            if present:
                parents[a['seed']]=dict(sha256=cp['sha256'],task_id=a['id'],tokens=cp['tokens'],size=cp['size_bytes'],
                                        path='objects/'+cp['sha256']+'.pt',result_sha256=measured['result_sha256'])
    if formal_ok and task['device'].startswith('npu'):
        for claim in state['attempts'].values():
            if claim['fingerprint']!=g['task_sha256'][task_id]: continue
            cp=claim['row'].get('resume') or {}; tokens=cp.get('steps',0)*original*task['sequence_length']
            if parents.get(SEEDS[2],{}).get('tokens',0)<tokens<=MI and cp.get('size'):
                parents[SEEDS[2]]=dict(sha256=cp['sha256'],task_id=task_id,tokens=tokens,size=cp['size'],
                                       path='objects/'+cp['sha256']+'.pt')
    candidates=list(dict.fromkeys(variants(mid,task,peak)))
    candidates=[v for v in candidates if v[0]>original]
    cases={};tasks={};stem=hashlib.sha256(mid.encode()).hexdigest()[:12]
    def add(name,kind,start,target,batch,ranks,seed,**extra):
        milestones=[target] if kind!='development' else [SCREEN,FOLLOW]
        hbm=request_mib(peak,original,batch,ranks)
        cases[name]=dict(kind=kind,start=start,target=target,batch=batch,ranks=ranks,task=f'm{stem}-s{seed}',
                         eval_tokens=16384,milestone_eval_tokens=16384,milestones=milestones,hbm_mib=hbm,
                         ram_mib=max(16384,min(65536,2*hbm)),threads=4,**extra)
    for i,seed in enumerate(SEEDS):
        key=f'm{stem}-s{seed}'
        tasks[key]={**task,'id':key,'seed':seed,'phase':'development' if i<2 else 'segmented_formal',
                    'device':'npu:0','allow_confirmation':False}
        parent=parents.get(seed)
        if not parent or parent['tokens']<MI:
            name=f's{i}-prefix'
            add(name,'prefix',(parent or {}).get('tokens',0),MI,original,1,seed,**({'parent':parent} if parent else {}))
            origin={'prefix_case':name}
        else:
            origin={'parent':parent}
        for batch,ranks in [(original,1),*candidates]:
            name=f's{i}-g{batch}r{ranks}'
            add(name,'development' if i<2 else 'formal',MI,FOLLOW if i<2 else FORMAL,batch,ranks,seed,**origin)
    return dict(schema='tide-cloud-segmented-model/v1',model=mid,source=base,source_manifest=sha(base_file),
                production_sha256=state['production_sha256'],formal_sha256=sha(file) if formal_ok else None,
                audit_sha256=proof,original_batch=original,bundle=bundle,cloud_runtime=runtime,
                deadline=read(control/'payload/production.json')['deadline_unix'],collective_timeout_seconds=240,
                tasks=tasks,cases=cases,model_family=task['model']['family'],seed_order=list(SEEDS),
                candidates=candidates,parents={str(k):v for k,v in parents.items()})


def pairs(plan, endpoints, limit, seed):
    small=plan['original_batch']; key=f's{seed}-g{small}r1'
    def row(k): return endpoints.get(f'{k}@{limit}')
    ref=row(key)
    if not ref: return []
    values=[]
    for b,w in plan['candidates']:
        k=f's{seed}-g{b}r{w}'; v=row(k)
        if not v: continue
        require(all(ref[n]==v[n] for n in ('seed','model','parent','coverage','stream_rng','tokens','selection_tokens','plan')),
                'paired calibration exposures or source differ')
        values.append(dict(batch=b,ranks=w,seed=v['seed'],baseline_nll=ref['nll'],candidate_nll=v['nll'],
                           delta_nll=v['nll']-ref['nll'],baseline_rate=ref['rate'],candidate_rate=v['rate'],
                           chip_hours=v['chip_hours'],hbm_mib=v['peak_mib'],tokens=limit))
    return values


def freeze_rule(plan, endpoints, limit, excluded=()):
    # Both development seeds are paired. A positive shift can qualify inside this model's observed seed spread.
    a,b=(pairs(plan,endpoints,limit,i) for i in (0,1))
    choices=[]
    for x in a:
        if (x['batch'],x['ranks']) in excluded:continue
        y=next((p for p in b if (p['batch'],p['ranks'])==(x['batch'],x['ranks'])),None)
        if not y: continue
        spread=abs(x['baseline_nll']-y['baseline_nll'])
        if max(x['delta_nll'],y['delta_nll'])<=spread and all(p['candidate_rate']>p['baseline_rate'] for p in (x,y)):
            choices.append((min(x['candidate_rate'],y['candidate_rate']),x,y))
    if not choices: return None
    rate,x,y=max(choices,key=lambda v:(v[0],-v[1]['ranks']))
    return dict(batch=x['batch'],ranks=x['ranks'],pairs=[x,y],basis='paired_seed_spread_and_faster_on_both',
                projected_suffix_hours=11*MI/rate/3600,calibration_endpoint=limit)
