"""Compare the single full-length segmented fork with its accepted production B-formal seed."""
import argparse
import contextlib
import math
from pathlib import Path
import sys

from tide_cloud_allocation import Store, object_key
from tide_portable import Frozen, module_binding, read, require, sha, write
from tide_segmented_worker import block_chain, switch_tokens


def verify(area,control,plan,case_id,evidence,state):
    import numpy as np
    from tide_segmented_study import result
    case=plan['cases'][case_id]
    fam=plan['families'][case['family']]
    fp=fam['formal_sha256']
    t=read(evidence['task_path'])
    native=read(evidence['result_path'])
    receipt=read(evidence['receipt_path'])
    require(sha(evidence['task_path'])==fp and receipt['artifacts']['result.json']['sha256']==sha(evidence['result_path'])
            and native['status']=='completed' and native['id']==t['id'] and native['phase']==t['phase']=='b'
            and native['model_id']==t['model_id']==fam['model'] and t['seed']==int(case['task'].split('-s')[-1])
            and native['source_identity']==t['source_identity'], 'unbound original B-formal result')
    measured=result(area,plan,case_id,case['target'])
    require(measured is not None,'missing full-length rank endpoint')
    ev=native['validation_final']
    require(ev['status']=='completed' and ev['split']==measured['selection']['split']=='selection'
            and ev['state_policy']==measured['selection']['state_policy'] and ev['tokens']==measured['selection']['tokens']
            and math.isfinite(ev['nll']) and ev['nll']>=0
            and native['training']['tokens']==t['target_tokens']==case['target'], 'different validation window or exposure')
    frozen=Frozen(area/'frozen')
    trial_task,_=frozen.request(case['task'],plan['tasks'][case['task']])
    sys.path[:0]=[str(frozen.directory/'source'),str(frozen.directory/'foundation/src')]
    from pilotlab import data3, worker3 as w
    from pilotlab.worker import digest_tree
    require(w.contract(trial_task,'npu')==w.contract(t,'npu')
            and trial_task['source_identity']==t['source_identity'],'different frozen recipe or evaluation code')
    rank0=read(area/'out'/case_id/'resume.json')['ranks'][0]
    switched_cp=w._read_checkpoint(Path(rank0['path']),rank0['sha256'])
    boundary=switch_tokens(case['start'],t['batch_size'],case['batch'],t['sequence_length'],t['stream_chunks'])
    steps=boundary//(t['batch_size']*t['sequence_length'])+(case['target']-boundary)//(case['batch']*t['sequence_length'])
    require(switched_cp['task_id']==case['task'] and switched_cp['tokens']==case['target']
            and switched_cp['steps']==steps==measured['steps']
            and switched_cp['contract']==w.contract({**t,'batch_size':case['batch']},'npu')
            and switched_cp['source_identity']==t['source_identity']
            and switched_cp['initialization']['parameter_sha256']==native['initialization']['parameter_sha256'],
            'segmented optimizer endpoint differs')
    del switched_cp
    prefix_id=case['prefix_case']
    anchor=plan['cases'][prefix_id]['parent']
    require(any(c['fingerprint']==fp and (c['row'].get('resume') or {}).get('sha256')==anchor['sha256']
                for c in state['attempts'].values()),'formal trajectory has a different original checkpoint')
    prefix=read(area/'out'/prefix_id/'prefix.json')['checkpoint']
    require(prefix['sha256']==measured['parent'],'formal fork has a different prefix')
    cp=w._read_checkpoint(Path(prefix['path']),prefix['sha256'])
    w.validate_checkpoint(cp,t,'npu')
    require(cp['tokens']==case['start'] and cp['initialization']['parameter_sha256']==native['initialization']['parameter_sha256']
            and cp['initialization']['seed']==t['seed'],'formal prefix or initialization differs')
    rng=np.random.default_rng()
    rng.bit_generator.state=cp['stream']['rng']
    del cp
    with module_binding(data3,'Path',frozen.path):
        store=data3.DocumentStore3(frozen.directory/'data')
    chunk=t['sequence_length']*t['stream_chunks']
    chain='00'*32
    for _ in range((case['target']-case['start'])//(chunk*t['batch_size'])):
        blocks=store.sample_batch('train',t['batch_size'],chunk,rng)
        chain=block_chain(chain,blocks)
    require(chain==measured['coverage'] and digest_tree(rng.bit_generator.state)==measured['stream_rng'],
            'formal paired training documents differ')
    digest=native['checkpoint']['sha256']
    path=Path(evidence['checkpoint_path'])
    if not path.is_file():
        path=area/'objects'/(digest+'.pt')
        if not path.exists():
            Store.named('east').download(object_key(digest),path,sha256=digest)
    cp=w._read_checkpoint(path,digest)
    w.validate_checkpoint(cp,t,'npu')
    require(cp['tokens']==case['target'] and cp['task_id']==t['id']
            and digest_tree(cp['stream']['rng'])==measured['stream_rng']
            and np.array_equal(cp['stream']['block'],blocks),'accepted original ended at another data cursor')
    switched=measured['selection']['nll']
    return dict(state='paired',case=case_id,plan=sha(area/'plan.json'),production_fingerprint=fp,
        result_sha256=sha(evidence['result_path']),segmented_rank0_sha256=rank0['sha256'],
        seed=t['seed'],initial_parameters=native['initialization']['parameter_sha256'],
        parent=prefix['sha256'],ordered_train_blocks=chain,train_tokens=case['target'],selection_tokens=ev['tokens'],
        original_nll=ev['nll'],switched_nll=switched,delta_nll=switched-ev['nll'],
        quality_within_margin=switched-ev['nll']<=plan['nll_margin'],switch_to_endpoint_hours=measured['runq_wall_seconds']/3600)


def nearby_formals(state,paired,task,margin):
    low,high=sorted((paired['switched_nll'],paired['original_nll']))
    close=[]
    for entry in state['accepted'].values():
        other=Path(entry['task_path'])
        if '-b-' not in other.parent.name or entry['runq_status']!='completed':
            continue
        model=read(other)
        if model['phase']!='b' or model['model_id']==task['model_id'] or model['seed']!=task['seed']:
            continue
        r=read(entry['result_path'])
        v=r.get('validation_final',{})
        if r['status']=='completed' and v.get('split')=='selection' and v.get('tokens')==paired['selection_tokens'] and math.isfinite(v['nll']):
            if low-margin <= v['nll'] <= high+margin:
                close.append(dict(model=model['model_id'],nll=v['nll'],rank_crossed=low<=v['nll']<=high))
    return sorted(close,key=lambda r:r['nll'])


def status(area,control):
    plan=read(area/'plan.json')
    dispatch=read(area/'dispatch.json')
    family=dispatch.get('full_family')
    if not family:
        return dict(state='awaiting_two_seed_screen')
    case_id=next(k for k,c in plan['cases'].items() if c['family']==family and c['kind']=='full')
    if not all((area/'out'/case_id/f'done-{i}.json').is_file() for i in range(plan['cases'][case_id]['ranks'])):
        return dict(state='awaiting_full_fork',case=case_id)
    if not (area/'out'/case_id/'runq-timing.json').is_file():
        return dict(state='awaiting_runq_wall',case=case_id)
    state=read(control/'state.json')
    require(state['production_sha256']==plan['production_sha256'],'wrong production authority')
    e=state['accepted'].get(plan['families'][family]['formal_sha256'])
    if not e:
        return dict(state='awaiting_original_formal',case=case_id)
    old=area/'formal-comparison.json'
    paired=read(old) if old.is_file() else {}
    rank0=read(area/'out'/case_id/'resume.json')['ranks'][0]['sha256']
    if (paired.get('state')!='paired' or paired.get('plan')!=sha(area/'plan.json') or paired.get('case')!=case_id
            or paired.get('result_sha256')!=sha(e['result_path']) or paired.get('segmented_rank0_sha256')!=rank0):
        paired=verify(area,control,plan,case_id,e,state)
    paired['nearby_completed_formals']=nearby_formals(state,paired,read(e['task_path']),plan['nll_margin'])
    return paired


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--area',type=Path,required=True)
    cli.add_argument('--control',type=Path,required=True)
    args=cli.parse_args()
    write(args.area/'formal-comparison.json',status(args.area.resolve(),args.control.resolve()))
