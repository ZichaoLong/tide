"""Run a measured CPU checkpoint fork with the frozen R3 training implementation."""
import argparse
import contextlib
import fcntl
import math
import os
from pathlib import Path
import sys
import time
import traceback

from tide_portable import Frozen, module_binding, observed_runtime, read, require, sha, write
from tide_segmented_worker import block_chain, switch_tokens


def run(args, plan, frozen, out):
    import torch
    from pilotlab import data3, worker3 as w
    from pilotlab.gate3 import last_activity
    from pilotlab.models3 import build_model
    from probe_cpu_npu_handoff import restore_cpu_parent

    task, _ = frozen.request(plan['task'], plan['fingerprint'])
    device = os.environ['RUNQ_DEVICE']
    require(device in ('npu:0', 'cpu') and (device != 'cpu' or args.batch == task['batch_size']),
            'unexpected fork placement')
    runtime = observed_runtime()
    original = task['source_identity']
    local_trial = plan.get('site') == 'local-npu-comparison'
    if local_trial:
        require(device == 'npu:0' and not os.getenv('MAFLOW_RUN') and args.until == 'short',
                'local comparison requires a local NPU short run')
    if device == 'npu:0' and not local_trial:
        import runtime_migration3 as migration
        image = read(Path(os.environ['MAFLOW_OBS'])/'inputs/runtime-allocation.json')
        migration.valid_allocation(image.get('manifest', image), os.environ['MAFLOW_RUN'])
        require(runtime == migration.TARGET, 'unexpected NPU runtime')
    else:
        require(runtime == {'python':original['python_version'], **original['runtime_packages']}, 'unexpected source runtime')
    identity = {**original, 'python_version':runtime['python'], 'runtime_packages':{k:runtime[k] for k in original['runtime_packages']}}
    w.validate_source_identity({**task, 'source_identity':identity}, frozen.directory/'data')
    parent = plan['parent']
    dev = w.initialize(device, task)
    store = data3.DocumentStore3(frozen.directory/'data')
    model = build_model(task['model'], store.vocab_size, init_recipe=task['init_recipe']).to(dev)
    opt = w.optimizer_for(model, task)
    small, length, chunks = task['batch_size'], task['sequence_length'], task['stream_chunks']
    boundary = switch_tokens(parent['tokens'], small, max(plan['batches']), length, chunks)
    short = boundary + plan['timed_updates']*small*length
    target = short if args.until == 'short' else task['target_tokens']
    tag = dict(plan=args.binding, seed=task['seed'], batch=args.batch, backend=device, parent=parent['sha256'])
    fork_task = {**task, 'batch_size':args.batch, 'id':task['id']+'-fork-'+device.split(':')[0]+'-b'+str(args.batch)}
    record = {**tag, 'runq':int(os.environ['RUNQ_JOB_ID']), 'site':plan['site'] if local_trial else os.getenv('MAFLOW_RUN','tide-r3-local-cpu'),
              'chip':os.getenv('RUNQ_PHYSICAL_CHIP') or os.getenv('ASCEND_RT_VISIBLE_DEVICES'), 'board':os.getenv('RUNQ_PHYSICAL_DEVICE'),
              'runtime':runtime, 'boundary':boundary, 'started':time.time(), 'target':target}
    if args.until == 'full':
        screen = read(out/'short.json')
        require(all(screen[k] == v for k,v in tag.items()), 'unrelated screen endpoint')
    resume = out/'working.json'
    if resume.exists():
        saved = read(resume)
        require(all(saved[k] == v for k,v in tag.items()), 'unrelated fork checkpoint')
        cp = w._read_checkpoint(Path(saved['checkpoint']['path']), saved['checkpoint']['sha256'])
        tokens, steps = cp['tokens'], cp['steps']
        require(cp['contract']==w.contract(fork_task,device) and cp['source_identity']==original and
                cp['task_id']==fork_task['id'] and tokens==saved['tokens'] and boundary <= tokens <= target and
                steps==boundary//(small*length)+(tokens-boundary)//(args.batch*length), 'fork state mismatch')
        state,stream = w.restore_owners(cp, model, opt, store, fork_task, dev)
        chain,initial = saved['coverage'],cp['initialization']
        record['restore'] = saved['checkpoint']['sha256']
    else:
        cp, loaded = w.load_checkpoint(args.parent,task,'cpu',parent['sha256'])
        require(loaded['sha256']==parent['sha256'] and cp['task_id']==task['id'] and cp['rng']['npu'] is None and
                all(cp[k]==parent[k] for k in ('steps','tokens','state_sha256')), 'wrong native CPU parent')
        state, stream, rng, exact = restore_cpu_parent(cp, model, opt, store, task, dev)
        tokens,steps,initial = cp['tokens'],cp['steps'],cp['initialization']
        record.update(portable_fields=exact, destination_rng_seed=task['seed'] if dev.type=='npu' else None,
                      destination_rng_sha256=w.digest_tree(rng['npu']))
        chain = '00'*32
        while tokens < boundary:
            x,y,reset = stream.next()
            u = w.train_update(model,opt,x,y,None if reset else state,dev,task,tokens)
            state = u['state']
            tokens += y.numel()
            steps += 1
        require(tokens==boundary and stream.cursor==length*chunks, 'batch change splits an active document')
        if args.batch != small:
            stream=w.StreamBatch(store,fork_task,{'rng':stream.state_dict()['rng'],'cursor':0,'block':None})
            state=None
    del cp
    w.synchronize(dev)
    start_tokens=tokens
    started=last_save=time.monotonic()
    step_rows=[]
    require(tokens<target or resume.is_file(), 'missing endpoint checkpoint')

    def save():
        payload=w.checkpoint_payload(model,opt,state,stream,fork_task,dev,tokens,steps,initial)
        cp_ref=w.save_checkpoint(out,payload)
        write(resume,{**tag,'tokens':tokens,'steps':steps,'coverage':chain,'checkpoint':cp_ref,
                      'activity':activity, 'timing':timing})

    activity=saved.get('activity') if resume.is_file() else None
    timing=saved.get('timing') if resume.is_file() else None
    while tokens < target:
        require(time.time()<plan['deadline'], 'study deadline')
        x,y,reset=stream.next()
        if reset:
            chain=block_chain(chain,stream.block)
        sample=tokens+y.numel()==target
        u=w.train_update(model,opt,x,y,None if reset else state,dev,fork_task,tokens,sample=sample)
        w.synchronize(dev)
        require(math.isfinite(u['loss']) and math.isfinite(u['grad_norm']), 'nonfinite update')
        state=u['state']
        steps+=1
        tokens+=y.numel()
        if args.until=='short':
            step_rows.append(dict(step=steps,tokens=tokens,input_sha256=w.digest_tree((x,y)),reset=reset,
                                  loss=u['loss'],grad_norm=u['grad_norm'],lr=u['lr']))
        seconds=time.monotonic()-started
        timing=dict(from_tokens=start_tokens,to_tokens=tokens,seconds=seconds,rate=(tokens-start_tokens)/seconds)
        if sample:
            activity=last_activity({'work':[{'work':u['work']}]})
        if steps%8==0 or sample:
            write(out/'progress.json',{**record,'at':time.time(),'tokens':tokens,'steps':steps,'timing':timing})
        if sample:
            write(out/(args.until+'-training.json'),{**record,'timing':timing,'updates':step_rows,'activity':activity,
                  'coverage':chain,'stream_rng':w.digest_tree(stream.state_dict()['rng']),'memory':w.device_memory(dev)})
        if sample or (args.until=='full' and time.monotonic()-last_save>=180):
            save()
            last_save=time.monotonic()
    training=read(out/(args.until+'-training.json'))
    require(training['plan']==args.binding and training['timing']['to_tokens']==target, 'training endpoint differs')
    evaluation=w.evaluate(model,store,task,dev,plan['deadline'],tokens=task['eval_tokens'])
    require(evaluation['status']=='completed' and evaluation['split']=='selection' and
            evaluation['tokens']==task['eval_tokens'] and math.isfinite(evaluation['nll']), 'incomplete selection')
    write(out/(args.until+'.json'),{**training,'selection':evaluation,'memory':w.device_memory(dev),
          'checkpoint':read(resume)['checkpoint'],'finished':time.time()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path)
    p.add_argument('binding')
    p.add_argument('frozen',type=Path)
    p.add_argument('parent',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('batch',type=int)
    p.add_argument('until',choices=('short','full'))
    args=p.parse_args()
    plan=read(args.plan)
    require(sha(args.plan)==args.binding and args.batch in plan['batches'] and
            all(sha(Path(__file__).parent/n)==h for n,h in plan['code'].items()),'fork inputs changed')
    out=args.out
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/(args.until+'.json')).is_file():
            end=read(out/(args.until+'.json'))
            require(end['plan']==args.binding and end['batch']==args.batch and end['backend']==os.environ['RUNQ_DEVICE'],
                    'unrelated result in output')
            return
        try:
            frozen=Frozen(args.frozen)
            sys.path[:0]=[str(frozen.directory/'source'),str(frozen.directory/'foundation/src')]
            from pilotlab import worker3,data3
            with contextlib.ExitStack() as stack:
                for module in (worker3,data3):
                    stack.enter_context(module_binding(module,'Path',frozen.path))
                run(args,plan,frozen,out)
        except Exception:
            write(out/('failure-'+args.until+'-'+os.environ['RUNQ_JOB_ID']+'.json'),
                  {'plan':args.binding,'at':time.time(),'trace':traceback.format_exc()})
            raise


if __name__=='__main__':
    main()
