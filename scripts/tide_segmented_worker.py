"""Run one rank of a checkpoint-fork experiment using the campaign's frozen trainer."""
import argparse
import contextlib
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback

from tide_portable import Frozen, module_binding, read, require, sha, write


def block_chain(previous, block):
    """Row order is invariant to grouping complete document streams into global batches."""
    chain = bytes.fromhex(previous)
    for row in block:
        chain = hashlib.sha256(chain + row.tobytes()).digest()
    return chain.hex()


def switch_tokens(tokens, small_batch, large_batch, length, chunks):
    quantum = math.lcm(small_batch, large_batch) * length * chunks
    return ((tokens + quantum - 1) // quantum) * quantum


def segmented_steps(task, case, tokens):
    small,large=task['batch_size'],case['batch']
    length=task['sequence_length']
    boundary=switch_tokens(case['start'],small,large,length,task['stream_chunks'])
    require(boundary<=tokens<=case['target'] and (tokens-boundary)%(large*length)==0,
            'segmented endpoint is not a completed optimizer step')
    return boundary//(small*length)+(tokens-boundary)//(large*length)


def wait_for_selection(out, plan, case, generation, tokens, rank, deadline):
    """Peers enter the collective only after rank zero has finished its independent evaluation."""
    marker=out/f'evaluated-g{generation}-t{tokens}.json'
    identity=dict(plan=plan,case=case,generation=generation,tokens=tokens)
    if rank==0:
        write(marker,identity)
    else:
        while not marker.is_file():
            require(time.time()<deadline and not (out/f'failure-g{generation}-r0.json').is_file(),
                    'selection leader failed or its allocation expired')
            time.sleep(.5)
        require(read(marker)==identity,'selection readiness belongs to another generation')


def run(args, area, plan, case, out, *, deadline=None):
    import torch
    import torch.distributed as dist
    from pilotlab import data3, worker3 as w
    from pilotlab.models3 import build_model
    from pilotlab.worker import StreamBatch, digest_tree
    from benchmark_tide_data_parallel import ParallelTide

    if deadline is None:
        deadline = plan['deadline']
    rank, world = args.rank, case['ranks']
    require(os.environ.get('RUNQ_DEVICE') == 'npu:0' and 0 <= rank < world, 'rank lacks an NPU allocation')
    key = case['task']
    task, _ = args.frozen.request(key, plan['tasks'][key])
    small, large, length, chunks = task['batch_size'], case['batch'], task['sequence_length'], task['stream_chunks']
    require(large % world == 0 and case['target'] <= task['schedule_tokens'], 'unsupported segmented batch or target')
    dev = w.initialize('npu:0', task)
    model_task = {**task, 'batch_size': large}
    if world > 1:
        # A rank-local backward retry cannot replay an HCCL collective on its peers.
        model_task['backward_range_retry'] = False
    account = getattr(args, 'account_claim', None)
    if account:
        from tide_portable import observed_runtime
        identity = task['source_identity']
        chip = int(os.environ['ASCEND_RT_VISIBLE_DEVICES'])
        require(account['host']==socket.gethostname() and account['job']=='tide-r3-local-npu'
                and account['plan']==args.digest and account['case']==args.case
                and account['until']==args.until and account['generation']==args.generation
                and account['boards'][rank]==chip and sha(__file__)==account['worker_sha256']
                and os.environ['RUNQ_JOB_ID'].isdigit(), 'local rank owner differs from submission')
        runtime = observed_runtime()
        require(runtime=={'python':identity['python_version'],**identity['runtime_packages']},
                'local rank runtime differs from the frozen source')
        w.validate_source_identity(task, args.frozen.directory/'data')
    elif 'cloud_runtime' in plan:
        from tide_portable import observed_runtime
        import runtime_migration3 as migration
        migration.active_allocation()
        runtime = observed_runtime()
        require(runtime == migration.TARGET == plan['cloud_runtime'], 'different cloud training runtime')
        identity = task['source_identity']
        declared = {**identity, 'python_version':runtime['python'],
                    'runtime_packages':{k:runtime[k] for k in identity['runtime_packages']}}
        w.validate_source_identity({**task, 'source_identity':declared}, args.frozen.directory/'data')
    else:
        w.validate_source_identity(task, args.frozen.directory/'data')
    store = data3.DocumentStore3(args.frozen.directory/'data')
    model = build_model(task['model'], store.vocab_size, task.get('init_recipe','default')).to(dev)
    opt = w.optimizer_for(model, task)
    parent = case.get('parent')
    if case.get('prefix_case'):
        shared_parent = read(area/'out'/case['prefix_case']/'prefix.json')
        require(shared_parent['plan'] == args.digest and shared_parent['tokens'] == case['start'],
                'control prefix has not been verified')
        parent = shared_parent['checkpoint']
    if world > 1:
        rendezvous = (out/('rendezvous-'+str(args.generation))).resolve().as_uri()
        dist.init_process_group('hccl', init_method=rendezvous, rank=rank, world_size=world,
                                timeout=timedelta(seconds=plan.get('collective_timeout_seconds',1320)))
    def barrier():
        if world > 1:
            dist.barrier()
    resume_file = out/'resume.json'
    checkpoints = out/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    init = {'status':'constructed_single_seed', 'parameter_sha256':digest_tree(model.state_dict()),
            'seed':task['seed'], 'recipe':task.get('init_recipe','default')}
    state, stream = None, StreamBatch(store, task)
    tokens = steps = 0
    prefix = switch_tokens(case['start'], small, large, length, chunks)
    prefix_steps = prefix // (small * length)
    chain = '00' * 32
    prior_wall = 0.
    resumed_sha = None
    if resume_file.exists():
        rec = read(resume_file)
        require(rec['plan'] == args.digest and rec['case'] == args.case and len(rec['ranks']) == world,
                'different segmented trajectory')
        part = rec['ranks'][rank]
        resumed_sha = part['sha256']
        cp = w._read_checkpoint(Path(part['path']), part['sha256'])
        tokens, steps = cp['tokens'], cp['steps']
        require(cp['contract'] == w.contract(model_task, str(dev)) and cp['source_identity'] == task['source_identity']
                and cp['task_id'] == key and tokens == rec['tokens'] and steps==segmented_steps(task,case,tokens),
                'segmented exposure or recipe differs')
        state, stream = w.restore_owners(cp, model, opt, store, model_task, dev)
        if account:
            require(part['coverage']==rec['coverage'] and part['tokens']==tokens and part['task_id']==key
                    and digest_tree(model.state_dict())==part['parameters'], 'local restored rank differs')
        init, chain, prior_wall = cp['initialization'], rec['coverage'], rec['elapsed_seconds']
        del cp
    else:
        if parent:
            ref = Path(parent['path'])
            if not ref.is_file() and not case.get('prefix_case'):
                ref=area/'objects'/(parent['sha256']+'.pt')
            if case.get('parent_backend')=='cpu':
                from probe_cpu_npu_handoff import restore_cpu_parent
                cp,_ = w.load_checkpoint(ref,task,'cpu',parent['sha256'])
                require(task['device']=='cpu' and cp['rng']['npu'] is None and
                        cp['state_sha256']==parent['state_sha256'], 'different CPU parent')
                state,stream,_,_ = restore_cpu_parent(cp,model,opt,store,task,dev)
            else:
                cp = w._read_checkpoint(ref, parent['sha256'])
                w.validate_checkpoint(cp, {**task,'target_tokens':task['schedule_tokens']}, dev)
                state, stream = w.restore_owners(cp, model, opt, store, task, dev)
            require(cp['task_id'] == parent['task_id'] and cp['tokens'] == case['start'],
                    'wrong small-batch prefix')
            init, steps, tokens = cp['initialization'], cp['steps'], cp['tokens']
            del cp
        # A live formal checkpoint may fall within a document. All ranks reproduce the
        # remaining native small-batch updates before they start partitioning rows.
        share_boundary = case.get('parent_backend')=='cpu' and world>1
        while tokens < prefix and (not share_boundary or rank==0):
            x,y,reset = stream.next()
            u = w.train_update(model,opt,x,y,None if reset else state,dev,task,tokens)
            state = u['state']
            tokens += y.numel()
            steps += 1
        if share_boundary:
            # All replicas start DDP with one measured small-batch trajectory,
            # including Adam moments and RNG, even when independent replays drift.
            file=checkpoints/'small-batch-boundary.pt'
            if rank==0:
                require(tokens==prefix and stream.cursor==length*chunks,'incomplete small-batch boundary')
                payload=w.checkpoint_payload(model,opt,state,stream,task,dev,tokens,steps,init)
                w.atomic_torch_save(file,payload)
                write(out/'small-batch-boundary.json',dict(plan=args.digest,parent=parent['sha256'],
                      tokens=tokens,steps=steps,sha256=sha(file),state_sha256=payload['state_sha256']))
                del payload
            barrier()
            ref=read(out/'small-batch-boundary.json')
            require(ref['plan']==args.digest and ref['parent']==parent['sha256'] and ref['tokens']==prefix,
                    'unrelated rank boundary')
            cp=w._read_checkpoint(file,ref['sha256'])
            w.validate_checkpoint(cp,task,dev)
            require(cp['state_sha256']==ref['state_sha256'] and cp['task_id']==key,'wrong replayed state')
            tokens,steps,init=cp['tokens'],cp['steps'],cp['initialization']
            state,stream=w.restore_owners(cp,model,opt,store,task,dev)
            del cp
        require(tokens == prefix and steps == prefix_steps and
                (not tokens or stream.cursor == length*chunks), 'switch would discard an unfinished document')
        stream = StreamBatch(store,model_task,{'rng':stream.state_dict()['rng'],'cursor':0,'block':None})
        state = None
    if case.get('parent_backend')=='cpu' and world>1:
        tag=dict(model=digest_tree(model.state_dict()),optimizer=digest_tree(opt.state_dict()),
                 rng=digest_tree(stream.state_dict()['rng']),tokens=tokens)
        write(out/f'boundary-r{rank}.json',tag)
        barrier()
        require(all(read(out/f'boundary-r{i}.json')==tag for i in range(world)), 'rank boundary states disagree')
    wrapped = ParallelTide(model,dev) if world>1 else model
    local_batch = large//world
    local_rows = slice(rank*local_batch,(rank+1)*local_batch)
    if case.get('parent_backend')=='cpu':
        w.synchronize(dev)
        barrier()
    started = time.monotonic()
    efs = bool(os.environ.get('TIDE_EFS_ALLOCATION'))
    timing = None
    clock_start = None
    if efs and case['kind']=='development':
        until = args.until or case['target']
        begin = until - 2**17
        site = migration.active_allocation()['site']
        previous = part.get('efs_timing',rec.get('efs_timing')) if resume_file.exists() else None
        elapsed = 0.
        if tokens>begin:
            require(previous and previous['site']==site and previous['begin']==begin and previous['end']==until and
                    previous['measured_to']==tokens, 'no same-site timing for resumed comparison window')
            elapsed = previous['seconds']
        timing = dict(site=site,begin=begin,end=until,seconds=elapsed,measured_to=max(begin,tokens))
        if begin<=tokens<until:clock_start=time.monotonic()
    def measured():
        if timing is None:return {}
        elapsed = timing['seconds'] + (time.monotonic()-clock_start if clock_start is not None else 0)
        return {'efs_timing':{**timing,'seconds':elapsed,'measured_to':max(timing['begin'],tokens)}}
    torch.npu.reset_peak_memory_stats(dev)
    basis = {'plan':args.digest,'case':args.case,'rank':rank,'world':world,'batch':large,'seed':task['seed'],
             'prefix_tokens':prefix,'prefix_steps':prefix_steps,'parent':parent['sha256'] if parent else None,
             'job':os.environ['RUNQ_JOB_ID'],'physical_device':os.environ['ASCEND_RT_VISIBLE_DEVICES']}
    if account:
        basis.update(allocation=account['job'],chip=chip,runtime=runtime,worker_sha256=account['worker_sha256'])
    elif 'cloud_runtime' in plan:
        basis.update(allocation=os.environ['MAFLOW_RUN'],chip=int(os.environ['RUNQ_PHYSICAL_CHIP']))
    last_saved = tokens
    start_tokens = tokens
    milestones = set(case['milestones'])
    limit = args.until or case['target']
    require(limit in milestones and tokens <= limit, 'unregistered training endpoint')
    def save():
        nonlocal last_saved
        payload = w.checkpoint_payload(model,opt,state,stream,model_task,dev,tokens,steps,init)
        dest = checkpoints/f'g{args.generation}-t{tokens}-r{rank}.pt'
        w.atomic_torch_save(dest,payload)
        part = dict(path=str(dest),sha256=sha(dest),task_id=key)
        decoded = w._read_checkpoint(dest,part['sha256'])
        require(decoded['state_sha256']==payload['state_sha256'], 'segmented save failed readback')
        del payload, decoded
        write(checkpoints/f'rank-{rank}.json', {**part,'tokens':tokens,'generation':args.generation,
                                                'parameters':digest_tree(model.state_dict()),'coverage':chain,**measured()})
        barrier()
        if rank == 0:
            parts = [read(checkpoints/f'rank-{i}.json') for i in range(world)]
            require(all(p['tokens']==tokens and p['generation']==args.generation and p['coverage']==chain
                        and p['parameters']==parts[0]['parameters'] for p in parts),'rank endpoint disagreement')
            previous = read(resume_file) if resume_file.exists() else None
            previous_file = out/'resume-previous.json'
            if efs:
                old = read(previous_file)['ranks'] if previous_file.exists() else []
                if previous:write(previous_file,previous)
            else:
                old = previous['ranks'] if previous else []
            write(resume_file, dict(plan=args.digest,case=args.case,tokens=tokens,ranks=parts,coverage=chain,
                                    elapsed_seconds=prior_wall+time.monotonic()-started,**measured()))
            if case['kind']=='prefix' and tokens==case['target']:
                write(out/'prefix.json',dict(plan=args.digest,tokens=tokens,checkpoint=part))
            for old_part, new_part in zip(old,parts):
                prev = Path(old_part['path'])
                if prev.parent == checkpoints and prev != Path(new_part['path']):
                    prev.unlink(missing_ok=True)
        barrier()
        last_saved = tokens
    def progress():
        write(out/f'progress-{rank}.json',{**basis,'at':time.time(),'tokens':tokens,'steps':steps,'coverage':chain,
                                           'elapsed_seconds':prior_wall+time.monotonic()-started})
    progress()
    try:
        if efs and tokens==limit:
            # The prior owner may die between publishing the rank set and its last done receipt.
            count=case.get('milestone_eval_tokens') or case['eval_tokens']
            if rank==0:
                ev=w.evaluate(model,store,task,dev,deadline,tokens=count)
                require(ev['status']=='completed' and ev['tokens']==count, 'incomplete resumed endpoint evaluation')
                write(out/f'selection-{tokens}.json',{**basis,'tokens':tokens,'steps':steps,'coverage':chain,
                      'stream_rng':digest_tree(stream.state_dict()['rng']),'selection':ev,
                      'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time()})
            if world>1:wait_for_selection(out,args.digest,args.case,args.generation,tokens,rank,deadline)
            barrier()
            save()
        while tokens < limit:
            if time.time() >= deadline:
                raise TimeoutError('segmented study deadline')
            if timing and tokens==timing['begin'] and clock_start is None:
                w.synchronize(dev)
                clock_start=time.monotonic()
            x,y,reset = stream.next()
            if reset:
                chain = block_chain(chain,stream.block)
            measure_fork = case.get('parent_backend')=='cpu' and tokens+large*length in milestones
            u = w.train_update(wrapped,opt,x[local_rows],y[local_rows],None if reset else state,dev,model_task,
                               tokens + (large-local_batch)*length,sample=measure_fork)
            w.synchronize(dev)
            state = u['state']
            tokens += large*length
            steps += 1
            if timing and tokens==timing['end'] and clock_start is not None:
                timing['seconds']+=time.monotonic()-clock_start
                clock_start=None
            require(math.isfinite(u['loss']) and math.isfinite(u['grad_norm']), 'nonfinite optimizer update')
            if account and tokens==start_tokens+large*length:
                write(out/f'first-g{args.generation}-r{rank}.json', {**basis,'steps':steps,'tokens':tokens,
                      'from_tokens':start_tokens,'resume_sha256':resumed_sha,
                      'loss':u['loss'],'grad_norm':u['grad_norm'],'coverage':chain})
            if steps<=prefix_steps+2 or steps%8==0:
                progress()
            if tokens in milestones:
                if case.get('parent_backend')=='cpu':
                    from pilotlab.gate3 import last_activity
                    write(out/f'training-{rank}.json',{**basis,'tokens':tokens,'steps':steps,'at':time.time(),
                          'timed_seconds':time.monotonic()-started,'coverage':chain,
                          'activity':last_activity({'work':[{'work':u['work']}]}),
                          'stream_rng':digest_tree(stream.state_dict()['rng']),'memory':w.device_memory(dev)})
                require(stream.cursor==length*chunks,'evaluation point splits a document block')
                count = case.get('milestone_eval_tokens') or (case['eval_tokens'] if tokens==case['target'] and case['kind']!='short' else 4096)
                if rank == 0:
                    evaluation = w.evaluate(model,store,task,dev,deadline,tokens=count)
                    require(evaluation['status']=='completed' and evaluation['tokens']==count
                            and math.isfinite(evaluation['nll']), 'selection endpoint incomplete')
                    write(out/f'selection-{tokens}.json',{**basis,'tokens':tokens,'steps':steps,'coverage':chain,
                          'stream_rng':digest_tree(stream.state_dict()['rng']),'selection':evaluation,
                          'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time()})
                if world>1 and ('cloud_runtime' in plan or case.get('parent_backend')=='cpu'):
                    wait_for_selection(out,args.digest,args.case,args.generation,tokens,rank,deadline)
                barrier()
            if stream.cursor==chunks*length and (tokens-last_saved>=131072 or tokens==limit):
                save()
        barrier()
        progress()
        name = f'done-{rank}.json' if limit == case['target'] else f'done-{limit}-{rank}.json'
        write(out/name,{**basis,'tokens':tokens,'steps':steps,'memory':w.device_memory(dev),
                                      'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time(),**measured()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(*, deadline=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('area',type=Path)
    p.add_argument('digest')
    p.add_argument('case')
    p.add_argument('rank',type=int)
    p.add_argument('generation',type=int)
    p.add_argument('--until', type=int)
    p.add_argument('--account-claim', type=Path)
    args=p.parse_args()
    area=args.area.resolve()
    require(sha(area/'plan.json')==args.digest,'segmented plan digest differs')
    plan=read(area/'plan.json')
    if args.account_claim:
        owner=args.account_claim.resolve(strict=True)
        require(owner.parent==area/'claims','local claim belongs to another model')
        args.account_claim=read(owner)
    out=area/'out'/args.case
    out.mkdir(parents=True,exist_ok=True)
    limit = args.until or plan['cases'][args.case]['target']
    done = out/(f'done-{args.rank}.json' if limit==plan['cases'][args.case]['target'] else f'done-{limit}-{args.rank}.json')
    if done.exists():
        require(read(done)['plan']==args.digest and read(done)['tokens']==limit,'different completed plan')
        return
    try:
        require(sha(area/'frozen/freeze.json')==plan['freeze_sha256'],'frozen source catalog changed')
        args.frozen=Frozen(area/'frozen')
        sys.path[:0]=[str(args.frozen.directory/'source'),str(args.frozen.directory/'foundation/src')]
        from pilotlab import worker3,data3
        with contextlib.ExitStack() as stack:
            for m in (worker3,data3):
                stack.enter_context(module_binding(m,'Path',args.frozen.path))
            run(args,area,plan,plan['cases'][args.case],out,deadline=deadline)
    except Exception:
        write(out/f'failure-g{args.generation}-r{args.rank}.json',dict(at=time.time(),trace=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
