"""Run one rank of a checkpoint-fork experiment using the campaign's frozen trainer."""
import argparse
import contextlib
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback

from tide_portable import Frozen, module_binding, read, require, sha, write as write_local
from tide_worker_profile import admit_restore, cpu_time, observed_usage, resolve


def write(path, value):
    if os.environ.get("TIDE_SITE_STATE"):
        from site_metrics import write as publish
        publish(path, value)
    else:
        write_local(path, value)


def selection_receipt(source, identity, count, expected_sha):
    if not source or not expected_sha:
        return None
    path = Path(source).parents[2] / "native" / f"selection-{identity['tokens']}.json"
    try:
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != expected_sha:
            return None
        stored = json.loads(encoded)
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(stored, dict) or any(stored.get(k) != v for k, v in identity.items()):
        return None
    value = stored.get("selection")
    if (isinstance(value, dict) and value.get("split") == "selection" and value.get("status") == "completed"
            and value.get("tokens") == count and type(value.get("nll")) in (float, int)
            and math.isfinite(value["nll"])):
        return value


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


def check_engineering_state(payload, window, execution_plan, *, resume):
    marker=payload.get('engineering_plan')
    if marker is not None:
        require(resume and window is not None and window.mode=='probe' and marker==execution_plan,
                'engineering state belongs only to its own interrupted probe')
    elif resume and window is not None and window.mode=='probe':
        raise ValueError('an interrupted probe must resume its own engineering checkpoint')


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


def run(args, area, plan, case, out, *, deadline=None, window=None):
    import torch
    import torch.distributed as dist
    from pilotlab import data3, worker3 as w
    from pilotlab.models3 import build_model
    from pilotlab.worker import StreamBatch, digest_tree
    from benchmark_tide_data_parallel import ParallelTide

    if deadline is None:
        deadline = plan.get('deadline', math.inf) if os.environ.get('TIDE_SITE_STATE') else plan['deadline']
    rank, world = args.rank, case['ranks']
    require(0 <= rank < world, 'rank outside declared world')
    key = case['task']
    original_task, _ = args.frozen.request(key, plan['tasks'][key])
    account = getattr(args, 'account_claim', None)
    task, dev, profile, allocation, chip = resolve(
        area, original_task, world=world, frozen=args.frozen, account=account, cloud='cloud_runtime' in plan,
        cloud_runtime=plan.get('cloud_runtime'))
    if window and dev.type=='npu':
        torch.npu.reset_peak_memory_stats(dev)
    require(dev.type != 'cpu' or case['kind'] in ('prefix','formal'),
            'paired development timing must execute on target NPU')
    binding = sha(area/'spec.json') if os.environ.get('TIDE_R3_SITE') else None
    small, large, length, chunks = task['batch_size'], case['batch'], task['sequence_length'], task['stream_chunks']
    require(large % world == 0 and case['target'] <= task['schedule_tokens'], 'unsupported segmented batch or target')
    model_task = {**task, 'batch_size': large}
    if world > 1:
        # A rank-local backward retry cannot replay an HCCL collective on its peers.
        model_task['backward_range_retry'] = False
    if account:
        require(account['host']==socket.gethostname() and account['job']=='tide-r3-local-npu'
                and account['plan']==args.digest and account['case']==args.case
                and account['until']==args.until and account['generation']==args.generation
                and account['boards'][rank]==chip and sha(__file__)==account['worker_sha256']
                and os.environ['RUNQ_JOB_ID'].isdigit(), 'local rank owner differs from submission')
    store = data3.DocumentStore3(args.frozen.directory/'data')
    model = build_model(task['model'], store.vocab_size, task.get('init_recipe','default')).to(dev)
    opt = w.optimizer_for(model, task)
    parent = case.get('parent')
    if case.get('prefix_case'):
        parent_dir = area/'out'/case['prefix_case']
        if os.environ.get("TIDE_SITE_STATE"):
            from runqlib.work_ledger import Journal
            parent_task=os.environ.get("TIDE_SITE_PREFIX_TASK",case['prefix_case'])
            journal=Journal.for_rank(os.environ["RUNQ_WORKLOAD"],parent_task)
            accepted=journal.get(parent_task)
            require(accepted["state"]=="accepted","prefix task has not been accepted")
            parent_dir=journal.attempt(accepted)/"native"
        shared_parent = read(parent_dir/'prefix.json')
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
    if os.environ.get("TIDE_SITE_STATE"):
        from site_metrics import native_directory
        native_directory(checkpoints)
    else:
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
    site_training = None
    if os.environ.get("TIDE_SITE_RESULT"):
        from site_metrics import Training
        site_training = Training(case["target"])
    if resume_file.exists():
        rec = read(resume_file)
        require(rec['plan'] == args.digest and rec['case'] == args.case and len(rec['ranks']) == world,
                'different segmented trajectory')
        part = rec['ranks'][rank]
        resumed_sha = part['sha256']
        cp = w._read_checkpoint(Path(part['path']), part['sha256'])
        check_engineering_state(cp,window,args.digest,resume=True)
        if 'state_sha256' in part:
            require(part['state_sha256']==cp['state_sha256'],'resume state differs from its rank receipt')
        tokens, steps = cp['tokens'], cp['steps']
        admit_restore(cp, {**original_task, 'batch_size':large}, w, profile, binding=binding)
        require(cp.get('execution_profile') == part.get('execution_profile'), 'resume producer differs from rank record')
        require(cp['task_id'] == key and tokens == rec['tokens'] and steps==segmented_steps(task,case,tokens),
                'segmented exposure or recipe differs')
        state, stream = w.restore_owners(cp, model, opt, store, model_task, dev)
        if account or os.environ.get('TIDE_R3_SITE'):
            require(part['coverage']==rec['coverage'] and part['tokens']==tokens and part['task_id']==key
                    and digest_tree(model.state_dict())==part['parameters'], 'local restored rank differs')
        init, chain, prior_wall = cp['initialization'], rec['coverage'], rec['elapsed_seconds']
        del cp
    else:
        if parent:
            ref = Path(parent['path'])
            if not ref.is_file() and not case.get('prefix_case'):
                ref=area/'objects'/(parent['sha256']+'.pt')
            cp = w._read_checkpoint(ref, parent['sha256'])
            check_engineering_state(cp,window,args.digest,resume=False)
            if 'state_sha256' in parent:
                require(parent['state_sha256']==cp['state_sha256'],'development parent state differs')
            source, producing_backend = admit_restore(
                cp, original_task, w, profile, legacy_backend=case.get('parent_backend', 'npu'),
                allow_cpu_parent=case.get('parent_backend')=='cpu' and original_task.get('device')=='cpu',
                binding=binding, next_batch=large)
            w.validate_checkpoint(cp, {**source, 'target_tokens':task['schedule_tokens']}, producing_backend)
            if producing_backend == 'cpu' and dev.type == 'npu':
                from probe_cpu_npu_handoff import restore_cpu_parent
                require(cp['rng']['npu'] is None and cp['state_sha256']==parent['state_sha256'],
                        'different CPU parent')
                state,stream,_,_=restore_cpu_parent(cp,model,opt,store,task,dev)
            else:
                state,stream=w.restore_owners(cp,model,opt,store,task,dev)
            require(cp['task_id'] == parent['task_id'] and cp['tokens'] == case['start'],
                    'wrong small-batch prefix')
            init, steps, tokens = cp['initialization'], cp['steps'], cp['tokens']
            del cp
            if site_training:
                site_training.imported_prefix(steps, tokens)
        # A live formal checkpoint may fall within a document. All ranks reproduce the
        # remaining native small-batch updates before they start partitioning rows.
        share_boundary = case.get('parent_backend')=='cpu' and world>1
        while tokens < prefix and (not share_boundary or rank==0):
            step_start = time.monotonic() if site_training else None
            x,y,reset = stream.next()
            u = w.train_update(model,opt,x,y,None if reset else state,dev,task,tokens)
            state = u['state']
            tokens += y.numel()
            steps += 1
            if site_training and rank == 0:
                site_training.record_prefix(step=steps, end_token=tokens, tokens=y.numel(), nll=u["loss"],
                    batch=small, seconds=time.monotonic()-step_start, replicas=1 if share_boundary else world,
                    context="small-batch prefix")
        if share_boundary:
            # All replicas start DDP with one measured small-batch trajectory,
            # including Adam moments and RNG, even when independent replays drift.
            file=checkpoints/'small-batch-boundary.pt'
            if rank==0:
                require(tokens==prefix and stream.cursor==length*chunks,'incomplete small-batch boundary')
                payload=w.checkpoint_payload(model,opt,state,stream,task,dev,tokens,steps,init)
                w.atomic_torch_save(file,payload)
                if site_training:
                    from site_metrics import share_native
                    share_native(file)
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
    cpu_start = cpu_time()
    efs = bool(os.environ.get('TIDE_EFS_ALLOCATION'))
    timing = None
    clock_start = None
    if window:
        window.begin(task,dev,rank,world,tokens,part if resume_file.exists() else None)
    if efs and case['kind']=='development' and not window:
        until = args.until or case['target']
        begin = until - 2**17
        site = profile['site']
        previous = part.get('efs_timing',rec.get('efs_timing')) if resume_file.exists() else None
        elapsed = 0.
        if tokens>begin:
            require(previous and previous['site']==site and previous['begin']==begin and previous['end']==until and
                    previous['measured_to']==tokens, 'no same-site timing for resumed comparison window')
            elapsed = previous['seconds']
        timing = dict(site=site,begin=begin,end=until,seconds=elapsed,measured_to=max(begin,tokens))
        if begin<=tokens<until:clock_start=time.monotonic()
    def measured():
        if window:return window.measured(tokens,w)
        if timing is None:return {}
        elapsed = timing['seconds'] + (time.monotonic()-clock_start if clock_start is not None else 0)
        return {'efs_timing':{**timing,'seconds':elapsed,'measured_to':max(timing['begin'],tokens)}}
    target_hbm = os.environ.get('TIDE_R3_TARGET_HBM') == '1'
    if dev.type == 'npu' and not window and not target_hbm:
        torch.npu.reset_peak_memory_stats(dev)
    basis = {'plan':args.digest,'case':args.case,'rank':rank,'world':world,'batch':large,'seed':task['seed'],
             'prefix_tokens':prefix,'prefix_steps':prefix_steps,'parent':parent['sha256'] if parent else None,
             'job':os.environ['RUNQ_JOB_ID'], 'physical_device':chip, 'allocation':allocation,
             'chip':chip, 'runtime':profile['runtime'], 'execution_profile':profile}
    if account:
        basis.update(worker_sha256=account['worker_sha256'])
    if window:
        basis['generation']=args.generation
    last_saved = tokens
    start_tokens = tokens
    milestones = set(case['milestones'])
    limit = args.until or case['target']
    require(limit in milestones and tokens <= limit, 'unregistered training endpoint')
    yield_file = (Path(os.environ["RUNQ_YIELD_REQUEST"])
                  if site_training and world == 1 and os.environ.get("TIDE_SITE_ALLOW_YIELD") == "1"
                  else None)
    def save(*, yield_requested=False):
        nonlocal last_saved
        payload = w.checkpoint_payload(model,opt,state,stream,model_task,dev,tokens,steps,init)
        payload['execution_profile'] = profile
        payload['predecessor_sha256'] = resumed_sha or basis['parent']
        if window and window.mode=='probe':
            payload['engineering_plan'] = args.digest
        dest = checkpoints/f'g{args.generation}-t{tokens}-r{rank}.pt'
        w.atomic_torch_save(dest,payload)
        if site_training:
            from site_metrics import share_native
            share_native(dest)
        part = dict(path=str(dest),sha256=sha(dest),task_id=key,execution_profile=profile)
        if window:part['state_sha256']=payload['state_sha256']
        decoded = w._read_checkpoint(dest,part['sha256'])
        state_digest = decoded['state_sha256']
        require(state_digest==payload['state_sha256'], 'segmented save failed readback')
        del payload, decoded
        write(checkpoints/f'rank-{rank}.json', {**part,'tokens':tokens,'generation':args.generation,
                                                'state_sha256':state_digest,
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
                write(out/'prefix.json',dict(plan=args.digest,tokens=tokens,checkpoint=parts[0]))
            for old_part, new_part in zip(old,parts):
                prev = Path(old_part['path'])
                if prev.parent == checkpoints and prev != Path(new_part['path']):
                    prev.unlink(missing_ok=True)
        barrier()
        yielded = False
        if site_training:
            from site_metrics import publish_native
            site_training.save(steps)
            yielded = publish_native(resume_file, dest, steps, rank, yield_requested=yield_requested)
            barrier()
        last_saved = tokens
        return yielded
    def progress():
        write(out/f'progress-{rank}.json',{**basis,'at':time.time(),'tokens':tokens,'steps':steps,'coverage':chain,
                                           'elapsed_seconds':prior_wall+time.monotonic()-started,
                                           **observed_usage(started,cpu_start)})
        if window and rank==0:window.progress(tokens,steps,limit)
    def restore_prefix_receipt():
        if rank == 0 and case['kind']=='prefix' and tokens==case['target']:
            write(out/'prefix.json',dict(plan=args.digest,tokens=tokens,checkpoint=rec['ranks'][0]))

    def window_selection(count, source=None):
        # A long rank-zero evaluation must not spend any peer's HCCL timeout.
        marker=out/f'window-eval-g{args.generation}-t{tokens}.json'
        if rank==0:
            try:
                if window.stopping():w.STOP=True
                identity=dict(plan=args.digest,case=args.case,tokens=tokens,steps=steps,coverage=chain,
                              stream_rng=digest_tree(stream.state_dict()['rng']))
                ev=selection_receipt(source,identity,count,rec.get("selection_sha256") if source else None)
                if ev is None:
                    ev=w.evaluate(model,store,task,dev,window.deadline,tokens=count)
                if ev['status']=='completed':
                    require(ev['split']=='selection' and ev['tokens']==count and math.isfinite(ev['nll']),
                            'local development selection is incomplete')
                    if site_training: site_training.evaluated(steps,count,ev['nll'])
                    write(out/f'selection-{tokens}.json',{**basis,**identity,'selection':ev,
                          'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time()})
                write(marker,{'status':ev['status']})
            except Exception:
                write(marker,{'status':'failed'})
                raise
        else:
            while not marker.is_file():
                if time.time()>window.deadline+60:
                    window.pause(tokens,steps)
                time.sleep(.2)
        status=read(marker)['status']
        require(status!='failed','selection leader failed')
        if status!='completed':window.pause(tokens,steps)
    progress()
    try:
        if window and tokens==limit:
            # A previously stopped group can finish evaluation under this generation.
            source = None
            if site_training and resumed_sha:
                restore_prefix_receipt()
                source = os.environ.get("RUNQ_RESUME_MANIFEST")
            else:
                save()
            if window.selection:window_selection(window.selection, source)
        elif (efs or site_training) and tokens==limit:
            # The prior owner may die between publishing the rank set and its last done receipt.
            count=case.get('milestone_eval_tokens') or (case['eval_tokens'] if tokens==case['target'] and case['kind']!='short' else 4096)
            if rank==0:
                identity=dict(plan=args.digest,case=args.case,tokens=tokens,steps=steps,coverage=chain,
                              stream_rng=digest_tree(stream.state_dict()['rng']))
                source=os.environ.get("RUNQ_RESUME_MANIFEST") if site_training else None
                ev=selection_receipt(source,identity,count,rec.get("selection_sha256") if source else None)
                if ev is None:
                    ev=w.evaluate(model,store,task,dev,deadline,tokens=count)
                require(ev['status']=='completed' and ev['split']=='selection' and ev['tokens']==count
                        and math.isfinite(ev['nll']), 'incomplete resumed endpoint evaluation')
                if site_training: site_training.evaluated(steps,count,ev['nll'])
                write(out/f'selection-{tokens}.json',{**basis,**identity,'selection':ev,
                      'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time()})
            if world>1:wait_for_selection(out,args.digest,args.case,args.generation,tokens,rank,deadline)
            barrier()
            if site_training and resumed_sha:
                # The verified, pinned complete group already owns the endpoint bytes.
                restore_prefix_receipt()
            else:
                save()
        while tokens < limit:
            if window and (tokens==start_tokens or stream.cursor==chunks*length):
                if window.any_rank(window.stopping()):
                    if tokens!=last_saved:save()
                    window.pause(tokens,steps)
            elif not window and time.time() >= deadline:
                raise TimeoutError('segmented study deadline')
            if timing and tokens==timing['begin'] and clock_start is None:
                w.synchronize(dev)
                clock_start=time.monotonic()
            step_start=time.monotonic() if window or site_training else None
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
            if window:window.add_step(step_start)
            if site_training:
                site_training.record(step=steps,end_token=tokens,tokens=local_batch*length,nll=u["loss"],
                                     batch=large,seconds=time.monotonic()-step_start,context=chain[:12])
            if timing and tokens==timing['end'] and clock_start is not None:
                timing['seconds']+=time.monotonic()-clock_start
                clock_start=None
            require(math.isfinite(u['loss']) and math.isfinite(u['grad_norm']), 'nonfinite optimizer update')
            if (account or plan.get('k1_trial') and efs) and tokens==start_tokens+large*length:
                write(out/f'first-g{args.generation}-r{rank}.json', {**basis,'steps':steps,'tokens':tokens,
                      'from_tokens':start_tokens,'resume_sha256':resumed_sha,
                      **({'generation':args.generation} if plan.get('k1_trial') else {}),
                      'loss':u['loss'],'grad_norm':u['grad_norm'],'coverage':chain})
            if steps<=prefix_steps+2 or steps%8==0:
                progress()
            if window and tokens==limit:
                # All ranks publish the complete state before a possibly long evaluation.
                save()
                if window.selection:window_selection(window.selection)
            elif tokens in milestones and not window:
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
                    require(evaluation['status']=='completed' and evaluation['split']=='selection' and evaluation['tokens']==count
                            and math.isfinite(evaluation['nll']), 'selection endpoint incomplete')
                    if site_training: site_training.evaluated(steps,count,evaluation['nll'])
                    write(out/f'selection-{tokens}.json',{**basis,'tokens':tokens,'steps':steps,'coverage':chain,
                          'stream_rng':digest_tree(stream.state_dict()['rng']),'selection':evaluation,
                          'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time()})
                if world>1 and (site_training or 'cloud_runtime' in plan or case.get('parent_backend')=='cpu'):
                    wait_for_selection(out,args.digest,args.case,args.generation,tokens,rank,deadline)
                barrier()
            interval=window.save_interval if window else 131072
            if yield_file and tokens < limit and yield_file.is_file():
                if save(yield_requested=True):
                    return
                # This generation's immutable recall was withdrawn before the save completed.
                yield_file = None
            elif stream.cursor==chunks*length and (tokens-last_saved>=interval or tokens==limit and last_saved!=limit):
                save()
        barrier()
        progress()
        if site_training:
            site_training.save()
            if rank == 0:
                selected = out/f'selection-{tokens}.json'
                write(Path(os.environ["TIDE_SITE_RESULT"]),dict(tokens=tokens,steps=steps,
                      selection=read(selected)["selection"] if selected.is_file() else None))
        name = f'done-{rank}.json' if limit == case['target'] else f'done-{limit}-{rank}.json'
        write(out/name,{**basis,'tokens':tokens,'steps':steps,'memory':w.device_memory(dev),
                                      **({'executed_train_tokens': tokens - start_tokens} if target_hbm else {}),
                                      'elapsed_seconds':prior_wall+time.monotonic()-started,'at':time.time(),
                                      **observed_usage(started,cpu_start),**measured()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(*, deadline=None, window=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('area',type=Path)
    p.add_argument('digest')
    p.add_argument('case')
    p.add_argument('rank',type=int,nargs='?',default=os.environ.get('RUNQ_RANK'))
    p.add_argument('generation',type=int,nargs='?',default=os.environ.get('RUNQ_GENERATION'))
    p.add_argument('--until', type=int)
    p.add_argument('--account-claim', type=Path)
    args=p.parse_args()
    if args.rank is None or args.generation is None:
        p.error("需要 rank 和 generation，或使用 runq 站点入口")
    site = bool(os.environ.get("TIDE_SITE_STATE"))
    if site and (int(os.environ["RUNQ_RANK"]), int(os.environ["RUNQ_GENERATION"])) != (args.rank,args.generation):
        raise ValueError("rank or generation differs from runq claim")
    area = ((Path(os.environ["TIDE_SITE_INPUTS"]) / args.area) if site else args.area).resolve()
    require(sha(area/'plan.json')==args.digest,'segmented plan digest differs')
    plan=read(area/'plan.json')
    if args.account_claim:
        owner=args.account_claim.resolve(strict=True)
        require(owner.parent==area/'claims','local claim belongs to another model')
        args.account_claim=read(owner)
    out=(Path(os.environ["RUNQ_ATTEMPT_DIR"])/"native") if site else area/'out'/args.case
    if site:
        from site_metrics import native_directory, restore_native
        native_directory(out)
        restore_native(out, args.digest, args.case)
    else:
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
            case=plan['cases'][args.case]
            if window:case=window.case(case)
            run(args,area,plan,case,out,deadline=deadline,window=window)
    except Exception:
        if window and window.paused:return
        write(out/f'failure-g{args.generation}-r{args.rank}.json',dict(at=time.time(),trace=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
