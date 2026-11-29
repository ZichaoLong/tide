"""Bounded data-parallel throughput measurements inside one exclusive small ModelArts job."""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from tide_portable import Frozen, module_binding, read, require, sha, write


def quality_run(args, task, store, model, wrapped, opt, stream, dev, rank, world, init, parent, started):
    from pilotlab import worker3
    from pilotlab.worker import digest_tree
    import torch

    quantum = args.batch * task['sequence_length']
    endpoints = args.endpoints
    require(endpoints and endpoints == sorted(set(endpoints)) and
            all(n > 0 and n % (quantum * task['stream_chunks']) == 0 for n in endpoints),
            'quality endpoints must complete whole stream blocks')
    require(args.eval_tokens > 0 and args.eval_tokens % task['sequence_length'] == 0,
            'selection exposure must complete whole sequences')
    local = args.batch // world
    rows = slice(rank * local, (rank+1) * local)
    train_seconds = 0.
    signature = 0
    state = None
    torch.npu.reset_peak_memory_stats(dev)
    for before in range(0, endpoints[-1], quantum):
        inputs, targets, reset = stream.next()
        # Different batches can present these windows in a different order.
        for x, y in zip(inputs.numpy(), targets.numpy()):
            signature += int.from_bytes(hashlib.sha256(x.tobytes()+y[-1:].tobytes()).digest(), 'big')
        began = time.monotonic()
        update = worker3.train_update(wrapped, opt, inputs[rows], targets[rows], None if reset else state, dev,
                                      task, before+quantum-local*task['sequence_length'])
        torch.npu.synchronize(dev)
        train_seconds += time.monotonic()-began
        state = update['state']
        tokens = before+quantum
        if before == 0 or tokens % max(quantum, 8192) == 0:
            write(args.out/f'{args.label}-progress-rank{rank}.json', dict(tokens=tokens, at=time.time(),
                  world=world, rank=rank, batch=args.batch, seed=task['seed'], train_seconds=train_seconds))
        if tokens in endpoints:
            # Fix evaluation batching as well as the held-out windows on every arm.
            selection = worker3.evaluate(model, store, {**task,'batch_size':2}, dev, time.time()+600,
                                         tokens=args.eval_tokens)
            require(selection['status']=='completed' and selection['tokens']==args.eval_tokens and
                    math.isfinite(selection['nll']), 'incomplete selection endpoint')
            write(args.out/f'{args.label}-t{tokens}-rank{rank}.json', dict(
                rank=rank, world=world, global_batch=args.batch, local_batch=local, seed=task['seed'],
                parent=parent, schedule_tokens=task['schedule_tokens'], tokens=tokens, selection=selection,
                initial_parameters=init, final_parameters=digest_tree(model.state_dict()),
                train_window_multiset=f'{signature % 2**256:064x}', training_seconds=train_seconds,
                elapsed_seconds=time.monotonic()-started, memory=worker3.device_memory(dev),
                device=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), runq=os.environ.get('RUNQ_JOB_ID')))


def rank_run(args):
    started = time.monotonic()
    frozen = Frozen(args.native/'frozen')
    sys.path[:0] = [str(frozen.directory/'source'), str(frozen.directory/'foundation/src')]
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from benchmark_tide_data_parallel import ParallelTide, compare_tensors
    from pilotlab import data3, worker3
    from pilotlab.models import detach_state
    from pilotlab.models3 import build_model
    from pilotlab.worker import StreamBatch, digest_tree

    plan = read(args.native/'study.json')
    key=f'screen-{args.family}-g2-s2026112021'
    task, _ = frozen.request(key,plan['native'][key]['sha256'])
    task = {**task,'batch_size':args.batch,'backward_range_retry':False}
    device_index = int(os.environ.get('LOCAL_RANK',0))
    rank = int(os.environ.get('RANK',device_index))
    world = int(os.environ.get('WORLD_SIZE',1))
    require(args.batch % world == 0 and (args.mode!='reference' or world==1), 'invalid row partition')
    if args.mode == 'quality':
        require(args.seed is not None, 'quality arms need an explicit paired seed')
        task = {**task,'seed':args.seed}
    dev = worker3.initialize('npu:'+str(device_index),task)
    if world > 1:
        rendezvous = ({'init_method':args.rendezvous.resolve().as_uri(), 'rank':rank, 'world_size':world}
                      if args.rendezvous else {})
        dist.init_process_group('hccl',timeout=timedelta(seconds=110),**rendezvous)
    try:
        with contextlib.ExitStack() as stack:
            for m in (worker3,data3):
                stack.enter_context(module_binding(m,'Path',frozen.path))
            worker3.validate_source_identity(task,frozen.directory/'data')
            store = data3.DocumentStore3(frozen.directory/'data')
            stream = StreamBatch(store,task)
            def owners():
                net = build_model(task['model'],store.vocab_size,task['init_recipe']).to(dev)
                return net, (ParallelTide(net,dev) if world>1 else net), worker3.optimizer_for(net,task)
            model, wrapped, opt = owners()
            init = digest_tree(model.state_dict())
            if args.mode=='quality':
                return quality_run(args,task,store,model,wrapped,opt,stream,dev,rank,world,init,
                                   plan['native'][key]['parent'],started)
            local = args.batch//world
            sl = slice(rank*local,(rank+1)*local)
            ref_path = args.out/f'reference-{args.family}-g{args.batch}.pt'
            compare = args.mode in ('reference','check')
            start_params = {n:p.detach().cpu().clone() for n,p in model.named_parameters()} if compare else {}
            logits = []
            hook = model.register_forward_hook(lambda m,a,o:logits.append(o.logits.detach().cpu())) if compare else None
            state = None
            receipts = []
            numerical = {}
            reload_exact = None
            torch.npu.reset_peak_memory_stats(dev)
            count = 2 if compare else 8
            for step in range(count):
                if step==3:
                    if world>1: dist.barrier()
                    torch.npu.synchronize(dev)
                    warm_end=time.monotonic()
                inputs,targets,reset=stream.next()
                total=targets.numel()
                x,y=inputs[sl],targets[sl]
                begin=time.monotonic()
                update=worker3.train_update(wrapped,opt,x,y,None if reset else state,dev,task,(step+1)*total-y.numel())
                torch.npu.synchronize(dev)
                state=detach_state(update['state'])
                receipts.append({'step':step+1,'local_tokens':y.numel(),'reset':reset,'loss':update['loss'],
                                 'gradient_norm':update['grad_norm'],'lr':update['lr'],'seconds':time.monotonic()-begin})
                if step==0 and compare:
                    hook.remove()
                    grads={n:p.grad.detach().cpu() for n,p in model.named_parameters() if p.grad is not None}
                    delta={n:p.detach().cpu()-start_params[n] for n,p in model.named_parameters()}
                    if args.mode=='reference':
                        with ref_path.open('xb') as f:
                            torch.save({'init':init,'inputs':inputs,'logits':logits[0],'gradients':grads,'update':delta},f)
                    else:
                        ref=torch.load(ref_path,weights_only=True,mmap=True)
                        require(ref['init']==init and torch.equal(ref['inputs'][sl],x), 'DDP reference seed or row differs')
                        for name,expected,observed in [('logits',{'row':ref['logits'][sl]},{'row':logits[0]}),
                                                       ('gradient',ref['gradients'],grads),('update',ref['update'],delta)]:
                            numerical[name]=compare_tensors(expected,observed)
                        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
                            path=Path(tmp)/'rank.pt'
                            payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'state':worker3.cpu_snapshot(state),
                                     'stream':stream.state_dict(),'rng':worker3.rng_state(dev)}
                            before=digest_tree(payload)
                            torch.save(payload,path)
                            del payload,wrapped,opt,model
                            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                            model,wrapped,opt=owners()
                            model.load_state_dict(checkpoint['model'])
                            opt.load_state_dict(checkpoint['optimizer'])
                            state=worker3.tree_map(checkpoint['state'],lambda v:v.to(dev))
                            stream=StreamBatch(store,task,checkpoint['stream'])
                            worker3.restore_rng(checkpoint['rng'],dev)
                            after=digest_tree({'model':model.state_dict(),'optimizer':opt.state_dict(),'state':state,
                                               'stream':stream.state_dict(),'rng':worker3.rng_state(dev)})
                            reload_exact=(after==before)
                            require(reload_exact,'rank-local checkpoint failed to restore')
                    del grads,delta,start_params
                    logits.clear()
            torch.npu.synchronize(dev)
            elapsed=time.monotonic()-warm_end if not compare else None
            param_digest=digest_tree(dict(model.named_parameters()))
            report={'rank':rank,'world':world,'mode':args.mode,'local_batch':local,'global_batch':args.batch,'accumulation':1,
                    'family':args.family,'steps':receipts,'initial_parameters':init,'final_parameters':param_digest,
                    'rank_checkpoint_reloaded':reload_exact,'numerical':numerical,'timed_seconds':elapsed,
                    'timed_training_tokens_global':(count-3)*args.batch*task['sequence_length'] if elapsed else None,
                    'memory':worker3.device_memory(dev),'source':plan['source'],'backend':'hccl' if world>1 else 'single',
                    'visible':os.getenv('ASCEND_RT_VISIBLE_DEVICES') or os.getenv('ASCEND_VISIBLE_DEVICES')}
            write(args.out/f'{args.label}-rank{rank}.json',report)
            if world>1: dist.barrier()
    finally:
        if dist.is_initialized(): dist.destroy_process_group()


def gang(args):
    job=os.environ['MAFLOW_RUN']
    require(job==args.job and read(args.native/'study.json')['source']==args.source, 'frozen job or source differs')
    study=args.native.parent.parent
    out=study/'gang-results'/job
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    report={'schema':'tide-batch-gang/v1','job':job,'source':args.source,'started':time.time(),'cases':{}}
    deadline=min(time.time()+args.seconds, float(os.getenv('TIDE_TRIAL_DEADLINE','inf')))
    def stage(family,mode,g,ranks):
        label=f'm{family}-{mode}-g{g}-r{ranks}'
        command=[sys.executable,'-B','-u']
        if ranks>1:
            command += ['-m','torch.distributed.run','--standalone','--nproc-per-node',str(ranks)]
        command += [str(Path(__file__).resolve()),'rank','--native',str(args.native),'--out',str(out),
                    '--label',label,'--family',str(family),'--mode',mode,'--batch',str(g)]
        entry={'argv':command,'started':time.time()}
        report['cases'][label]=entry
        write(out/'report.json',report)
        remaining=deadline-time.time()
        if remaining<35:
            entry['status']='budget_exhausted'
            return False
        try:
            with (out/(label+'.log')).open('ab') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(800,remaining))
            rows=[read(out/f'{label}-rank{r}.json') for r in range(ranks)]
            require(len({r['final_parameters'] for r in rows})==1,'rank parameters diverged')
            if mode=='check':
                require(all(r['rank_checkpoint_reloaded'] and
                            r['numerical']['logits']['max_abs']<=1e-3 and
                            r['numerical']['gradient']['relative_l2']<=1e-3 and
                            r['numerical']['update']['max_abs']<=1e-4 for r in rows),
                        'fixed-work distributed comparison outside declared tolerance')
            if mode=='measure':
                entry['global_training_tokens_per_second']=rows[0]['timed_training_tokens_global']/max(r['timed_seconds'] for r in rows)
            entry.update(status='completed',peak_reserved_by_rank=[r['memory']['npu_peak_reserved_bytes'] for r in rows])
            return True
        except (subprocess.SubprocessError,OSError,ValueError,KeyError) as exc:
            entry.update(status='failed',reason=str(exc)[-400:])
            return False
        finally:
            entry['finished']=time.time()
            write(out/'report.json',report)
    for family,reference,placements in [(475,4,[(2,16),(4,32)]),(484,2,[(2,256)]),(387,2,[(2,32)])]:
        if stage(family,'reference',reference,1):
            for ranks,global_batch in placements:
                if stage(family,'check',reference,ranks):
                    stage(family,'measure',global_batch,ranks)
    report['finished']=time.time()
    report['status']='completed' if all(x['status']=='completed' for x in report['cases'].values()) else 'partial'
    write(out/'report.json',report)
    obs=Path(os.environ['MAFLOW_OBS'])/'products/batch-trials/gang.json'
    obs.parent.mkdir(parents=True,exist_ok=True)
    obs.write_bytes((out/'report.json').read_bytes())
    require(sha(obs)==sha(out/'report.json'),'distributed pilot OBS readback failed')
    return int(report['status']!='completed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    gang_cli=sub.add_parser('gang')
    gang_cli.add_argument('--native',type=Path,required=True)
    gang_cli.add_argument('--job',required=True)
    gang_cli.add_argument('--source',required=True)
    gang_cli.add_argument('--seconds',type=int,default=4000)
    rank_cli=sub.add_parser('rank')
    rank_cli.add_argument('--native',type=Path,required=True)
    rank_cli.add_argument('--out',type=Path,required=True)
    rank_cli.add_argument('--label',required=True)
    rank_cli.add_argument('--family',type=int,required=True)
    rank_cli.add_argument('--mode',choices=('reference','check','measure','quality'),required=True)
    rank_cli.add_argument('--batch',type=int,required=True)
    rank_cli.add_argument('--seed',type=int)
    rank_cli.add_argument('--endpoints',type=int,nargs='+')
    rank_cli.add_argument('--eval-tokens',type=int,default=4096)
    rank_cli.add_argument('--rendezvous',type=Path)
    a=p.parse_args()
    raise SystemExit(gang(a) if a.action=='gang' else rank_run(a))
