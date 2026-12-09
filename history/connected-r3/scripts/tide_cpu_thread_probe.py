"""Compare native and thread-bounded Guiyang CPU updates and their checkpoint selection NLL."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


def weight_distance(reference, observed):
    import torch
    assert reference.keys()==observed.keys()
    square_diff=square_ref=max_abs=0.
    for name,source in reference.items():
        other=observed[name]
        assert source.dtype==other.dtype and source.shape==other.shape
        delta=other.double()-source.double()
        if delta.numel():
            square_diff+=torch.sum(delta.square()).item()
            square_ref+=torch.sum(source.double().square()).item()
            max_abs=max(max_abs,delta.abs().max().item())
    return dict(relative_l2=math.sqrt(square_diff/max(square_ref,1e-300)),max_absolute=max_abs)


def quality_limits():
    return dict(selection_tokens=16384,absolute_nll=0.001,weight_relative_l2=1e-5,weight_max_absolute=1e-4,
                update_loss=1e-5,update_grad_norm=1e-5,minimum_speedup=1.5)


def run(plan_file,arm):
    plan=json.loads(plan_file.read_bytes())
    root=Path(os.environ['MAFLOW_SHARED'])/'tide-r3'
    assert os.environ['MAFLOW_RUN']==plan['job'] and os.environ['RUNQ_DEVICE']=='cpu'
    home=plan_file.parent
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==plan['probe_sha256']
    sys.path.insert(0,plan['native_code'])
    from tide_portable import Frozen,module_binding,read,write
    frozen=Frozen(root/'attempts'/plan['attempt']/'frozen')
    t,_=frozen.request(plan['task'],plan['fingerprint'])
    assert t['device']=='cpu' and t['phase']=='b' and not t.get('resume_checkpoint')
    sys.path[:0]=[str(frozen.directory/'source'),str(frozen.directory/'foundation/src')]
    from pilotlab import data3,worker3 as w
    from pilotlab.models3 import build_model
    from pilotlab.worker import StreamBatch,digest_tree
    with contextlib.ExitStack() as binding:
        for module in (data3,w):
            binding.enter_context(module_binding(module,'Path',frozen.path))
        dev=w.initialize('cpu',t)
        dataset=data3.DocumentStore3(frozen.directory/'data')
        model=build_model(t['model'],dataset.vocab_size,t['init_recipe']).to(dev)
        opt=w.optimizer_for(model,t)
        stream=StreamBatch(dataset,t)
        record=dict(arm=arm,case=plan['fingerprint'],attempt=plan['attempt'],job=plan['job'],queue=os.environ['RUNQ_JOB_ID'],
                    seed=t['seed'],initial_parameters=digest_tree(model.state_dict()),steps=[],state='running',
                    env={k:os.environ.get(k) for k in plan['variables']})
        out=home/(arm+'.json')
        write(out,record)
        state=None
        tokens=0
        native=plan.get('native_endpoint')
        for i in range(native['steps'] if native else 3):
            start=time.monotonic()
            x,y,reset=stream.next()
            v=w.train_update(model,opt,x,y,None if reset else state,dev,t,tokens,
                             sample=native['sampling'][i] if native else i==0)
            w.synchronize(dev)
            elapsed=time.monotonic()-start
            tokens+=y.numel()
            state=v['state']
            assert math.isfinite(v['loss']) and math.isfinite(v['grad_norm'])
            record['steps'].append(dict(step=i+1,tokens=tokens,loss=v['loss'],grad_norm=v['grad_norm'],seconds=elapsed,
                                        threads=len(list(Path('/proc/self/task').iterdir()))))
            write(out,record)
        if native:
            # Compare in-memory owners with the complete state of the actual production checkpoint.
            out_root=root/'attempts'/plan['attempt']/'output'
            cp=read(out_root/'result.json')['checkpoint']
            assert Path(cp['path']).parent==out_root/'checkpoints' and cp['sha256']==native['checkpoint_sha256']
            original=w._read_checkpoint(Path(cp['path']),native['checkpoint_sha256'])
            current=w.checkpoint_payload(model,opt,state,stream,t,dev,tokens,i+1,{})
            record['original_components']={k:digest_tree(v) for k,v in w._state(original).items()}
            record['components']={k:digest_tree(v) for k,v in w._state(current).items()}
            record['original_state_sha256']=original['state_sha256']
            record['state_sha256']=current['state_sha256']
            if 'quality_limits' in plan:
                limit=plan['quality_limits']
                assert limit==quality_limits()
                distance=weight_distance(original['model'],current['model'])
                selection={}
                for label,weights in [('bounded',current['model']),('inherited',original['model'])]:
                    model.load_state_dict(weights,strict=True)
                    selection[label]=w.evaluate(model,dataset,t,dev,time.time()+300,tokens=limit['selection_tokens'])
                record.update(selection=selection,weight_distance=distance,quality_limits=limit)
        record.update(state='completed',at=time.time(),final_parameters=record['components']['model'] if native else digest_tree(model.state_dict()))
        write(out,record)


def paths(endpoint,quality):
    return 'cpu-thread'+('-quality' if quality else '-endpoint' if endpoint else '')


def stage(control,key,endpoint=False,quality=False):
    import shlex,subprocess
    from tide_cloud_submit import pinned_ssh,remote_call
    from tide_portable import read,write,require,sha
    saved=control/(paths(endpoint,quality)+'-probe.json')
    if saved.is_file():
        prior=read(saved)
        require(prior['plan']['attempt']==key,'another thread probe already owns this record')
        return prior
    claim=read(control/'state.json')['attempts'][key]
    n=read(control/'status.json')['nodes'][claim['job']]
    require(n['ready'] and claim['row']['phase']=='b' and claim['backend']=='cpu' and not claim['row'].get('resume'),
            'need original CPU formal trajectory')
    require(remote_call(n,[],probe=True)=={'ready':True},'project queue not ready')
    body=Path(__file__).read_text()
    plan=dict(job=claim['job'],allocation=n['id'],fingerprint=claim['fingerprint'],task=claim['task'],attempt=key,
              threads=claim['row']['threads'],ram_mib=max(12288,claim['row']['ram_mib']),
              probe_sha256=hashlib.sha256(body.encode()).hexdigest(),variables=['OMP_NUM_THREADS','MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS','TORCH_DEVICE_BACKEND_AUTOLOAD'])
    if endpoint:
        folder=control/'attempts'/key
        rec=read(folder/'receipt.json')
        result=read(folder/'result.json')
        steps=[json.loads(line) for line in (folder/'steps.jsonl').read_bytes().splitlines()]
        require(all(sha(folder/name)==rec['artifacts'][name]['sha256'] for name in ('result.json','steps.jsonl')) and
                rec['fingerprint']==claim['fingerprint']==result['task_sha256'] and
                result['training']['from_steps']==0 and 3<=len(steps)==result['checkpoint']['steps']<=32,
                'need a verified short native endpoint')
        plan['native_endpoint']=dict(steps=len(steps),sampling=[s['sampled_diagnostics'] for s in steps],
            checkpoint_sha256=result['checkpoint']['sha256'],state_sha256=result['checkpoint']['state_sha256'],
            result_sha256=sha(folder/'result.json'),log_sha256=sha(folder/'steps.jsonl'))
        if quality:
            plan['quality_limits']=quality_limits()
    cmd="""import sys,os,json,pathlib,hashlib,subprocess
p,src=json.load(sys.stdin)
assert os.environ['MAFLOW_RUN']==p['job'] and os.environ['MAFLOW_WORKER']=='worker-0'
prod=pathlib.Path(os.environ['MAFLOW_WORK'])/'payload'
assert (prod/'production.json').is_file()
p['native_code']=str(prod)
shared=pathlib.Path(os.environ['MAFLOW_SHARED'])/'tide-r3'
folder=shared/'cpu-thread-probes'/p['probe_sha256']/p['fingerprint']
if 'native_endpoint' in p:folder=folder/('quality' if 'quality_limits' in p else 'endpoint')
folder.mkdir(parents=True,exist_ok=True)
for name,bytes_ in [('probe.py',src.encode()),('plan.json',json.dumps(p,sort_keys=True).encode())]:
 target=folder/name
 if not target.exists():target.write_bytes(bytes_)
 assert target.read_bytes()==bytes_
out={}
for arm in (('bounded',) if 'native_endpoint' in p else ('bounded','inherited')):
 opts=[]
 if arm=='bounded':
  for k,v in zip(p['variables'],[str(p['threads']),str(p['threads']),'1','0']):opts+=['--env',k+'='+v]
 key='tide-cpu-probe-'+p['probe_sha256'][:12]+'-'+p['fingerprint'][:16]+'-'+arm
 if 'native_endpoint' in p:key+=('-quality' if 'quality_limits' in p else '-endpoint')
 argv=[os.environ['MAFLOW_RUNQ'],'--json','cluster','submit','--shared',str(shared/'runq'),'--worker','0','--key',key,'--target','cpu','--backend','cpu','--threads',str(p['threads']),'--ram-mib',str(p['ram_mib']),'--estimated-seconds','600','--timeout','900','--cwd',str(folder),*opts,'--',sys.executable,'-B','-u',str(folder/'probe.py'),'--run',str(folder/'plan.json'),'--arm',arm]
 out[arm]=json.loads(subprocess.check_output(argv,timeout=25))['key']
print(json.dumps(dict(keys=out,path=str(folder),plan=p)))
"""
    r=subprocess.run([*pinned_ssh(n),shlex.join(['python3','-I','-B','-c',cmd])],capture_output=True,text=True,
                     input=json.dumps([plan,body]),timeout=70)
    require(r.returncode==0,r.stderr[-1400:])
    rec=json.loads(r.stdout)
    write(saved,rec)
    return rec


def paired_result(arms):
    from tide_portable import require
    if any(arms.get(k,{}).get('state')!='completed' for k in ('bounded','inherited')):
        return {'state':'awaiting_pair'}
    a,b=arms['inherited'],arms['bounded']
    require(all(a[k]==b[k] for k in ('case','seed','initial_parameters','attempt','job')), 'CPU probe inputs differ')
    endpoint='original_state_sha256' in b
    count=len(a['steps'])
    require(len(b['steps'])==count and (3<=count<=32 if endpoint else count==3), 'incomplete CPU thread comparison')
    require([b['env'][k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCH_DEVICE_BACKEND_AUTOLOAD')]==['4','4','1','0'],
            'different bounded environment')
    for i,(old,new) in enumerate(zip(a['steps'],b['steps']),1):
        require(old['step']==new['step']==i and old['tokens']==new['tokens'] and
                all(math.isfinite(s[f]) for s in (old,new) for f in ('seconds','loss','grad_norm')) and
                min(old['seconds'],new['seconds'])>0, 'invalid paired update')
    loss=max(abs(x['loss']-y['loss']) for x,y in zip(a['steps'],b['steps']))
    grad=max(abs(x['grad_norm']-y['grad_norm']) for x,y in zip(a['steps'],b['steps']))
    rates={k:(v['steps'][-1]['tokens']-v['steps'][0]['tokens'])/sum(x['seconds'] for x in v['steps'][1:])
           for k,v in arms.items()}
    ratio=rates['bounded']/rates['inherited']
    identical=a['final_parameters']==b['final_parameters']
    same_state=(not endpoint or (a['state_sha256']==b['state_sha256']==b['original_state_sha256'] and
                                 b['components']==b['original_components']))
    result=dict(state='passed' if identical and same_state and loss<=1e-5 and grad<=1e-5 and ratio>=1.5 else 'measured',
                tokens_per_second=rates,speedup=ratio,max_loss_difference=loss,max_grad_norm_difference=grad,
                identical_final_weights=identical,identical_checkpoint_state=same_state if endpoint else None,
                timing_scope=f'optimizer steps 2 to {count}')
    if 'quality_limits' in b:
        lim=quality_limits()
        require(b['quality_limits']==lim and endpoint,'different CPU quality screen')
        metrics=b['selection']
        require(all(m['status']=='completed' and m['tokens']==lim['selection_tokens'] and
                    m['split']=='selection' and math.isfinite(m['nll']) for m in metrics.values()),'incomplete paired selection')
        nll=metrics['bounded']['nll']-metrics['inherited']['nll']
        discrete=all(b['components'][k]==b['original_components'][k] for k in ('rng','stream','tokens','steps'))
        distance=b['weight_distance']
        ok=(abs(nll)<=lim['absolute_nll'] and discrete and count>=16 and
            distance['relative_l2']<=lim['weight_relative_l2'] and distance['max_absolute']<=lim['weight_max_absolute'] and
            loss<=lim['update_loss'] and grad<=lim['update_grad_norm'] and ratio>=lim['minimum_speedup'])
        result.update(state='passed_numerical_screen' if ok else 'measured',delta_selection_nll=nll,
                      same_rng_stream_and_exposure=discrete,weight_distance=distance)
    return result


def observe(control,endpoint=False,quality=False):
    import shlex,subprocess
    from tide_cloud_submit import pinned_ssh
    from tide_portable import read,write,require,sha
    record=read(control/(paths(endpoint,quality)+'-probe.json'))
    p=record['plan']
    node=read(control/'status.json')['nodes'][p['job']]
    require(node['id']==p['allocation'],'probe allocation changed')
    cmd="""import json,pathlib,sys,os
folder=pathlib.Path(sys.argv[1]);assert os.environ['MAFLOW_RUN']==sys.argv[2]
print(json.dumps({arm:json.loads(f.read_bytes()) for arm in ('bounded','inherited') for f in [folder/(arm+'.json')] if f.is_file()}))"""
    r=subprocess.run([*pinned_ssh(node),shlex.join(['python3','-I','-B','-c',cmd,record['path'],p['job']])],
                     capture_output=True,text=True,timeout=25)
    require(r.returncode==0,r.stderr[-350:])
    arms=json.loads(r.stdout)
    if endpoint and arms.get('bounded',{}).get('state')=='completed':
        spec=p['native_endpoint']
        folder=control/'attempts'/p['attempt']
        require(sha(folder/'result.json')==spec['result_sha256'] and sha(folder/'steps.jsonl')==spec['log_sha256'],
                'native endpoint records changed')
        native=read(folder/'result.json')
        b=arms['bounded']
        arms['inherited']=dict(arm='native_production',state='completed',case=native['task_sha256'],job=p['job'],
            attempt=p['attempt'],seed=native['initialization']['seed'],initial_parameters=native['initialization']['parameter_sha256'],
            final_parameters=b['original_components']['model'],state_sha256=spec['state_sha256'],checkpoint_sha256=spec['checkpoint_sha256'],
            steps=[json.loads(line) for line in (folder/'steps.jsonl').read_bytes().splitlines()])
    result=dict(schema='tide-r3-cpu-thread-comparison/v1',at=time.time(),production_sha256=read(control/'state.json')['production_sha256'],
                original_attempt=p['attempt'],probe_sha256=p['probe_sha256'],runq_keys=record['keys'],arms=arms,comparison=paired_result(arms))
    if result['comparison']['state']=='awaiting_pair':
        jobs={j['key']:j for j in (node.get('queue') or {}).get('tasks',[])}
        ends={arm:{k:jobs[key].get(k) for k in ('id','state','exit_code','started','finished')}
              for arm,key in record['keys'].items() if key in jobs}
        if len(ends)==len(record['keys']) and all(j['state'] in ('completed','failed','blocked','cancelled') for j in ends.values()):
            result['comparison']=dict(state='incomplete',runq_terminal=ends,timeout_seconds=900,
                observed_steps={arm:len(arms.get(arm,{}).get('steps',[])) for arm in record['keys']})
    write(control/(paths(endpoint,quality)+'-result.json'),result)
    if result['comparison']['state']!='awaiting_pair':
        from tide_cloud_allocation import PREFIX,Store,wire
        store=Store.named('east')
        remote=PREFIX+'/cpu-thread-probes/'+p['probe_sha256']+('/quality' if quality else '/endpoint' if endpoint else '')
        code=subprocess.run([*pinned_ssh(node),shlex.join(['cat',record['path']+'/probe.py'])],
                            capture_output=True,check=True,timeout=20).stdout
        require(hashlib.sha256(code).hexdigest()==p['probe_sha256'],'probe source changed')
        store.put_bytes(remote+'/probe.py',code)
        store.put_bytes(remote+'/request.json',wire(record))
        # The arms are immutable. Poll time belongs to the local observation.
        evidence={k:v for k,v in result.items() if k!='at'}
        store.put_bytes(remote+'/result.json',wire(evidence))
        if endpoint and result['comparison']['state'] in ('passed','passed_numerical_screen'):
            policy=dict(schema='tide-r3-cpu-thread-policy/v1',production_sha256=result['production_sha256'],
                        evidence_sha256=hashlib.sha256(wire(evidence)).hexdigest(),key=remote+'/result.json')
            key=PREFIX+'/control/cpu-thread-policy.json'
            if store.head(key):
                policy=json.loads(store.get_bytes(key))
                require(policy['production_sha256']==result['production_sha256'], 'different CPU policy campaign')
            else:
                store.put_bytes(key,wire(policy))
            write(control/'cpu-thread-policy.json',policy)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=Path)
    group.add_argument('--stage',metavar='ORIGINAL_ATTEMPT')
    group.add_argument('--observe',action='store_true')
    cli.add_argument('--arm',choices=['bounded','inherited'])
    cli.add_argument('--endpoint',action='store_true',help='replay the accepted native interruption through its exact checkpoint')
    cli.add_argument('--quality',action='store_true',help='compare both native and replayed weights on the same frozen selection window')
    cli.add_argument('--control',type=Path,default=Path('.local/modelarts-r3/control'))
    args=cli.parse_args()
    if args.run:
        run(args.run,args.arm)
    elif args.stage:
        print(json.dumps(stage(args.control.resolve(),args.stage,args.endpoint or args.quality,args.quality)))
    else:
        print(json.dumps(observe(args.control.resolve(),args.endpoint or args.quality,args.quality)['comparison']))
