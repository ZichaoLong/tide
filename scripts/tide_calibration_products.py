"""Publish sealed rank sets and evaluate frozen formal endpoints on the R3 held-out split."""
import contextlib
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from tide_calibration_node import area_for, endpoint, install, wire
from tide_portable import Frozen, ident, module_binding, observed_runtime, read, require, sha
from tide_segmented_worker import block_chain, segmented_steps


def upload(path,checksum,grant):
    host,target,headers=grant['host'],grant['path'],grant['headers']
    require(re.fullmatch(r'[a-z0-9][a-z0-9.-]*\.obs\.[a-z0-9-]+\.myhuaweicloud\.com',host) and
            target.endswith('/objects/sha256/'+checksum) and headers['x-obs-meta-sha256']==checksum and
            headers['x-obs-forbid-overwrite']=='true','unbound regional upload')
    conn=http.client.HTTPSConnection(host,timeout=120,blocksize=2**20)
    try:
        with path.open('rb') as source:
            conn.request('PUT',target,body=source,headers={**headers,'content-length':str(path.stat().st_size)})
        with conn.getresponse() as response:
            require(response.status in (200,201,204,409,412),'regional upload returned HTTP '+str(response.status))
            response.read(8192)
    finally:conn.close()


def case_products(area, case, limit, grants):
    out=area/'out'/case
    rec=endpoint(area,case,limit)
    require(rec is not None,'rank set has not reached its endpoint')
    ranks=rec['checkpoints'];files={}
    for i,part in enumerate(ranks):
        path=Path(part['path']);h=part['sha256']
        require(path.parent==out/'checkpoints' and path.name.endswith(f'-r{i}.pt') and sha(path)==h,'unbound rank checkpoint')
        if h in grants:upload(path,h,grants[h])
        files[h]=dict(sha256=h,size=path.stat().st_size)
    c=read(area/'plan.json')['cases'][case]
    names=['resume.json',f'selection-{limit}.json']
    names.extend((f'done-{i}.json' if limit==c['target'] else f'done-{limit}-{i}.json') for i in range(len(ranks)))
    if c['kind']=='prefix':names.append('prefix.json')
    records={n:(out/n).read_text() for n in names}
    require(json.loads(records['resume.json'])['tokens']==limit,'endpoint has advanced past its unpublished rank files')
    return dict(plan=rec['plan'],case=case,limit=limit,files=files,records=records,model_plan=(area/'plan.json').read_text(),
                checkpoint_sha256=[r['sha256'] for r in ranks])


def replay_documents(store,task,case,rec,parent):
    import numpy as np
    from pilotlab.worker import digest_tree
    chunk=task['sequence_length']*task['stream_chunks']
    require(parent['tokens']==case['start'] and parent['stream']['cursor']==chunk and
            (rec['tokens']-case['start'])%(chunk*case['batch'])==0,'formal exposure splits a document')
    rng=np.random.default_rng()
    rng.bit_generator.state=parent['stream']['rng']
    chain='00'*32
    for _ in range((rec['tokens']-case['start'])//(chunk*case['batch'])):
        last=store.sample_batch('train',case['batch'],chunk,rng)
        chain=block_chain(chain,last)
    require(rec['coverage']==chain and rec['stream_rng']==digest_tree(rng.bit_generator.state),
            'formal training document replay differs')
    return last


def run_confirmation(area,seal_sha,mid,queue_key,*,account=False):
    import numpy as np
    import torch
    if account:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilotlab'))
    import runtime_migration3 as migration
    guard=area.parents[1]/'confirmation'/seal_sha
    seal_file=guard/'list.json';require(sha(seal_file)==seal_sha,'confirmation list changed')
    seal=read(seal_file);entry=seal['models'][mid];out=guard/'results'/(mid+'.json')
    require(sha(__file__)==seal['confirmation_worker_sha256'] and seal['stage_a_status']=='passed' and len(seal['models'])==344+seal['matched_controls'] and
            seal['relation_count']==1032 and entry['binding']==area.name and entry['seed']==2026112011 and
            entry['tokens']==12*2**20 and sha(area/'spec.json')==entry['binding'],'confirmation cohort differs')
    if out.exists():
        old=read(out);require(old['seal']==seal_sha and old['model']==mid and old['parent']==entry['checkpoint_sha256'][0],'different held-out result');return
    spec=read(area/'spec.json');plan=read(area/'plan.json');case=plan['cases'][entry['case']]
    rec=endpoint(area,entry['case'],12*2**20)
    require(spec['model']==mid and case['kind']=='formal' and rec['seed']==entry['seed'] and rec['plan']==entry['plan'] and
            [r['sha256'] for r in rec['checkpoints']]==entry['checkpoint_sha256'],'formal endpoint changed')
    frozen=Frozen(area/'frozen');sys.path[:0]=[str(frozen.directory/'source'),str(frozen.directory/'foundation/src')]
    from pilotlab import worker3 as w,data3
    from pilotlab.models3 import build_model
    from pilotlab.worker import causality_check, digest_tree
    task,_=frozen.request(case['task'],plan['tasks'][case['task']]);part=rec['checkpoints'][0]
    runtime=observed_runtime()
    require(os.environ['RUNQ_DEVICE']=='npu:0' and os.environ['RUNQ_JOB_ID'].isdigit(),'missing runq assignment')
    if account:
        require(runtime==migration.SOURCE==migration.source_runtime(task),'local confirmation runtime changed')
        allocation=migration.LOCAL_NPU
        chip=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'])
        deadline=plan['deadline']
    else:
        image=read(Path(os.environ['MAFLOW_OBS'])/'inputs/runtime-allocation.json')
        allocation=os.environ['MAFLOW_RUN']
        migration.valid_allocation(image.get('manifest',image),allocation)
        require(runtime==migration.TARGET==plan['cloud_runtime'],'confirmation runtime changed')
        chip=int(os.environ['RUNQ_PHYSICAL_CHIP'])
        deadline=min(plan['deadline'],read(Path(os.environ['MAFLOW_WORK'])/'runq-project.json')['deadline'])
    with contextlib.ExitStack() as stack:
        for module in (w,data3):stack.enter_context(module_binding(module,'Path',frozen.path))
        identity=task['source_identity'];declared={**identity,'python_version':runtime['python'],'runtime_packages':{k:runtime[k] for k in identity['runtime_packages']}}
        w.validate_source_identity({**task,'source_identity':declared},frozen.directory/'data')
        dev=w.initialize('npu:0',task)
        prefix=read(area/'out'/case['prefix_case']/'prefix.json')['checkpoint'] if case.get('prefix_case') else case['parent']
        path=Path(prefix['path'])
        if not path.is_absolute():path=area/path
        require(prefix['sha256']==rec['parent'],'different formal prefix')
        parent=w._read_checkpoint(path,prefix['sha256'])
        w.validate_checkpoint(parent,task,dev)
        store=data3.DocumentStore3(frozen.directory/'data',allow_confirmation=True)
        last=replay_documents(store,task,case,rec,parent)
        initialization=parent['initialization'];del parent
        model=build_model(task['model'],store.vocab_size,task.get('init_recipe','default')).to(dev)
        for i,rank in enumerate(rec['checkpoints']):
            cp=w._read_checkpoint(Path(rank['path']),rank['sha256'])
            require(cp['tokens']==entry['tokens'] and cp['steps']==rec['steps']==segmented_steps(task,case,rec['tokens'])
                    and cp['task_id']==case['task'] and cp['source_identity']==identity and cp['initialization']==initialization
                    and cp['contract']==w.contract({**task,'batch_size':case['batch']},'npu')
                    and digest_tree(cp['stream']['rng'])==rec['stream_rng'] and np.array_equal(cp['stream']['block'],last)
                    and cp['stream']['cursor']==task['sequence_length']*task['stream_chunks']
                    and digest_tree(cp['model'])==rank['parameters']==part['parameters'],'invalid rank in selected formal endpoint')
            if i==0:
                require(all(bool(torch.isfinite(t).all()) for t in cp['model'].values() if t.is_floating_point()),'nonfinite formal weights')
                model.load_state_dict(cp['model'],strict=True)
            del cp
        require(digest_tree(model.state_dict())==part['parameters'],'held-out model weights differ')
        causality=causality_check(model,store,task,dev)
        obs=w.evaluate(model,store,task,dev,deadline,split='confirmation',tokens=131072)
        require(obs['status']=='completed' and obs['split']=='confirmation' and obs['tokens']==131072 and math.isfinite(obs['nll']) and obs['nll']>=0,'incomplete held-out result')
        result=dict(model=mid,seal=seal_sha,parent=part['sha256'],formal=spec['formal_sha256'],binding=area.name,plan=entry['plan'],
                    seed=entry['seed'],training_tokens=0,confirmation=obs,job=allocation,runq=os.environ['RUNQ_JOB_ID'],
                    chip=chip,queue_key=queue_key,coverage=rec['coverage'],finite_parameters=True,
                    initial_parameter_sha256=initialization['parameter_sha256'],
                    causality=causality,memory=w.device_memory(dev),at=time.time())
        install(out,wire(result))


def withdraw_unstarted(work,area,p):
    key=ident(p['key']);claim=read(area/'claims'/(key+'.json'));plan=read(area/'plan.json')
    require(claim['key']==key and claim['job']==p['job'] and claim['allocation']==p['id'] and
            claim['plan']==sha(area/'plan.json') and claim['binding']==p['binding'] and len(p['queue'])==len(claim['boards']),
            'wrong waiting rank group')
    sys.path.insert(0,str(work/'tools/runq'))
    from runqlib.store import connect, lookup, write
    from runqlib.runtime import change
    root=work/'tide-runq-state';require((root/'queue.sqlite3').is_file(),'missing allocation queue')
    db=connect(root)
    try:
        with write(db):
            for i,observed in enumerate(p['queue']):
                full=key+'-r'+str(i);row=lookup(db,full);argv=json.loads(row['spec'])['command']['argv']
                launch_sha=(claim.get('coordination') or {}).get('tide_calibration_group_node.py',plan['bundle']['tide_calibration_node.py'])
                require(row['job_key']==full and row['id']==observed['id'] and sha(argv[-7])==launch_sha and
                        argv[-6:]==['rank',str(area),claim['case'],str(claim['until']),key,str(i)],'different runq rank command')
                if row['state']!='queued' or row['generation']!=observed['generation'] or any(row[k] is not None for k in ('started','pid','ticks')):
                    return {'withdrawn':False}
            for q in p['queue']:
                change(db,q['id'],'cancelled','segmented relocation before start',finished=time.time())
    finally:db.close()
    return {'withdrawn':True}


def main(p):
    work,shared,reg,home=area_for(p)
    if p['action']=='withdraw_unstarted':
        return withdraw_unstarted(work,home/'models'/ident(p['binding']),p)
    if p['action']=='publish':
        area=home/'models'/ident(p['binding']);require(sha(area/'spec.json')==p['binding'],'changed model specification')
        return case_products(area,ident(p['case']),p['limit'],p['grants'])
    seal=p['seal'];h=p['seal_sha'];require(hashlib.sha256(wire(seal)).hexdigest()==h,'different confirmation list')
    guard=home/'confirmation'/h;install(guard/'list.json',wire(seal))
    replies={}
    for mid,claim in p['items'].items():
        require(ident(mid) in seal['models'],'unlisted held-out model');entry=seal['models'][mid]
        area=home/'models'/ident(entry['binding']);out=guard/'results'/(mid+'.json')
        if out.is_file():replies[mid]={'result':read(out)};continue
        if p['action']=='read_confirmation':continue
        require(p['action']=='submit_confirmation' and time.time()<reg['deadline'],'invalid held-out admission')
        plan=read(area/'plan.json');c=plan['cases'][entry['case']]
        cmd=[os.environ['MAFLOW_RUNQ'],'--json','cluster','submit','--shared',reg['shared'],'--key',claim['key'],'--worker','0',
             '--cwd',str(area),'--backend','npu','--threads','4','--ram-mib',str(c['ram_mib']),'--hbm-mib',str(c['hbm_mib']),
             '--priority','850000','--estimated-seconds','3600','--reserve-chip','--env','OMP_NUM_THREADS=4',
             '--env','MKL_NUM_THREADS=4','--env','OPENBLAS_NUM_THREADS=1','--',sys.executable,'-B',str(Path(__file__).resolve()),str(area),h,mid,claim['key']]
        replies[mid]={'submitted':json.loads(subprocess.check_output(cmd,timeout=30))}
    return replies


if __name__=='__main__':run_confirmation(Path(sys.argv[1]),sys.argv[2],sys.argv[3],ident(sys.argv[4]),account=sys.argv[5:]==['--account'])
