"""Stage a frozen model and run a same-node group in an existing ModelArts project runq."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from tide_portable import ident, read, relative, require, sha, write


def wire(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()


def install(path, data):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if path.is_file():
        require(path.read_bytes()==data,'conflicting frozen file '+path.name)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp=Path(out.name)
        try:
            out.write(data);out.flush();os.fsync(out.fileno())
            if os.environ.get("TIDE_EFS_STATIC")=="1":
                os.replace(tmp,path)
                return
            try: os.link(tmp,path)
            except FileExistsError: require(path.read_bytes()==data,'conflicting concurrent publication')
        finally: tmp.unlink(missing_ok=True)


def area_for(p):
    shared=Path(os.environ['MAFLOW_SHARED'])
    require(os.environ['MAFLOW_RUN']==p['job'] and os.environ['MAFLOW_WORKER']=='worker-0' and
            os.environ.get('MA_JOB_ID',p['id']) in (p['id'],''),'wrong ModelArts allocation')
    work=Path(os.environ['MAFLOW_WORK']); reg=read(work/'runq-project.json')
    require(reg['mode']=='project' and Path(reg['shared'])==shared/'tide-r3/runq' and
            os.environ['MAFLOW_RUNQ_SHA256']==p['runq'] and os.path.ismount(shared.parent),'unexpected SFS or project runq')
    home=shared.parent/'.tide-r3-segmented-20261130'
    home.mkdir(mode=0o700,exist_ok=True)
    require(home.resolve()==home and home.stat().st_uid==os.getuid() and not home.stat().st_mode&0o022,'invalid study directory')
    return work,shared,reg,home


def link(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():return
    try:os.link(source,dest)
    except OSError:shutil.copyfile(source,dest)


def prepare(work,shared,home,spec,binding,release,*,local_inputs=None):
    area=home/'models'/binding
    area.mkdir(mode=0o700,parents=True,exist_ok=True)
    if (area/'plan.json').is_file():return area
    with (area/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (area/'plan.json').is_file():return area
        original=work/'payload/bases'/spec['source']; basefile=original/'base.json'
        require(sha(basefile)==spec['source_manifest'],'base manifest differs')
        manifest=read(basefile); frozen=area/'frozen'
        # Each source/data file is copied just once to the study's shared, immutable base.
        base=home/'bases'/spec['source'];base.mkdir(parents=True,exist_ok=True)
        with (base/'install.lock').open('a') as b:
            fcntl.flock(b,fcntl.LOCK_EX)
            if not (base/'ready').is_file():
                for name,record in manifest['files'].items():
                    dest=relative(base,name); h=record['sha256']
                    choices=[relative(original,name)]
                    if local_inputs is None:
                        choices.extend((shared/'tide-r3/objects'/h, Path(os.environ['MAFLOW_OBS'])/'inputs/objects'/h))
                    elif h in local_inputs:
                        choices.append(local_inputs[h])
                    if not dest.is_file() or sha(dest)!=h:
                        src=next((v for v in choices if v.is_file() and v.stat().st_size==record['size'] and sha(v)==h),None)
                        require(src is not None,'missing base input '+name)
                        dest.unlink(missing_ok=True);link(src,dest)
                    require(sha(dest)==h,'bad hydrated base file')
                install(base/'ready',spec['source_manifest'].encode())
        files=dict(manifest['files']);tasks={}
        for name in manifest['files']:link(relative(base,name),relative(frozen,name))
        for key,t in spec['tasks'].items():
            name='tasks/'+ident(key)+'.json'; dest=relative(frozen,name);body=wire(t); install(dest,body)
            h=hashlib.sha256(body).hexdigest();tasks[key]=dict(path=name,fingerprint=h);files[name]=dict(sha256=h,size=len(body))
        freeze={**manifest,'schema':'tide-portable/v1','files':files,'tasks':tasks}
        install(frozen/'freeze.json',wire(freeze));install(area/'spec.json',wire(spec))
        require(sha(area/'spec.json')==binding,'model recipe changed')
        install(area/'plan.json',wire({**spec,'tasks':{k:t['fingerprint'] for k,t in tasks.items()},
                                      'freeze_sha256':sha(frozen/'freeze.json')}))
    return area


def rank(area,case,limit,claim,rank_no):
    plan=read(area/'plan.json');rec=plan['cases'][case]
    owner=read(area/'claims'/(claim+'.json')); world=rec['ranks'];rank_no=int(rank_no)
    require(owner['case']==case and owner['plan']==sha(area/'plan.json') and owner['until']==limit and
            os.environ['MAFLOW_RUN']==owner['job'] and os.environ['RUNQ_DEVICE']=='npu:0' and
            int(os.environ['RUNQ_PHYSICAL_DEVICE'])==owner['boards'][rank_no], 'rank allocation differs from claim')
    chips=area/'arrivals'/claim;chips.mkdir(parents=True,exist_ok=True)
    arrival=dict(rank=rank_no,host=socket.gethostname(),chip=int(os.environ['RUNQ_PHYSICAL_CHIP']),
                 job=os.environ['RUNQ_JOB_ID'],at=time.time())
    install(chips/f'{rank_no}.json',wire(arrival));until=time.monotonic()+240
    while not all((chips/f'{i}.json').is_file() for i in range(world)):
        require(time.monotonic()<until,'peer admission timeout');time.sleep(1)
    peers=[read(chips/f'{i}.json') for i in range(world)]
    require(len({r['host'] for r in peers})==1 and len({r['chip'] for r in peers})==world,'ranks share a chip or span nodes')
    release=Path(__file__).resolve().parent
    for name,h in plan['bundle'].items():require(sha(release/name)==h,'different rank executable '+name)
    out=area/'out'/case;out.mkdir(parents=True,exist_ok=True)
    gen=owner['generation']
    program=release/'tide_segmented_worker.py'
    if owner.get('coordination'):
        require(all(sha(release/name)==h for name,h in owner['coordination'].items()) and
                sha(__file__)==owner['coordination']['tide_calibration_group_node.py'],'rank coordination release differs')
        program=release/'tide_calibration_group_worker.py'
    cmd=[sys.executable,'-B','-u',str(program),str(area),owner['plan'],case,str(rank_no),str(gen),'--until',str(limit)]
    with (chips/f'worker-{rank_no}.log').open('ab') as log:
        code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    if code:raise RuntimeError('segmented rank exited '+str(code))


def endpoint(area,case,limit):
    out=area/'out'/case;plan=read(area/'plan.json');c=plan['cases'][case];world=c['ranks']
    marker=out/f'endpoint-{limit}.json'
    if marker.is_file():return read(marker)
    tag='done-' if limit==c['target'] else f'done-{limit}-'
    if not all((out/f'{tag}{i}.json').is_file() for i in range(world)):return None
    ev=read(out/f'selection-{limit}.json');parts=read(out/'resume.json');ranks=[read(out/f'{tag}{i}.json') for i in range(world)]
    selection=ev['selection'];binding=sha(area/'plan.json')
    require(ev['plan']==binding and ev['case']==case and ev['rank']==0 and selection['split']=='selection' and
            selection['tokens']==c['eval_tokens'] and selection['status']=='completed' and math.isfinite(selection['nll']) and
            all(r['rank']==i and all(r[k]==ev[k] for k in ('case','plan','batch','seed','world','tokens','steps','parent','allocation'))
                for i,r in enumerate(ranks)) and len({r['chip'] for r in ranks})==world and
            len(parts['ranks'])==world and parts['tokens']==limit and parts['coverage']==ev['coverage'] and
            all(r['coverage']==ev['coverage'] and r['tokens']==limit and r['parameters']==parts['ranks'][0]['parameters']
                for r in parts['ranks']),'unqualified multi-rank endpoint')
    profiles = [r.get('execution_profile') for r in ranks]
    backend = profiles[0]['backend'] if profiles[0] else 'npu'
    require(backend in ('cpu','npu') and
            all((p and p['backend']==backend) if profiles[0] else p is None for p in profiles),
            'rank execution backends differ')
    if profiles[0]:
        require(all(p == part.get('execution_profile') for p,part in zip(profiles,parts['ranks']))
                and ev.get('execution_profile')==profiles[0], 'rank checkpoint configuration differs')
    require(backend!='cpu' or (world==1 and ranks[0]['chip'] is None), 'CPU endpoint needs one CPU rank')
    wall=max(r['elapsed_seconds'] for r in ranks)
    receipt=dict(model=plan['model'],tokens=limit,selection_tokens=selection['tokens'],nll=selection['nll'],
                 rate=(limit-c['start'])/max(wall,.001),loop_seconds=wall,chip_hours=world*wall/3600 if backend=='npu' else 0,
                 backend=backend, execution_profiles=profiles,
                 peak_mib=max(r['memory']['npu_peak_reserved_bytes']/2**20 for r in ranks) if backend=='npu' else 0,
                 peak_ram_mib=max(r['memory'].get('cpu_rss_peak_bytes',0)/2**20 for r in ranks),
                 checkpoints=parts['ranks'],runq=[dict(job=r['allocation'],id=r['job'],chip=r['chip']) for r in ranks],
                 **{k:ev[k] for k in ('case','plan','batch','seed','world','steps','parent','coverage','stream_rng')})
    install(marker,wire(receipt));return receipt


def main(p):
    work,shared,reg,home=area_for(p);q=[os.environ['MAFLOW_RUNQ'],'--json','cluster']
    if p['action']=='inspect':
        result={}
        for key,x in p['claims'].items():
            area=home/'models'/ident(x['binding']);case=ident(x['case']);out=area/'out'/case;receipt=None;progress=None
            if (area/'plan.json').is_file():receipt=endpoint(area,case,x['until'])
            if (out/'progress-0.json').is_file():progress=read(out/'progress-0.json')
            faults=[a for a in out.glob('failure-g'+str(x['generation'])+'-r*.json')]
            error=read(faults[0])['trace'][-1400:] if faults else None
            if not error:
                logs=area/'arrivals'/key
                for a in logs.glob('worker-*.log'):
                    if a.stat().st_size and not receipt:
                        with a.open('rb') as f:f.seek(max(0,a.stat().st_size-750));tail=f.read().decode(errors='replace')
                        if 'Error:' in tail or 'Traceback' in tail:error=tail[-650:];break
            result[key]=dict(result=receipt,progress=progress,error=error)
        return result
    if p['action']=='cancel':
        require(all(x.startswith('sc30-') for x in p['keys']),'wrong cancellation scope')
        return {k:subprocess.run([*q,'cancel','--shared',reg['shared'],k],capture_output=True).returncode for k in p['keys']}
    release=Path(__file__).resolve().parent;spec=p['spec'];claim=p['claim'];binding=p['binding']
    require(hashlib.sha256(wire(spec)).hexdigest()==binding and all(sha(release/n)==h for n,h in spec['bundle'].items()),'unbound segmented request')
    area=prepare(work,shared,home,spec,binding,release);c=spec['cases'][claim['case']]
    require(len(set(claim['boards']))==len(claim['boards'])==c['ranks'] and claim['until'] in c['milestones'] and
            time.time()<min(reg['deadline'],spec['deadline']) and shutil.disk_usage(home).free>0,'invalid rank group or storage')
    parent=c.get('parent')
    if parent:
        h=parent['sha256']; path=area/'objects'/(h+'.pt'); common=home/'objects'/h
        common.parent.mkdir(mode=0o700,exist_ok=True)
        with (common.with_suffix('.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not common.exists():
                from tide_cloud_blobs import read_signed
                with tempfile.NamedTemporaryFile(dir=common.parent,delete=False) as f:
                    tmp=Path(f.name)
                    try:read_signed(p['grant'],h,parent['size'],f);f.flush();os.replace(tmp,common)
                    finally:tmp.unlink(missing_ok=True)
            link(common,path)
    if c.get('prefix_case'):
        require(endpoint(area,c['prefix_case'],c['start']) is not None,'unverified small-batch prefix')
    if c['kind']=='formal':
        auth=p['decision']
        require(spec['formal_sha256'] and auth['model_binding']==binding and auth['old_formal_sha256']==spec['formal_sha256']
                and (auth['batch'],auth['ranks'])==(c['batch'],c['ranks']) and spec['tasks'][c['task']]['seed']==2026112011,
                'formal suffix lacks a matching frozen decision')
        install(area/'decision.json',wire(auth))
    key=claim['key'];owner={**claim,'plan':sha(area/'plan.json')};install(area/'claims'/(key+'.json'),wire(owner))
    ids=[];ports=34000+claim['port_slot']*64
    for i,board in enumerate(claim['boards']):
        args=[*q,'submit','--shared',reg['shared'],'--worker','0','--cwd',str(area),'--key',key+'-r'+str(i),
              '--target','npu:'+str(board),'--backend','npu','--threads',str(c['threads']),'--ram-mib',str(c['ram_mib']),
              '--hbm-mib',str(c['hbm_mib']),'--reserve-chip','--priority',str(claim['priority']),
              '--estimated-seconds',str(claim['seconds'])]
        for v in ('OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENBLAS_NUM_THREADS=1',
                  f'HCCL_NPU_SOCKET_PORT_RANGE={ports}-{ports+23}',f'HCCL_HOST_SOCKET_PORT_RANGE={ports+24}-{ports+47}'):
            args.extend(['--env',v])
        args+=['--',sys.executable,'-B','-u',str(Path(__file__).resolve()),'rank',str(area),claim['case'],str(claim['until']),key,str(i)]
        ids.append(json.loads(subprocess.check_output(args,timeout=25)))
    return dict(key=key,ids=ids,plan=owner['plan'],free_bytes=shutil.disk_usage(home).free)


if __name__=='__main__':
    if sys.argv[1]=='rank':rank(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
    else:print(json.dumps(main(json.load(sys.stdin))))
