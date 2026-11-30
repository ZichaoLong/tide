"""Stage and inspect independent A3 forks on the existing project runq allocation."""
import base64
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from tide_calibration_node import area_for, install
from tide_cloud_blobs import read_signed
from tide_portable import ident, read, require, sha


def main(p):
    work,shared,reg,home=area_for(p)
    root=home/'a3-handoffs'/ident(p['binding'])
    out=root/('npu-b'+str(p['batch']))
    if p['action']=='a3_handoff_protect':
        require(sha(root/'plan.json')==p['binding'] and p['batch']==4 and
                p['key']==f"k8a3-{p['binding'][:16]}-npu-b4-full-g1", 'unexpected protected arm')
        runq=[os.environ['MAFLOW_RUNQ'],'--root',str(work/'tide-runq-state'),'--json']
        job=json.loads(subprocess.check_output([*runq,'show',str(p['id_in_queue'])],timeout=15))
        require(job['job_key']==p['key'] and job['id']==p['id_in_queue'], 'different runq worker')
        before=job['request']['hbm']//2**20
        result=dict(key=p['key'],id=job['id'],at=time.time(),state=job['state'],pid=job['pid'],
                    chip=p['chip'],before_mib=before,held_mib=before)
        if job['state']=='running':
            require(job['chip']['physical']==p['chip'] and job['pid']==p['pid'],'worker placement changed')
            goal=min(62*1024,before+max(0,p['free_mib']-32))
            if goal-before>=256:
                call=subprocess.run([*runq,'request',str(job['id']),'--hbm-mib',str(goal)],capture_output=True,timeout=20)
                require(call.returncode in (0,3), 'runq reservation update failed: '+call.stderr.decode()[-300:])
                ack=json.loads(call.stdout)
                result.update(granted=ack['granted'],reason=ack['reason'],held_mib=goal if ack['granted'] else before)
        return result
    if p['action']=='a3_handoff_inspect':
        files={n:read(out/n) for n in ('progress.json','short-training.json','short.json','full-training.json',
                                        'full.json','working.json') if (out/n).is_file()}
        return dict(files=files,failures=[read(f) for f in sorted(out.glob('failure-*.json'))])
    if p['action']=='a3_handoff_publish':
        from tide_calibration_products import upload
        require(p['until'] in ('short','full'),'unexpected endpoint')
        report=read(out/(p['until']+'.json'))
        cp=report['checkpoint']
        require(report['plan']==p['binding'] and report['batch']==p['batch'] and
                cp['sha256']==p['checksum'] and cp['tokens']==report['target'],'different endpoint')
        retained=out/'endpoints'/cp['sha256']
        retained.parent.mkdir(mode=0o700,exist_ok=True)
        if not retained.exists():
            source=Path(cp['path'])
            require(source.parent==out/'checkpoints','checkpoint outside attempt')
            try:
                os.link(source,retained)
            except FileExistsError:
                pass
        require(retained.stat().st_size==cp['size_bytes'] and sha(retained)==cp['sha256'],'checkpoint integrity')
        if p.get('upload'):
            upload(retained,cp['sha256'],p['upload'])
        return dict(sha256=cp['sha256'],tokens=cp['tokens'],size=cp['size_bytes'])
    require(p['action']=='a3_handoff_submit','unknown A3 action')
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    release=Path(__file__).resolve().parent
    with (root/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        planfile=root/'plan.json'
        install(planfile,base64.b64decode(p['plan_bytes'],validate=True))
        plan=read(planfile)
        require(sha(planfile)==p['binding'] and p['batch'] in plan['batches'] and
                all(sha(release/n)==h for n,h in plan['code'].items()),'wrong A3 fork release')
        base=work/'payload/bases'/ident(plan['source'])
        require(sha(base/'base.json')==plan['base_manifest'],'wrong frozen base')
        # hydrate() reuses the same source archive and corpus objects as native workers.
        sys.path.append(str(work/'payload'))
        from tide_cloud_node import hydrate
        manifest=read(base/'base.json')
        verified_base=home/'bases'/plan['source']
        names={r['sha256']:n for n,r in manifest['files'].items()}
        obs=Path(os.environ['MAFLOW_OBS'])
        def source(r):
            choices=(verified_base/names[r['sha256']],shared/'tide-r3/objects'/r['sha256'],obs/'inputs/objects'/r['sha256'])
            return next(v for v in choices if v.is_file() and v.stat().st_size==r['size'] and sha(v)==r['sha256'])
        descriptor=dict(source=plan['source'],task=plan['task'],references={},task_bytes=p['task_bytes'],
                        fingerprint=plan['fingerprint'],original_path='native-request/'+plan['task']+'.json')
        frozen=hydrate(root,obs,descriptor,bases=work/'payload/bases',resolve_blob=source)
        cp=plan['parent']
        checkpoint=root/(cp['sha256']+'.pt')
        available=shutil.disk_usage(root).free
        require(available>=cp['size_bytes']*(2 if checkpoint.exists() else 3),'insufficient space for generations')
        if not checkpoint.exists():
            with tempfile.NamedTemporaryFile(dir=root,delete=False) as download:
                temp=Path(download.name)
                try:
                    read_signed(p['grant'],cp['sha256'],cp['size_bytes'],download)
                    download.flush()
                    os.fsync(download.fileno())
                    os.replace(temp,checkpoint)
                finally:
                    temp.unlink(missing_ok=True)
        require(checkpoint.stat().st_size==cp['size_bytes'] and sha(checkpoint)==cp['sha256'],'wrong parent bytes')
    until=p['until']
    require(until in ('short','full') and time.time()<min(reg['deadline'],plan['deadline']),'invalid endpoint or deadline')
    key=ident(p['key'])
    args=[os.environ['MAFLOW_RUNQ'],'--json','cluster','submit','--shared',reg['shared'],'--worker','0',
          '--key',key,'--target','npu:'+str(p['board']),'--backend','npu','--threads','4','--ram-mib','32768',
          '--hbm-mib',str(p['hbm_mib']),'--priority','950000','--reserve-chip','--estimated-seconds',str(p['seconds']),
          '--env','OMP_NUM_THREADS=4','--env','MKL_NUM_THREADS=4','--env','OPENBLAS_NUM_THREADS=1','--cwd',str(root),
          '--',sys.executable,'-B','-u',str(release/'tide_a3_handoff.py'),str(planfile),p['binding'],
          str(frozen),str(checkpoint),str(out),str(p['batch']),until]
    reply=json.loads(subprocess.check_output(args,timeout=30))
    require(reply['key']==key and reply['worker']==0,'missing runq acknowledgement')
    return dict(key=key,reply=reply,free_bytes=available,root=str(root))
