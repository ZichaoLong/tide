"""Submit one study arm through the allocated production node's own runq."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID


def submit(p):
    work = Path(os.environ['MAFLOW_WORK'])
    shared = Path(os.environ['MAFLOW_SHARED'])
    queue = shared/'tide-r3/runq'
    registration = json.loads((work/'runq-project.json').read_bytes())
    runtime = json.loads((work/'tools/runq/.maflow-release.json').read_bytes())
    release = Path(p['release'])
    key = p['key']
    plan = release/'study.json'
    script = release/'tide_batch_trial.py'
    for name in ('MA_JOB_ID', 'MODELARTS_JOB_ID'):
        value = os.environ.get(name, '')
        try:
            job_id = UUID(value)
        except ValueError:
            continue
        if str(job_id) != p['job_id']:
            raise ValueError('wrong platform allocation')
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if (os.environ['MAFLOW_RUN'] != p['job'] or os.environ['MAFLOW_WORKER'] != 'worker-0'
            or registration['mode'] != 'project' or registration['shared'] != str(queue)
            or runtime['sha256'] != p['runq_sha256'] or os.environ['MAFLOW_RUNQ_SHA256'] != p['runq_sha256']
            or not release.resolve().is_relative_to(shared.parent.resolve()) or Path(key).name != key
            or digest(plan) != p['plan_sha256'] or digest(script) != p['script_sha256']
            or digest(release/'frozen/tasks'/(key+'.json')) != p['task_sha256']):
        raise ValueError('allocation or frozen study identity differs')
    study = json.loads(plan.read_bytes())
    if (study['study'] != p['study'] or study['native'][key]['kind'] != 'quality'
            or study['native'][key]['sha256'] != p['task_sha256']
            or not time.time() < p['deadline'] <= registration['deadline']):
        raise ValueError('arm or admission window differs')
    cmd = [os.environ['MAFLOW_RUNQ'], '--json', 'cluster', 'submit', '--shared', str(queue),
           '--worker', '0', '--cwd', str(release), '--key', p['study']+'-'+key, '--backend', 'npu',
           '--threads', '4', '--ram-mib', '65536', '--hbm-mib', str(p['hbm_mib']),
           '--estimated-seconds', str(p['seconds']), '--env', 'OMP_NUM_THREADS=4',
           '--env', 'MKL_NUM_THREADS=4', '--env', 'OPENBLAS_NUM_THREADS=1',
           '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'TIDE_TRIAL_DEADLINE='+str(p['deadline']),
           '--', sys.executable, '-B', '-u', str(script), key]
    subprocess.run(cmd, check=True, timeout=25)


if __name__ == '__main__':
    submit(json.loads(sys.argv[1]))
