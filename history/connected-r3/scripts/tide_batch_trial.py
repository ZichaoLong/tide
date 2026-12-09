"""Execute one frozen large-batch development trial in its own ModelArts allocation."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tide_portable import ident, read, require, sha, write


ROOT = Path(__file__).resolve().parent


def publish(record, directory, key):
    path = directory / 'results' / (key + '.json')
    write(path, record)
    dest = Path(os.environ['MAFLOW_OBS']) / 'products/batch-trials' / record['release'] / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or sha(dest) != sha(path):
        shutil.copyfile(path, dest)
    require(sha(path) == sha(dest), 'cloud result readback differs')


def native(case, directory, manifest):
    taskfile = ROOT / 'frozen/tasks' / (case + '.json')
    task = read(taskfile)
    binding = manifest['native'][case]
    require(sha(taskfile) == binding['sha256'] and task['id'] == case, 'case changed')
    job = os.environ['MAFLOW_RUN']
    attempt = directory / 'attempts' / case / job
    attempt.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = attempt / 'worker'
    started = time.time()
    deadline = min(started + binding['seconds'], float(os.environ.get('TIDE_TRIAL_DEADLINE', 'inf')))
    command = [sys.executable, '-B', '-u', str(ROOT/'tide_portable.py'), 'worker',
               '--frozen', str(ROOT/'frozen'), '--task', case, '--fingerprint', binding['sha256'],
               '--output', str(output), '--device', os.environ['RUNQ_DEVICE'], '--deadline-unix', str(deadline)]
    if binding['kind'] == 'follow':
        previous_key = case.replace('follow-', 'quality-', 1)
        previous = read(directory/'results'/(previous_key+'.json'))
        require(previous['status']=='completed' and previous['release']==manifest['study'] and
                previous['task_sha256']==manifest['native'][previous_key]['sha256'], 'quality endpoint differs')
        saved = read(Path(previous['output'])/'checkpoint.json')['current']
        require(saved['tokens'] == 2**20, 'expected a matched 1 Mi token endpoint')
        command += ['--resume',saved['path'],'--resume-sha',saved['sha256']]
    verdict_path = output/'project-verdict.json'
    code = None
    log_path = attempt/'worker.log'
    with log_path.open('ab') as log:
        if not verdict_path.is_file():
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    verdict = read(verdict_path) if verdict_path.is_file() else {}
    result = read(output/'result.json') if (output/'result.json').is_file() else {}
    training = result.get('training', {})
    final = result.get('validation_final', {})
    steps = []
    if (output/'steps.jsonl').is_file():
        with (output/'steps.jsonl').open() as stream:
            steps = [json.loads(line) for line in stream if line.endswith('\n')]
    warm = [step for step in steps[3:] if not step['sampled_diagnostics']]
    quantum = task['batch_size'] * task['sequence_length']
    rate = len(warm)*quantum/sum(s['seconds'] for s in warm) if warm else None
    memory = result.get('device_memory', {})
    good = (verdict.get('status') == 'completed' and verdict.get('fingerprint') == binding['sha256']
            and training.get('tokens') == task['target_tokens'] and final.get('split') == 'selection'
            and final.get('tokens') == task['eval_tokens'] and math.isfinite(final.get('nll', math.inf))
            and result.get('health', {}).get('eligible') is True
            and result.get('recovery', {}).get('checkpoint_load', {}).get('status') == 'exact')
    paths = ['task.json','project-verdict.json','result.json','steps.jsonl','validation.jsonl','checkpoint.json','health.jsonl','work.jsonl']
    archived = {}
    if binding['kind'] != 'screen' and good:
        endpoint = result['checkpoint']
        for label,source in [('result.json', output/'result.json'), ('steps.jsonl', output/'steps.jsonl'),
                             ('project-verdict.json', verdict_path), ('checkpoint.pt', Path(endpoint['path']))]:
            destination = Path(os.environ['MAFLOW_OBS'])/'products/batch-trials'/manifest['study']/case/label
            destination.parent.mkdir(parents=True,exist_ok=True)
            expected = endpoint['sha256'] if label=='checkpoint.pt' else sha(source)
            if not destination.is_file():
                shutil.copyfile(source,destination)
            require(sha(destination)==expected,'pilot archive readback differs: '+label)
            archived[label]={'sha256':expected,'bytes':source.stat().st_size}
    return {'schema':'tide-batch-trial-result/v1','case':case,'status':'completed' if good else 'failed',
            'name':job,'runq_id':os.environ['RUNQ_JOB_ID'],'device':os.environ['RUNQ_DEVICE'],
            'board':os.environ.get('RUNQ_PHYSICAL_DEVICE'),'chip':os.environ.get('RUNQ_PHYSICAL_CHIP'),
            'release':manifest['study'],'task_sha256':binding['sha256'],'parent_formal_sha256':binding['parent'],
            'model_id':task['model_id'],'global_batch':task['batch_size'],'per_rank_batch':task['batch_size'],
            'ranks':1,'accumulation':1,'seed':task['seed'],'started':result.get('started_unix', started),
            'finished':result.get('finished_unix',time.time()),'training':training,'worker_wall_seconds':result.get('wall_seconds'),
            'post_warmup_training_tokens_per_second':rate,'timed_steps':len(warm),'selection':final,
            'initialization_sha256':result.get('initialization',{}).get('parameter_sha256'),
            'peak_reserved_bytes':max(memory.get('npu_startup_peak_reserved_bytes',0),memory.get('npu_peak_reserved_bytes',0)),
            'memory':memory,'checkpoint_reload':result.get('recovery',{}).get('checkpoint_load'),'archived':archived,
            'worker_exit':code,
            'exit_reason':result.get('error') or verdict.get('eligibility_reasons') or result.get('stop_reason') or
                          (log_path.read_bytes()[-800:].decode(errors='replace') if not verdict else None),
            'work_samples':len(result.get('work',[])),'output':str(output),
            'artifacts':{p:sha(output/p) for p in paths if (output/p).is_file()}}


def execute(case):
    manifest = read(ROOT/'study.json')
    directory = ROOT.parent.parent / 'observations' / manifest['study']
    lock_dir = directory/'locks'
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (lock_dir/(case+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = directory/'results'/(case+'.json')
        if target.is_file():
            record=read(target)
            require(record['release']==manifest['study'] and record['case']==case, 'trial ownership changed')
        else:
            record=native(case,directory,manifest)
        publish(record,directory,case)
    return int(record['status'] != 'completed')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('case',type=ident)
    raise SystemExit(execute(cli.parse_args().case))
