"""Freeze development cases against the same model source, dataset, and schedule as R3 formal."""

import argparse
import json
from pathlib import Path
import shutil

from tide_cloud_inputs import digest
from tide_portable import read, require, sha, write


SUBJECTS = {
    484: ('multiscale_timed-d64-s-group5-241b4441c5', (2, 16, 32, 64, 128)),
    387: ('multiscale_timed-d128-x_reverse-mixed9-99820c3100', (2, 8, 16)),
    475: ('multiscale_timed-d256-x-mixed9-c39d1fad91', (2, 4, 8)),
}
SEEDS = (2026112001, 2026112002)
MI = 2**20


def prepare(control, destination):
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    cases = destination/'frozen/tasks'
    cases.mkdir(parents=True)
    catalog = {}
    tasks = {}
    production = read(control/'payload/production.json')
    for number, (model, batches) in SUBJECTS.items():
        key = model+'-b-2026112011'
        parent = control/'campaign/campaign/tasks'/key/'task.json'
        original = read(parent)
        source = digest(original['source_identity'])
        base_file = control/'payload/bases'/source/'base.json'
        base = read(base_file)
        require(base['identity'] == source and sha(base_file) == production['files']['bases/'+source+'/base.json'],
                'production base binding differs')
        if catalog:
            require(source == catalog['source'], 'pilot models require different code')
        else:
            catalog = {'schema':'tide-batch-trial-plan/v1','study':'r3-frag-20261129-dev2','source':source,
                       'base_manifest_sha256':sha(base_file),'native':{},'development_seeds':list(SEEDS),
                       'end_to_end_floor':12*MI/(72*3600),'screen_rate':55,'nll_margin':0.02,
                       'screen_chip_hours':8,'initial_chip_hours':48,'full_pairs':1}
        parent_sha = sha(parent)
        plans = sorted((control/'attempts').glob('r3-'+parent_sha+'-*/runtime-plan.json'))
        runtime_plan = read(plans[-1])
        require(runtime_plan['fingerprint'] == parent_sha and runtime_plan['task'] == key,
                'runtime plan belongs to another formal task')
        runtime = runtime_plan['target_runtime']
        for batch in batches:
            phases = [('screen',8*batch*128,2026112021,512,1200)]
            if number != 475:
                phases.extend(('quality', MI, seed, 16384, 15*3600) for seed in SEEDS)
                phases.extend(('follow', 2*MI, seed, 16384, 30*3600) for seed in SEEDS)
                phases.append(('full', 12*MI, original['seed'], 16384, 74*3600))
            for kind, target, seed, eval_tokens, seconds in phases:
                name = f'{kind}-{number}-g{batch}-s{seed}'
                spec = {k:v for k,v in original.items() if k not in (
                    'gate_file','reserved_hbm_bytes','reserved_rss_bytes','checkpoint_reservation_bytes',
                    'evaluation_budget_key','evaluation_token_limit','recipe_id')}
                identity = {**original['source_identity'], 'python_version':runtime['python'],
                            'runtime_packages':{k:runtime[k] for k in original['source_identity']['runtime_packages']}}
                spec.update(id=name, phase=('preflight' if kind=='screen' else 'development'),
                            purpose='batch_'+kind, source_identity=identity, batch_size=batch, seed=seed,
                            target_tokens=max(4096,target), eval_tokens=eval_tokens, allow_confirmation=False,
                            eval_interval_tokens=(0 if kind=='screen' else MI//4 if kind=='quality' else MI),
                            closing_reserve_seconds=(40 if kind=='screen' else 120), recipe_id=name)
                path = cases/(name+'.json')
                write(path,spec)
                h = sha(path)
                catalog['native'][name] = {'parent':parent_sha,'family':number,'batch':batch,
                                           'kind':kind,'seed':seed,'sha256':h,'seconds':seconds}
                tasks[name]={'path':'tasks/'+path.name,'fingerprint':h}
    files = dict(base['files'])
    for name,spec in tasks.items():
        files[spec['path']]={'sha256':spec['fingerprint'],'size':(cases/(name+'.json')).stat().st_size}
    write(destination/'frozen/freeze.json', {'schema':'tide-portable/v1','roots':base['roots'],'paths':base['paths'],
                                           'files':files,'tasks':tasks})
    for name in ('tide_portable.py','tide_batch_trial.py'):
        shutil.copyfile(Path(__file__).with_name(name),destination/name)
    write(destination/'study.json',catalog)
    print(json.dumps({'cases':len(tasks),'base':catalog['source'],'study':catalog['study']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    prepare(args.control,args.output)
