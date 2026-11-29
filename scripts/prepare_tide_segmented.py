"""Freeze A2 forks, audited A3 baselines, matched controls and one conditional formal fork."""
import argparse
import contextlib
import os
from pathlib import Path
import shutil
import sys
import time

from tide_cloud_allocation import Store
from tide_cloud_dispatch import object_key
from tide_portable import Frozen, module_binding, read, require, sha, write
from tide_segmented_worker import block_chain

MI=2**20
SEEDS=(2026112001,2026112002)
SUBJECTS={'388':'multiscale_timed-d256-k-mixed9-fa94f99487','475':'multiscale_timed-d256-x-mixed9-c39d1fad91'}


def hardlink_tree(source,dest):
    if not dest.exists():
        shutil.copytree(source,dest,copy_function=os.link)


def prepare(area,control,native):
    if (area/'plan.json').exists():
        return
    area.mkdir(parents=True,exist_ok=True,mode=0o700)
    frozen=area/'frozen'
    frozen.mkdir(exist_ok=True)
    base=Frozen(native/'frozen')
    for dirname in ('corpus','data','foundation','source'):
        hardlink_tree(base.directory/dirname,frozen/dirname)
    (frozen/'tasks').mkdir(exist_ok=True)
    files={k:v for k,v in base.manifest['files'].items() if not k.startswith('tasks/')}
    tasks={}
    sys.path[:0]=[str(frozen/'source'),str(frozen/'foundation/src')]
    from pilotlab import data3,worker3 as w
    from pilotlab.worker import digest_tree
    # The maintained catalog owns the same global matching rule as the cloud campaign.
    from pilotlab.catalog3 import match_control_catalog
    import numpy as np
    src=Path(__file__).resolve().parent
    for f in ('tide_segmented_worker.py','tide_segmented_local.sh','benchmark_tide_data_parallel.py','tide_portable.py'):
        shutil.copyfile(src/f,area/f)
    hints=read(control/'campaign/campaign/original-inputs.json')
    selections={}
    for g in hints['groups'].values():
        selections.update(read(g['selected']['path']))
    selections.update(read(control/'campaign/campaign/selected.json'))
    models={m['id']:m for m in read(hints['primary_plan']['path'])['subjects']}
    subset=[models[mid] for mid in SUBJECTS.values()]
    matches=match_control_catalog(subset,{m['id']:selections[m['id']]['activity'] for m in subset})
    require(matches['qualified'],'pilot controls did not satisfy the frozen matcher')
    write(area/'control-matching.json',matches)
    state=read(control/'state.json')
    east=Store.named('east')
    objects=area/'objects'
    objects.mkdir(exist_ok=True)
    def local_object(h):
        path=objects/(h+'.pt')
        if not path.exists():
            east.download(object_key(h),path,sha256=h)
        require(sha(path)==h,'parent or endpoint corrupt')
        return path
    def taskfile(label,task):
        file=frozen/'tasks'/(label+'.json')
        write(file,{**task,'id':label})
        fp=sha(file)
        name='tasks/'+file.name
        files[name]=dict(sha256=fp,size=file.stat().st_size)
        tasks[label]=dict(path=name,fingerprint=fp)
    cases={}
    baselines={}
    families={}
    audits={}
    with module_binding(data3,'Path',base.path):
        store=data3.DocumentStore3(frozen/'data')
    for fam,mid in SUBJECTS.items():
        mdir=control/'campaign/campaign/model-admissions'/mid
        audit=read(mdir/'audit.json')
        gate=read(mdir/'formal.json')
        require(audit['status']=='passed' and gate['report_sha256']==sha(mdir/'audit.json'),'formal admission differs')
        aud={r['task_sha256']:r['result_sha256'] for r in audit['evidence']}
        audits[fam]=dict(model=mid,audit_sha256=sha(mdir/'audit.json'),formal_gate_sha256=sha(mdir/'formal.json'))
        folder=control/'campaign/campaign/tasks'/(mid+'-b-2026112011')
        formal=read(folder/'task.json')
        fp=sha(folder/'task.json')
        original=formal['batch_size']
        ranks=2 if fam=='388' else 4
        kind=matches['per_subject'][mid]['controls']['dense_total']
        require(kind['qualified'],'dense control failed match')
        families[fam]=dict(model=mid,original_batch=original,candidate_batch=4,ranks=ranks,formal_sha256=fp,
                           control=kind['control_id'],total_parameter_relative_error=kind['relative_total_error'])
        def add(stem,kind,start,target,batch,world,**more):
            ident=stem+'-'+kind
            short=start+8192
            milestones=sorted({target,*([short] if short<=target and kind not in ('prefix','full') else [])})
            cases[ident]=dict(kind=kind,start=start,target=target,batch=batch,ranks=world,task=stem,
                              family=fam,eval_tokens=16384,milestones=milestones,**more)
            return ident
        for seed in SEEDS:
            by_stage={}
            for group in ('selection_a2','confirmation'):
                entry=next(r for r in selections[mid][group] if read(r['task_path'])['seed']==seed)
                t,result=read(entry['task_path']),read(entry['result_path'])
                result_sha=sha(Path(entry['result_path']))
                require(aud.get(sha(Path(entry['task_path'])))==result_sha and
                        w.contract(t,'npu')==w.contract({**formal,'seed':seed},'npu')
                        and t['source_identity']==formal['source_identity'] and result['status']=='completed',
                        'archived arm differs from formal recipe')
                cp=result['checkpoint']
                by_stage[group]=(t,result,dict(task_id=t['id'],sha256=cp['sha256'],path=str(local_object(cp['sha256']))),result_sha)
            initial,ending=by_stage['selection_a2'],by_stage['confirmation']
            parent=initial[2]
            a=w._read_checkpoint(Path(parent['path']),parent['sha256'])
            b=w._read_checkpoint(Path(ending[2]['path']),ending[2]['sha256'])
            for cp,record,tokens in ((a,initial,MI),(b,ending,2*MI)):
                w.validate_checkpoint(cp,record[0],'npu')
                require(cp['tokens']==tokens and cp['stream']['cursor']==formal['stream_chunks']*formal['sequence_length'],
                        'reference checkpoint is not a natural stream boundary')
            # Reproduce the complete ordered document draws of the archived baseline independently.
            rng=np.random.default_rng()
            rng.bit_generator.state=a['stream']['rng']
            length=formal['sequence_length']*formal['stream_chunks']
            chain='00'*32
            for _ in range(MI//(length*original)):
                blocks=store.sample_batch('train',original,length,rng)
                chain=block_chain(chain,blocks)
            require(digest_tree(rng.bit_generator.state)==digest_tree(b['stream']['rng'])
                    and np.array_equal(blocks,b['stream']['block']), 'baseline document trajectory differs')
            stem=f'm{fam}-s{seed}'
            taskfile(stem,{**formal,'seed':seed,'phase':'development','allow_confirmation':False})
            ev=ending[1]['validation_final']
            require(ev['status']=='completed' and ev['split']=='selection' and ev['tokens']==16384,'bad baseline NLL')
            baselines[stem]=dict(nll=ev['nll'],tokens=2*MI,selection_tokens=16384,coverage=chain,
                                 stream_rng=digest_tree(b['stream']['rng']),parent=parent['sha256'],
                                 baseline_task=ending[0]['id'],result_sha256=ending[3])
            del a,b
            add(stem,'short',MI,MI+8192,original,1,parent=parent)
            add(stem,'candidate',MI,2*MI,4,ranks,parent=parent)
            cstem=f'c{fam}-s{seed}'
            taskfile(cstem,{**formal,'model_id':kind['control_id'],'model':kind['model'],'seed':seed,
                            'phase':'development','allow_confirmation':False})
            prefix=add(cstem,'prefix',0,MI,original,1)
            add(cstem,'baseline',MI,2*MI,original,1,prefix_case=prefix)
            add(cstem,'candidate',MI,2*MI,4,1,prefix_case=prefix)
        stem=f'm{fam}-s{formal["seed"]}'
        taskfile(stem,{**formal,'phase':'development','allow_confirmation':False})
        claim=next(c for c in state['attempts'].values() if c['fingerprint']==fp and c['row'].get('resume'))
        cp=claim['row']['resume']
        prefix=add(stem,'prefix',cp['steps']*original*formal['sequence_length'],MI,original,1,
                   parent=dict(path=str(local_object(cp['sha256'])),sha256=cp['sha256'],task_id=formal['id']),
                   conditional_full=True)
        add(stem,'full',MI,12*MI,4,ranks,prefix_case=prefix,conditional_full=True)
    write(frozen/'freeze.json',{**base.manifest,'tasks':tasks,'files':files})
    plan=dict(schema='tide-segmented-study/v1',study='r3-fork-20261129',created=time.time(),
              deadline=min(time.time()+120*3600,read(control/'payload/production.json')['deadline_unix']),
              production_sha256=sha(control/'payload/production.json'),cases=cases,tasks={k:v['fingerprint'] for k,v in tasks.items()},
              freeze_sha256=sha(frozen/'freeze.json'),audits=audits,baseline_endpoints=baselines,families=families,
              inputs={f:sha(area/f) for f in ('tide_segmented_worker.py','tide_segmented_local.sh','tide_portable.py',
                      'benchmark_tide_data_parallel.py','control-matching.json')},
              seeds=list(SEEDS),nll_margin=0.02,full_slots=1,full_priority=['388','475'],wall_hours=72)
    write(area/'plan.json',plan)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--area',type=Path,required=True)
    cli.add_argument('--control',type=Path,required=True)
    cli.add_argument('--native',type=Path,required=True)
    args=cli.parse_args()
    prepare(args.area.resolve(),args.control.resolve(),args.native.resolve())
