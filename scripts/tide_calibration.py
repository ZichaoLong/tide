"""Coordinate the R3 small-to-large batch study across existing Guiyang project queues."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import zlib

from tide_calibration_plan import FILES, MI, SCREEN, FOLLOW, FORMAL, M388, M475, bind_model, catalog, digest, freeze_rule, pairs, raw
from tide_cloud_allocation import MAFLOW, PREFIX, PROJECT, Store, consolidation_policy, object_key, stage_a_only
from tide_cloud_blobs import signed_get
from tide_cloud_submit import pinned_ssh
from tide_portable import read, require, sha, write

ROOT=Path(os.environ.get('TIDE_CLOUD_PROJECT_ROOT',Path(__file__).resolve().parents[1]))
TOOLS=Path(__file__).resolve().parent
END={'completed','failed','blocked','cancelled','unconfirmed'}
START=1796013840  # 2026-11-30 12:44 Asia/Shanghai
SSH_BOOT='''import base64,hashlib,json,os,pathlib,sys,tempfile,zlib
v=json.loads(zlib.decompress(base64.b64decode(sys.stdin.buffer.read()))); p=v['payload']
assert os.environ['MAFLOW_RUN']==p['job'] and os.environ['MAFLOW_WORKER']=='worker-0'
home=pathlib.Path(os.environ['MAFLOW_SHARED']).parent/'.tide-r3-segmented-20261130'; home.mkdir(exist_ok=True,mode=0o700)
assert home.resolve()==home and home.stat().st_uid==os.getuid() and not home.stat().st_mode&0o022
release=home/'releases'/v['release'];release.mkdir(parents=True,exist_ok=True,mode=0o700)
for name,text in v['files'].items():
 assert pathlib.Path(name).name==name and hashlib.sha256(text.encode()).hexdigest()==v['bundle'][name]
 path=release/name
 if not path.is_file():
  with tempfile.NamedTemporaryFile(dir=release,delete=False) as f:
   tmp=pathlib.Path(f.name);f.write(text.encode());f.flush()
   try:os.link(tmp,path)
   except FileExistsError:pass
   finally:tmp.unlink(missing_ok=True)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==v['bundle'][name]
sys.path.insert(0,str(release))
if p['action'].startswith('a3_handoff_'):import tide_a3_handoff_node as node
elif p['action'] in ('publish','submit_confirmation','read_confirmation','withdraw_unstarted'):import tide_calibration_products as node
elif p['action']=='submit' and p['claim'].get('coordination'):import tide_calibration_group_node as node
else:import tide_calibration_node as node
print(json.dumps(node.main(p)))'''


def remote(node, payload, files):
    bundle={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    queue_sha=(node.get('queue') or {}).get('runq_sha256')
    runq_sha=node.get('runq_sha256') or queue_sha
    require(runq_sha and (not queue_sha or queue_sha==runq_sha),'missing or inconsistent project runq identity')
    packet={'files':files,'bundle':bundle,'release':digest(bundle),'payload':{**payload,'job':node['name'],'id':node['id'],
            'runq':runq_sha}}
    body=base64.b64encode(zlib.compress(raw(packet)))
    cmd=['python3','-I','-B','-c',SSH_BOOT]; pin=pinned_ssh(node)
    argv=[*pin,shlex.join(cmd)] if pin else [str(MAFLOW),'job','exec','--json','--node','0','guiyang/'+node['id'],'--',*cmd]
    res=subprocess.run(argv,input=body,capture_output=True,timeout=600 if payload['action']=='publish' else 150)
    if not pin:
        answer=json.loads(res.stdout);require(answer['job_id']==node['id'] and answer['node']==0,'wrong job result')
        code,output,err=answer['exit_code'],answer['stdout'],answer['stderr']
    else:
        code,output,err=res.returncode,res.stdout,res.stderr.decode(errors='replace')
    require(code==0,'Guiyang '+payload['action']+' '+err[-800:]);return json.loads(output)


def source_files():
    paths={k:TOOLS/k for k in FILES};paths['runtime_migration3.py']=TOOLS.parent/'pilotlab/runtime_migration3.py'
    return {k:p.read_text() for k,p in paths.items()}


def coordination_release(area):
    from tide_calibration_node import install
    folder=area/'coordination';pointer=folder/'selection-v1.json'
    if not pointer.is_file():
        sources={'tide_calibration_group_node.py':'tide_calibration_node.py','tide_calibration_group_worker.py':'tide_segmented_worker.py'}
        payload={k:(TOOLS/v).read_bytes() for k,v in sources.items()}
        sums={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}
        for name,body in payload.items():install(folder/digest(sums)/name,body)
        install(pointer,raw(sums))
    sums=read(pointer)
    files={n:(folder/digest(sums)/n).read_text() for n in sums}
    require(all(hashlib.sha256(v.encode()).hexdigest()==sums[n] for n,v in files.items()),'coordination release changed')
    return sums,files


def early_controls(root,state):
    from pilotlab.prepare_resume3 import reference
    catalog_file=root/'early-control-full.json'
    if not catalog_file.exists():return {}
    preview=read(catalog_file);frequency=Counter(m['control_id'] for m in preview['matches'])
    paired={m['control_id'] for m in preview['matches'] if m['subject_id'] in (M388,M475)}
    choices={};seen=set()
    for model in sorted(preview['models'],key=lambda m:(-frequency[m['id']],m['id'])):
        mid=model['id'];family=model['model']['family']
        decision=root/'decisions'/(mid+'-a1.json')
        if (family in seen and mid not in paired) or not decision.is_file():continue
        top=read(decision)['selected'][0];anchors=[]
        for tid in top['tasks']:
            file=root/'tasks'/tid/'task.json';fp=sha(file);rec=state['accepted'][fp]
            entry=dict(task_path=str(file),task_sha256=fp,result_path=rec['result_path'],
                       runtime_plan=reference(rec['runtime_plan_path']),cloud_verdict=reference(rec['verdict_path']),
                       cloud_receipt=reference(rec['receipt_path']),checkpoint_path=rec['checkpoint_path'])
            if rec.get('checkpoint_receipt'):entry['checkpoint_receipt']=rec['checkpoint_receipt']
            anchors.append(entry)
        choices[mid]=dict(calibration_recipe=anchors[0],anchors=anchors,decision_sha256=sha(decision))
        seen.add(family)
    return choices


def compatible_development(old,new,choice):
    from pilotlab.worker3 import contract
    if old['source']!=new['source'] or old['candidates']!=new['candidates'] or old['model']!=new['model']:return False
    for i in (0,1):
        seed=str(old['seed_order'][i]);key=next(k for k in old['tasks'] if k.endswith('-s'+seed))
        if contract(old['tasks'][key],'npu')!=contract(new['tasks'][key],'npu'):return False
        before=old['parents'].get(seed);after=new['parents'].get(seed)
        if (before or {}).get('sha256')==(after or {}).get('sha256'):continue
        if not before or not after or before['tokens']!=MI//4 or after['tokens']!=MI:return False
        records=[read(e['task_path']) for e in choice.get('selection_a2',[])]
        if not any(t['seed']==int(seed) and t.get('resume_checkpoint_sha256')==before['sha256'] for t in records):return False
    return True


def prepare(area,control):
    sys.path.insert(0,str(TOOLS.parent))
    from pilotlab.runtime_migration3 import TARGET
    files=source_files();bundle={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    root,choices,hours=catalog(control); state=read(control/'state.json');status=read(control/'status.json')
    index=read(area/'models.json') if (area/'models.json').is_file() else {}
    provisional={p.stem:read(p) for p in (root/'provisional-selections').glob('*.json')}
    initial_controls=early_controls(root,state)
    models={**initial_controls,**provisional,**choices}
    initial=read(control/'payload/production.json');require(sha(control/'payload/production.json')==state['production_sha256'],'production input changed')
    config=area/'config.json'
    if not config.exists():
        held={k:n['id'] for k,n in status['nodes'].items() if n['ready'] and not n['terminal']}
        require(held,'no ready allocation')
        write(config,dict(schema='tide-ab-calibration/v1',production=state['production_sha256'],started=START,
              target=START+12*3600,deadline=initial['deadline_unix'],runq=initial['runq_sha256'],jobs=held,
              soft_width=24,stage_a_soft_width=32,check_hours=[2,6,9,12],switch_tokens=MI,short_endpoint=SCREEN,
              follow_endpoint=FOLLOW,formal_tokens=FORMAL,formal_seed=2026112011))
    errors={}
    for mid,choice in models.items():
        formal=(root/'model-admissions'/mid/'formal.json').is_file()
        if mid in index:
            old=index[mid]
            if old['formal'] or (not formal and (mid not in provisional or old.get('selection_sha256')==digest(choice))):continue
        if not formal and mid not in provisional and mid not in initial_controls:continue
        try:
            spec=bind_model(control,root,mid,choice,state,bundle,TARGET,formal);h=digest(spec)
            path=area/'specs'/(h+'.json');path.parent.mkdir(parents=True,exist_ok=True)
            if not path.is_file():path.write_bytes(raw(spec))
            require(sha(path)==h,'different immutable model specification')
            release=area/'workers'/digest(bundle);release.mkdir(parents=True,exist_ok=True)
            for k,v in files.items():
                if not (release/k).is_file():(release/k).write_text(v)
                require(sha(release/k)==bundle[k],'worker release differs')
            old=index.get(mid,{})
            dev=old.get('development_binding',old.get('binding'))
            reusable=dev and compatible_development(read(area/'specs'/(dev+'.json')),spec,choice)
            index[mid]=dict(binding=h,development_binding=dev if reusable else h,formal=formal,selection_sha256=digest(choice),source=spec['source'],family=spec['model_family'],original=spec['original_batch'],
                            candidates=spec['candidates'],legacy_hours=hours.get(mid),parents={s:p['sha256'] for s,p in spec['parents'].items()},
                            predecessor=index.get(mid,{}).get('binding'))
        except (ValueError,KeyError,OSError) as e:errors[mid]=str(e)
    write(area/'models.json',index); write(area/'inventory-review.json',errors)
    return index


def pending_boards(node, claims):
    """Protect a requested board until runq identifies the incumbent rank or its chip reservation."""
    queue=node['queue']
    tasks={r['key']:r for r in queue['tasks']}
    chip_holds={(r['job'],r['card']) for w in queue['workers'] for r in w.get('chip_reservations',[])
               if r.get('shared') is False and r.get('chip') is not None}
    pending=set()
    for claim in claims:
        for i,board in enumerate(claim['boards']):
            rank=tasks.get(claim['key']+'-r'+str(i),{})
            if rank.get('state')=='running':continue
            if rank.get('state')=='queued' and (rank.get('id'),board) in chip_holds:continue
            pending.add(board)
    return pending


def board_room(node, taken, hbm, world, ram, *, standby=False, measured_reservations=False):
    queue=node['queue'];host=queue.get('host_admission') or {}
    threads=host.get('free_threads',0);memory=host.get('free_ram_mib',0)
    if standby:
        # One next-in-line group may request a position behind other queued work. Runq still admits every rank.
        threads=host.get('running_free_threads',threads);memory=host.get('running_free_ram_mib',memory)
        if world==1 and host.get('limits',{}).get('threads',0)>=4:threads=max(4,threads)
    if time.time()-queue['at']>210 or threads<4*world or memory<ram*world:return []
    options=[]
    for w in queue['workers']:
        if w['state']!='serving' or w.get('sample_error'):continue
        reservations=w.get('chip_reservations',[])
        held={r['chip'] for r in reservations}
        shared_boards={r['card'] for r in reservations if r.get('shared')}
        for board,card in w['cards'].items():
            if int(board) in taken or int(board) in shared_boards or not card.get('process_table_observed'):continue
            chips=[v for v in card['chips'].values() if v['health']=='OK' and isinstance(v.get('processes'),list)
                   and (not measured_reservations or 'admissible_bytes' in v)
                   and (not held or v.get('physical') not in held)
                   and min(v['total']-v['used'],v.get('admissible_bytes',v['total']))//2**20>=hbm]
            if chips:
                v=min(chips,key=lambda v:(bool(v['processes']),v.get('core') or 0,v['used']))
                room=max(min(ch['total']-ch['used'],ch.get('admissible_bytes',ch['total'])) for ch in chips)
                # Small single-rank work occupies the tightest fitting board. Large teams need simultaneous openings.
                options.append((room if world==1 and hbm<48*1024 else -room,bool(v['processes']),v.get('core') or 0,v['used'],int(board)))
    return [o[-1] for o in sorted(options)[:world]] if len(options)>=world else []


def trial_order(mid, row):
    if mid==M475:return 0
    if mid==M388:return 1
    if row['family'] in ('transformer','moe'):return 2
    if mid.startswith('low-activity-') and (row['legacy_hours'] or 0)>72:return 3
    if mid.startswith('exchange-'):return 4
    if (row['legacy_hours'] or 0)>72:return 5
    return 6


def key_for(h,case,until,generation):
    return f'sc30-{h[:16]}-{case}-t{until}-g{generation}'


def short_formal_resume(case, request):
    return (case=='s2-prefix' and request.get('parent') is not None and
            0 < MI-request['start'] <= SCREEN-MI)


def own_progress(claim,progress):
    first=(claim.get('queue') or [{}])[0]
    return (bool(progress) and first.get('id') is not None and str(first['id'])==str(progress.get('job'))
            and progress.get('allocation')==claim['job'] and progress.get('case')==claim['case']
            and progress.get('at',0)>=claim['at'])


def calibration_load(claims, spec):
    counts=Counter();training_ranks=requested=0;chips=set()
    for x in claims.values():
        if x.get('terminal'):
            counts[x['terminal']]+=1
            continue
        world=len(x['boards']);requested+=world
        ranks=x.get('queue') or []
        states=[q.get('state') for q in ranks]
        progress=x.get('progress')
        if x.get('closing'):phase='closing'
        elif len(states)==world and all(s=='completed' for s in states):phase='checking'
        elif (len(states)==world and all(s=='running' for s in states) and own_progress(x,progress)
              and progress['tokens']>spec(x['binding'])['cases'][x['case']]['start']):
            phase='training';training_ranks+=world
            chips.update((x['allocation'],q['chip']['physical']) for q in ranks if q.get('chip'))
        else:phase='starting' if any(s in ('running','starting','reserved') for s in states) else 'submitted'
        counts[phase]+=1
    return dict(counts=dict(counts),training_chips=len(chips),training_ranks=training_ranks,
                requested_ranks=requested,reserved_chips=requested)


class Coordinator:
    local=None
    def __init__(self,area,control):
        self.area,self.control=area,control
        self.cfg=read(area/'config.json');self.path=area/'dispatch.json';self.state=read(self.path) if self.path.exists() else {'claims':{},'decisions':{},'endpoints':{},'errors':{}}
        self.consolidation=consolidation_policy(control,self.cfg['production'])
        self.specs={};self.workers={};self.next_inventory=time.monotonic()+300;self.next_archive=0.;self.next_inputs=0.;self.next_observation=0.;self.futures={};self.proved=set();self.nodes={}
        self.pool=ThreadPoolExecutor(8);self.region=Store.named('guiyang');self.east=Store.named('east')
        self.coordination,self.coordination_files=coordination_release(area)
        self.local=None
        if (control/'local-execution.json').exists():
            from tide_calibration_local import LocalCalibration
            self.local=LocalCalibration(self)

    def rank_rpc(self,node,payload,files):
        if not node.get('local'):
            return remote(node,payload,files)
        if payload['action']=='inspect':
            return self.local.inspect(payload['claims'])
        if payload['action']=='submit':
            return self.local.submit(payload)
        require(payload['action']=='cancel','unknown local calibration operation')
        from tide_local_cpu import RUNQ
        for key in payload['keys']:
            claim=self.state['claims'][key.rsplit('-r',1)[0]]
            require(claim['allocation']==node['id'] and claim['job']==node['name'],'wrong rank cancellation owner')
            subprocess.run([str(RUNQ),'--json','cancel',key],check=True,capture_output=True,timeout=30)
        return {}

    def save(self):write(self.path,self.state)
    def spec(self,h):
        if h not in self.specs:
            path=self.area/'specs'/(h+'.json');require(sha(path)==h,'model specification changed');self.specs[h]=read(path)
        return self.specs[h]
    def files(self,h):
        bundle=self.spec(h)['bundle'];key=digest(bundle)
        if key not in self.workers:
            files={n:(self.area/'workers'/key/n).read_text() for n in bundle}
            require(all(hashlib.sha256(v.encode()).hexdigest()==bundle[n] for n,v in files.items()),'frozen executables changed');self.workers[key]=files
        return self.workers[key]
    def artifact_rpc(self,node,payload,h):
        if node.get('local'):
            require(payload['action'] in ('submit_confirmation','read_confirmation'),'unexpected local artifact request')
            return self.local.confirmation(node,payload)
        path=TOOLS/'tide_calibration_products.py'
        if payload['action'] in ('submit_confirmation','read_confirmation'):
            checksum=payload['seal']['confirmation_worker_sha256']
            path=self.area/'held-workers'/(checksum+'.py')
            require(sha(path)==checksum,'frozen confirmation executable changed')
        files={**self.files(h),'tide_calibration_products.py':path.read_text()}
        return remote(node,payload,files)
    def inputs(self,rows):
        import ma_oms
        # Group cross-region transfers so one checkpoint does not consume one OMS job slot.
        request={}
        for mid in sorted(rows,key=lambda m:(trial_order(m,rows[m]),-(rows[m]['legacy_hours'] or 0),m)):
            spec=self.spec(rows[mid]['binding'])
            for parent in spec['parents'].values():
                h=parent['sha256']
                if not (self.area/'inputs'/(h+'.json')).is_file():request[h]=parent['size']
            if len(request)>=48:break
        folder=self.area/'input-transfers';folder.mkdir(parents=True,exist_ok=True)
        assigned=set();groups=[]
        for f in folder.glob('*.json'):
            entries=read(f);assigned.update(entries);groups.append((f.stem,entries))
        def inspect(item):
            h,size=item;k=object_key(h);obj=self.region.head(k)
            if obj and obj['size']==size:
                write(self.area/'inputs'/(h+'.json'),dict(sha256=h,size=size,region='guiyang',etag=obj['etag']));return None
            if h not in assigned and self.east.head(k):return h
        with ThreadPoolExecutor(8) as pool:more=[h for h in pool.map(inspect,request.items()) if h]
        if more:
            ident='tide-cal-in-'+digest(sorted(more))[:24];write(folder/(ident+'.json'),sorted(more));groups.append((ident,sorted(more)))
        for ident,hashes in groups:
            if all((self.area/'inputs'/(h+'.json')).exists() for h in hashes):continue
            keys=[object_key(h) for h in hashes];receipt=ma_oms.submit('east','guiyang',keys,project=PROJECT,operation_id=ident,hashes=dict(zip(keys,hashes)))
            ma_oms.status(receipt)

    def frontier(self,mid,row,end,decisions,representative=False,exhausted=(),ranking=()):
        dev=row.get('development_binding',row['binding']);spec=self.spec(dev);results=end.get(dev,{})
        formal=self.spec(row['binding']);small=spec['original_batch'];baseline=f'g{small}r1';options=[f'g{b}r{w}' for b,w in spec['candidates']]
        jobs=[]
        def failed(case,limit):
            parent=spec['cases'][case].get('prefix_case')
            return ((dev,case,limit) in exhausted or (dev,parent,MI) in exhausted or
                    (limit==FOLLOW and (dev,case,SCREEN) in exhausted))
        def add(case,until,order):
            table,accepted=(formal,end.get(row['binding'],{})) if case.startswith('s2-') else (spec,results)
            if case not in table['cases'] or f'{case}@{until}' in accepted:return
            parent=table['cases'][case].get('prefix_case')
            if parent and f'{parent}@{MI}' not in accepted:
                jobs.append((order,parent,MI));return
            jobs.append((order,case,until))
        base_order=trial_order(mid,row)
        if row['formal']:
            order=35+base_order if representative else 145+base_order
            if short_formal_resume('s2-prefix',formal['cases'].get('s2-prefix',{})):order=-180
            add('s2-prefix',MI,order)
            if row['binding'] in decisions:
                d=decisions[row['binding']]
                add(f"s2-g{d['batch']}r{d['ranks']}",FORMAL,-250)
                return set(jobs)
        viable=[arm for arm in options if not any(failed(f's{i}-{arm}',SCREEN) for i in (0,1))]
        baseline_failed=any(failed(f's{i}-{baseline}',SCREEN) for i in (0,1))
        # Finish both sides of a representative comparison before starting unrelated slow prefixes.
        for seed in (0,1):
            for j,arm in enumerate([baseline,*viable] if viable and not baseline_failed else []):
                order=10*base_order+seed*3+j
                if spec['cases'][f's{seed}-{arm}'].get('prefix_case') and not representative:order+=78
                add(f's{seed}-{arm}',SCREEN,order)
        def paired_all(arms,limit):
            return all(f's{i}-{arm}@{limit}' in results for i in (0,1) for arm in [baseline,*arms])
        def disputed(limit):
            return {(b,w) for b,w in spec['candidates'] if (mid,limit,b,w) in ranking}
        groups=[pairs(spec,results,SCREEN,i) for i in (0,1)]
        complete=paired_all(viable,SCREEN)
        short=freeze_rule(spec,results,SCREEN,disputed(SCREEN)) if complete else None
        extend=representative or bool(disputed(SCREEN)) or (complete and
                (not short or any(p['delta_nll']>0 for p in short['pairs'])))
        longer=[arm for arm in viable if not any(failed(f's{i}-{arm}',FOLLOW) for i in (0,1))]
        if extend and not baseline_failed and not any(failed(f's{i}-{baseline}',FOLLOW) for i in (0,1)):
            for i in (0,1):
                for arm in [baseline,*longer] if longer else []:
                    case=f's{i}-{arm}';name=case+'@'+str(SCREEN)
                    if name in results and (self.area/'published'/dev/(name+'.json')).is_file():
                        add(case,FOLLOW,25+base_order)
        if row['formal']:
            stage=FOLLOW if extend else SCREEN
            rule=None
            unavailable=baseline_failed or not viable or (extend and (not longer or any(failed(f's{i}-{baseline}',FOLLOW) for i in (0,1))))
            if unavailable:
                rule=dict(batch=small,ranks=1,pairs=groups[0]+groups[1],basis='audited_original_no_feasible_paired_alternative',calibration_endpoint=None)
            elif complete and (not extend or paired_all(longer,FOLLOW)):
                rule=freeze_rule(spec,results,stage,disputed(stage))
                if not rule:
                    observed=[p for i in (0,1) for p in pairs(spec,results,stage,i)]
                    rule=dict(batch=small,ranks=1,pairs=observed,basis='native_batch_after_paired_review',calibration_endpoint=stage)
            if rule:
                decisions[row['binding']]={**rule,'model':mid,'old_formal_sha256':formal['formal_sha256'],'development_binding':dev,
                                            'model_binding':row['binding'],'at':time.time()}
                self.save()
                add(f"s2-g{rule['batch']}r{rule['ranks']}",FORMAL,-250)
        return set(jobs)

    def tick(self):
        now=time.monotonic();self.drain()
        if now>=self.next_inventory and 'inventory' not in self.futures:
            self.futures['inventory']=self.pool.submit(prepare,self.area,self.control);self.next_inventory=now+300
        rows=read(self.area/'models.json');st=read(self.control/'status.json');cfg=self.cfg;ledger=self.state
        self.nodes={n:{**v,'runq_sha256':cfg['runq']} for n,v in st['nodes'].items() if v['ready'] and cfg['jobs'].get(n)==v['id'] and not v['terminal']}
        admitting={n:v for n,v in self.nodes.items() if not self.consolidation or self.consolidation['keep'].get(n)==v['id']}
        returning=set()
        if self.local:
            node=self.local.node()
            self.nodes=admitting={node['name']:node}
            for key,item in self.local.handoff['segments'].items():
                source=ledger['claims'][key]
                require((source['job'],source['allocation'],source['binding'],source['case'])==
                        (item['job'],item['allocation'],item['binding'],item['case']), 'different returning calibration')
                source.update(terminal='allocation_checkpoint',checkpoint_tokens=item['resume']['tokens'])
                returning.add((item['binding'],item['case'],source['until']))
        pauses=self.control/'consolidation/calibration-pauses.json'
        paused=read(pauses) if self.consolidation and pauses.exists() else {}
        claims=ledger['claims'];ends=ledger['endpoints'];decisions=ledger['decisions']
        if not self.local and now>=self.next_inputs and 'inputs' not in self.futures:
            self.futures['inputs']=self.pool.submit(self.inputs,rows);self.next_inputs=now+65
        for x in claims.values():
            if x.get('terminal')=='attempt_failed' and len(x['boards'])>1 and not own_progress(x,x.get('progress')):
                group=x.get('queue',[])
                if len(group)==len(x['boards']) and all(q.get('state') in END for q in group) and any(not q.get('started') for q in group):
                    x['terminal']='admission_incomplete'
            if not x.get('terminal') and st['nodes'].get(x['job'],{}).get('terminal'):
                x['terminal']='allocation_ended'
        active=[x for x in claims.values() if not x.get('terminal')];busy={};qstates={};waiting_nodes=set()
        for n,node in self.nodes.items():
            qstates[n]={r['key']:r for r in node['queue']['tasks']}
            own=[x for x in active if x['job']==n]
            busy[n]=pending_boards(node,own)
            for x in own:
                keys=[x['key']+'-r'+str(i) for i in range(len(x['boards']))]
                active_rows=[qstates[n].get(k,{}) for k in keys];x['queue']=[{k:r[k] for k in ('state','id','generation','started','finished','chip','reason') if k in r} for r in active_rows]
                if x.get('progress') and (x['progress'].get('at',0)<x['at'] or x['progress'].get('allocation')!=n or
                                          (active_rows[0].get('id') is not None and not own_progress(x,x['progress']))):
                    x.pop('progress',None)
                states=[r.get('state') for r in active_rows]
                evidence=paused.get(x['key'])
                if (evidence and evidence['allocation']==x['allocation'] and evidence['binding']==x['binding']
                        and all(s in END for s in states) and not all(s=='completed' for s in states)):
                    x.update(terminal='allocation_checkpoint',checkpoint_tokens=evidence['tokens'])
                    continue
                if not all(q=='running' for q in states):waiting_nodes.add(n)
                if all(r.get('state')=='cancelled' and r.get('reason')=='segmented relocation before start' and not r.get('started') for r in active_rows):
                    x['terminal']='moved_before_start';continue
                if all(r.get('state')=='queued' and r.get('id') is not None and r.get('generation') is not None for r in active_rows) and time.time()-x['at']>360:
                    self.relocate_waiting(node,x)
                if (not any(states) and x.get('submission_failures',0)>=3 and node['queue']['at']>x['at']+360
                        and x['key'] not in self.futures):
                    x['terminal']='submission_failed';continue
                if any(s in END-{'completed'} for s in states) or ('running' in states and any(s in (None,'queued','reserved') for s in states) and time.time()-x['at']>360):
                    x['closing']=True
                    if not any(s and s not in END for s in states) and (x.get('fault') or time.time()-x['at']>360):
                        x['terminal']=('admission_incomplete' if len(keys)>1 and not own_progress(x,x.get('progress')) and
                                       any(not q.get('started') for q in active_rows) else 'attempt_failed')
                        continue
                    if 'cancel:'+x['key'] not in self.futures:
                        self.futures['cancel:'+x['key']]=self.pool.submit(self.rank_rpc,node,{'action':'cancel','keys':[k for k,s in zip(keys,states) if s and s not in END]},self.files(x['binding']))
                if x.get('closing') or x.get('ack') or x['key'] in self.futures:continue
                if n in admitting and not evidence and time.time()>=x.get('retry_after',0):self.send(node,x)
            if own and 'inspect:'+n not in self.futures and now>=self.next_observation:
                self.futures['inspect:'+n]=self.pool.submit(self.rank_rpc,node,{'action':'inspect','claims':{x['key']:{k:x[k] for k in ('binding','case','until','generation')} for x in own}},self.files(own[0]['binding']))
        if now>=self.next_observation:self.next_observation=now+24
        alljobs=[];reps={};catalog=read(self.control/'campaign/campaign/control-catalog.json') if (self.control/'campaign/campaign/control-catalog.json').exists() else None
        final_controls={m['id'] for m in catalog['models']} if catalog else None
        for m,r in sorted(rows.items(),key=lambda item:(not bool(item[1]['parents'].get('2026112001')),-(item[1]['legacy_hours'] or 0),item[0])):
            group=(m if m in (M388,M475) else r['family'] if r['family']!='tide' else 'low' if m.startswith('low-activity-') else
                   'exchange' if m.startswith('exchange-') else 'fast' if 0<(r['legacy_hours'] or 0)<72 and not 'timed' in m else None)
            if group:reps.setdefault(group,m)
        match_data=catalog or read(self.control/'campaign/campaign/early-control-full.json')
        priority_models=set(reps.values())|{m['control_id'] for m in match_data['matches'] if m['subject_id'] in (M388,M475)}
        failures=Counter((x['binding'],x['case'],x['until']) for x in claims.values() if x.get('terminal') not in (None,'completed','allocation_ended','allocation_checkpoint','moved_before_start','admission_incomplete'))
        recover_groups={(x['binding'],x['case'],x['until']) for x in claims.values() if len(x['boards'])>1 and
                        (x.get('terminal')=='admission_incomplete' or (x.get('terminal')=='attempt_failed' and not x.get('coordination')))}
        exhausted={key for key,n in failures.items() if n>=2}
        from tide_calibration_finish import persistent_reversals
        ranking=persistent_reversals(ledger.get('control_order',{}).get('rows',[]))
        reviews=ledger.setdefault('model_review',{})
        for mid,row in rows.items():
            if final_controls is not None and mid.startswith('control-') and mid not in final_controls:continue
            try:
                jobs=self.frontier(mid,row,ends,decisions,mid in priority_models,exhausted,ranking)
                reviews.pop(mid,None)
            except (KeyError,ValueError) as exc:
                reviews[mid]=str(exc);continue
            for order,case,limit in jobs:
                owner=row['binding'] if case.startswith('s2-') else row.get('development_binding',row['binding'])
                if case.startswith('s2-') and (owner,case,limit) in exhausted:
                    reviews[mid]='formal trajectory requires recovery: '+case
                if (owner,case,limit) in recover_groups:order-=400
                if mid in priority_models:order-=75 if any(x['model']==mid for x in active) else 130
                if (owner,case,limit) in returning:order=-1000000
                alljobs.append((order,-(row['legacy_hours'] or 0),mid,case,limit))
        if self.local:
            outstanding={(x['binding'],x['case'],x['until']) for x in active}
            for h,case,limit in returning-outstanding:
                if case+'@'+str(limit) not in ends.get(h,{}):
                    alljobs.append((-1000001,0,self.spec(h)['model'],case,limit))
        used=sum(len(x['boards']) for x in active); width=cfg['soft_width']
        # Width expands when the critical-path A queue has no ready NPU work.
        capacity=sum(1 for node in admitting.values() for w in node['queue']['workers'] for c in w['cards'].values() for chip in c['chips'].values() if chip['health']=='OK')
        during_a=st['phase'].startswith('stage-a')
        if not during_a:width=capacity
        elif not st['pending_candidates']:width=max(width,capacity-cfg['stage_a_soft_width'])
        ceiling=min(capacity,max(width,capacity-cfg['stage_a_soft_width'])) if during_a else capacity
        source_claims=read(self.control/'state.json')['attempts']
        spare={}
        native_returning=False
        if self.local:
            pending={c['fingerprint'] for c in self.local.policy['native'].values() if c['backend']=='npu'}
            placed_local={c['fingerprint'] for c in source_claims.values() if c['job']==node['name']
                          and c['status'] in ('accepted','dispatched')}
            native_returning=bool(pending-placed_local)
            ceiling=used+max(node['slots'],len(returning))
        elif self.consolidation and during_a:
            from tide_cloud_controller import stage_a_chip_room
            for n,node in admitting.items():
                spare[n]=stage_a_chip_room(node,source_claims,self.consolidation['stage_a_spare_chips'])
                busy[n].update(j['chip']['board'] for j in node['queue']['tasks']
                               if j['key'].startswith('k8a3-') and j.get('chip') and j['state']=='running')
        a_chips=sum(len({q['chip']['physical'] for q in n['queue']['tasks'] if q.get('chip') and q['state']=='running' and
                    source_claims.get(q['key'],{}).get('row',{}).get('phase') in ('preflight','init','a1','a2','a3')}) for n in self.nodes.values())
        placed=0
        canaries={len(x['boards']) for x in claims.values() if x.get('progress',{}).get('tokens',0)>self.spec(x['binding'])['cases'][x['case']]['start']}
        for _,_,mid,case,limit in sorted(alljobs):
            if placed>=8 or used>=ceiling:break
            row=rows[mid];h=row['binding'] if case.startswith('s2-') else row.get('development_binding',row['binding'])
            spec=self.spec(h);c=spec['cases'][case];world=c['ranks']
            restoring=(h,case,limit) in returning
            if self.local and not restoring and (native_returning or placed+world>node['slots']):continue
            if used+world>ceiling:continue
            previous=[x for x in claims.values() if (x['binding'],x['case'],x['until'])==(h,case,limit)]
            sync_retry=world>1 and any(x.get('terminal')=='admission_incomplete' or
                                       (x.get('terminal')=='attempt_failed' and not x.get('coordination')) for x in previous)
            replacing=sync_retry or any(x.get('terminal')=='moved_before_start' for x in previous)
            native_name=case.split('-')[0]+f"-g{spec['original_batch']}r1@{SCREEN}"
            native=ends.get(h,{}).get(native_name)
            if case=='s1-prefix':native=ends.get(h,{}).get('s0-prefix@'+str(MI))
            paired_fill=(mid in priority_models and world==1 and native and c['kind'] in ('development','prefix')
                         and limit in (SCREEN,MI) and 0<native['wall_seconds']<=1800
                         and sum(bool(o.get('paired_fill')) for o in active)<2)
            warm_fill=short_formal_resume(case,c) and not any(o['case']=='s2-prefix' for o in active)
            if used+world>width and not (replacing or paired_fill or warm_fill) and (mid not in priority_models or a_chips>=cfg['stage_a_soft_width']
                                     or sum(x['model']==mid for x in active)>=(2 if mid in (M388,M475) else 1)):continue
            if (h,case,limit) in exhausted or any(x.get('terminal') in (None,'completed') for x in previous):continue
            if any(x['binding']==h and x['case']==case and not x.get('terminal') for x in active):continue
            if world not in canaries and any(len(x['boards'])==world for x in active):continue
            if not self.local and c.get('parent') and not (self.area/'inputs'/(c['parent']['sha256']+'.json')).exists():continue
            placements=[]
            for n,node in admitting.items():
                if n in spare and spare[n]<world:continue
                boards=board_room(node,busy[n],c['hbm_mib'],world,c['ram_mib'],measured_reservations=world>1)
                standby=not boards
                if standby and n not in waiting_nodes and (replacing or mid in priority_models or c['kind']=='formal'):
                    boards=board_room(node,busy[n],c['hbm_mib'],world,c['ram_mib'],standby=True,measured_reservations=world>1)
                if boards:
                    chips=[v for w in node['queue']['workers'] for d in w['cards'].values() for v in d['chips'].values()]
                    idle=sum(not v['processes'] for v in chips);loads=sum(len(x['boards']) for x in active if x['job']==n)
                    slots={x['port_slot'] for x in active if x['job']==n};port=next((i for i in range(64) if i not in slots),None)
                    last=max(previous,key=lambda x:x['generation'],default={})
                    if port is not None:placements.append((standby,bool(last.get('relocate_to') and last['relocate_to']!=n),last.get('job')==n,
                                                           loads-idle,not n.endswith(('car-2r','car-4')),n,boards,port))
            if not placements:continue
            standby,_,_,_,_,n,boards,port=min(placements);gen=1+max([x['generation'] for x in claims.values() if x['binding']==h and x['case']==case] or [0]);key=key_for(h,case,limit,gen)
            if n in spare:spare[n]-=world
            claim=dict(key=key,binding=h,case=case,until=limit,model=mid,generation=gen,job=n,allocation=self.nodes[n]['id'],boards=boards,
                       port_slot=port,priority=900000 if c['kind']=='formal' else 800000,seconds=max(600,int((limit-c['start'])/35)+600),at=time.time())
            if world>1 and not self.local:
                native=spec['bundle']['tide_segmented_worker.py']
                require(native in ('413abbbecf5a2e7538a12273aaa1a8bad1b26ca842d04832b0d0d8e06809ddd3',self.coordination['tide_calibration_group_worker.py']),
                        'unreviewed segmented trainer for collective coordination')
                claim['coordination']=self.coordination
            claim['standby']=standby
            if paired_fill:claim['paired_fill']=True
            if warm_fill:claim['short_formal_resume']=True
            claims[key]=claim;active.append(claim);busy[n].update(boards);waiting_nodes.add(n);used+=world;placed+=1;self.save();self.send(self.nodes[n],claim)
        from tide_calibration_finish import advance as advance_products
        advance_products(self,rows,st)
        self.save();self.report(st,rows)

    def relocate_waiting(self,node,x):
        if x.get('relocation_checked',0)>time.time()-120 or 'move:'+x['key'] in self.futures:return
        if any(o.get('terminal')=='moved_before_start' and (o['binding'],o['case'],o['until'])==(x['binding'],x['case'],x['until'])
               for o in self.state['claims'].values()):return
        c=self.spec(x['binding'])['cases'][x['case']]
        destinations=[]
        for n,other in self.nodes.items():
            if n==x['job'] or (self.consolidation and self.consolidation['keep'].get(n)!=other['id']):continue
            taken=pending_boards(other,(o for o in self.state['claims'].values() if not o.get('terminal') and o['job']==n))
            if board_room(other,taken,c['hbm_mib'],c['ranks'],c['ram_mib'],measured_reservations=c['ranks']>1):
                destinations.append((other['queue']['host_admission']['free_threads'],n))
        if not destinations:return
        x['relocation_checked']=time.time();x['relocate_to']=max(destinations)[1];self.save()
        payload=dict(action='withdraw_unstarted',binding=x['binding'],key=x['key'],queue=x['queue'])
        self.futures['move:'+x['key']]=self.pool.submit(self.artifact_rpc,node,payload,x['binding'])

    def send(self,node,x):
        spec=self.spec(x['binding']);c=spec['cases'][x['case']];p={k:x[k] for k in ('key','binding','model','case','until','generation','job','allocation','boards','port_slot','priority','seconds','at')}
        files=self.files(x['binding'])
        if x.get('coordination'):
            require(x['coordination']==self.coordination,'different coordination for existing generation')
            p['coordination']=x['coordination'];files={**files,**self.coordination_files}
        req=dict(action='submit',spec=spec,binding=x['binding'],claim=p)
        if c.get('parent') and not self.local:req['grant']=signed_get(self.region,object_key(c['parent']['sha256']))
        if c['kind']=='formal':req['decision']=self.state['decisions'][x['binding']]
        self.futures[x['key']]=self.pool.submit(self.rank_rpc,node,req,files)

    def drain(self):
        for name,work in list(self.futures.items()):
            if not work.done():continue
            del self.futures[name]
            try:
                data=work.result();self.state['errors'].pop(name,None)
                if name.startswith('inspect:'):
                    for key,r in data.items():
                        x=self.state['claims'][key]
                        if own_progress(x,r['progress']):x['progress']=r['progress']
                        if r['error']:x['fault']=r['error']
                        if not r['result'] and all(q.get('state')=='completed' for q in x.get('queue',[]) or [{}]):
                            if time.time()-x.setdefault('missing_endpoint_since',time.time())>240:
                                x['terminal']='missing_endpoint'
                        if r['result']:
                            result=r['result'];require(result['model']==x['model'] and result['case']==x['case'] and result['tokens']==x['until'],'remote endpoint claim mismatch')
                            qs=x.get('queue',[])
                            if len(qs)!=len(x['boards']) or not all(q.get('state')=='completed' for q in qs):continue
                            spec=self.spec(x['binding']);case=spec['cases'][x['case']];task=spec['tasks'][case['task']]
                            local=self.state['endpoints'].get(x['binding'],{})
                            prior=local.get(f"{x['case']}@{SCREEN}") if x['until']==FOLLOW else None
                            parent=(case.get('parent') or {}).get('sha256')
                            if case.get('prefix_case'):parent=local[case['prefix_case']+'@'+str(MI)]['checkpoints'][0]['sha256']
                            from tide_segmented_worker import segmented_steps
                            valid=(result['seed']==task['seed'] and result['parent']==parent and result['world']==case['ranks']==len(qs)==len(result['runq'])
                                   and result['batch']==case['batch'] and result['steps']==segmented_steps(task,case,x['until'])
                                   and result['selection_tokens']==case['eval_tokens'] and math.isfinite(result['nll']) and result['nll']>=0
                                   and all(str(q['id'])==str(j['id']) and j['job']==x['job'] and q['chip']['physical']==j['chip']
                                           for q,j in zip(qs,result['runq'])))
                            if not valid:
                                x.update(terminal='invalid_endpoint',fault='endpoint differs from bound allocation, parent, exposure or selection');continue
                            success=max(q['finished'] for q in qs)-min(q['started'] for q in qs)
                            wall=success
                            for old in self.state['claims'].values():
                                if (old['binding'],old['case'],old['until'])==(x['binding'],x['case'],x['until']) and old.get('terminal') and old['key']!=key:
                                    previous=[q for q in old.get('queue',[]) if q.get('started') and q.get('finished')]
                                    if previous:wall+=max(q['finished'] for q in previous)-min(q['started'] for q in previous)
                            result['wall_seconds']=wall+(prior['wall_seconds'] if prior else 0);result['rate']=(x['until']-case['start'])/result['wall_seconds'];result['chip_hours']=result['wall_seconds']*len(qs)/3600
                            result['successful_seconds']=success+(prior.get('successful_seconds',prior['wall_seconds']) if prior else 0)
                            result['retry_seconds']=result['wall_seconds']-result['successful_seconds']
                            if self.local and x['job']==self.local.node_name:
                                result['site']='local'
                                result['wall_seconds']=max(result['wall_seconds'],result['loop_seconds'])
                                result['rate']=(x['until']-case['start'])/result['wall_seconds']
                                result['chip_hours']=result['wall_seconds']*len(qs)/3600
                                result['retry_seconds']=result['wall_seconds']-result['successful_seconds']
                            if x.get('coordination'):result['coordination']=x['coordination']
                            self.state['endpoints'].setdefault(x['binding'],{})[f"{x['case']}@{x['until']}"]=result;x['terminal']='completed'
                elif name.startswith('move:') and data['withdrawn']:
                    self.state['claims'][name[5:]]['terminal']='moved_before_start'
                elif name in self.state['claims']:
                    self.state['claims'][name]['ack']=data
            except Exception as e:
                self.state['errors'][name]=str(e)[-950:]
                if name in self.state['claims']:
                    x=self.state['claims'][name];x['retry_after']=time.time()+45
                    x['submission_failures']=x.get('submission_failures',0)+1

    def report(self,status,rows):
        snapshot=dict(schema='tide-calibration-status/v1',at=time.time(),started=self.cfg['started'],target=self.cfg['target'],
              production_sha256=self.cfg['production'],models=len(rows),selected_subjects=status['selected_subjects'],provisional_controls=sum(1 for _ in (self.control/'campaign/campaign/provisional-selections').glob('*.json')),
              **calibration_load(self.state['claims'],self.spec),
              endpoints=sum(len(v) for v in self.state['endpoints'].values()),decisions=len(self.state['decisions']),
              held_completed=len(self.state.get('confirmation_results',{})),model_reviews=self.state.get('model_review',{}),errors=self.state['errors'])
        if self.local:snapshot['execution_site']='local'
        write(self.area/'status.json',snapshot)
        for hour in self.cfg['check_hours']:
            path=self.area/'milestones'/f'{hour}h.json'
            if time.time()>=self.cfg['started']+hour*3600 and not path.exists():
                from tide_calibration_report import stage_a_checkpoint
                write(path,{**snapshot,'stage_a':stage_a_checkpoint(self.control,status),
                            'gate_blockers':status['gate_blockers'],'budget_blockers':status['budget_blockers']})
        if time.monotonic()>=self.next_archive and 'ledger' not in self.futures:
            self.next_archive=time.monotonic()+180;self.futures['ledger']=self.pool.submit(self.archive,dict(snapshot))
    def archive(self,snapshot):
        prefix=PREFIX+'/segmented/20261130/'
        for name in ('config.json','models.json','dispatch.json','status.json','inventory-review.json'):
            data=(self.area/name).read_bytes(); self.east.put_bytes(prefix+name,data,overwrite=True)
        for p in (self.area/'milestones').glob('*.json'):self.east.put_file(prefix+'milestones/'+p.name,p)
        p=self.area/'confirmation-list.json'
        if p.is_file():self.east.put_file(prefix+p.name,p)
        for p in (self.area/'workers').glob('*/*'):
            name=p.relative_to(self.area).as_posix()
            if name not in self.proved:self.east.put_file(prefix+name,p);self.proved.add(name)
        for p in (self.area/'coordination').rglob('*'):
            name=p.relative_to(self.area).as_posix()
            if p.is_file() and name not in self.proved:self.east.put_file(prefix+name,p);self.proved.add(name)
        for name in ('campaign/campaign/early-control-full.json','cpu-thread-priorities.json'):
            if name not in self.proved:
                self.east.put_file(PREFIX+'/control/'+name,self.control/name);self.proved.add(name)
        def store_spec(p):
            self.east.put_file(prefix+'specs/'+p.name,p,sha256=p.stem)
            return p.stem
        with ThreadPoolExecutor(4) as uploader:
            self.proved.update(uploader.map(store_spec,[p for p in (self.area/'specs').glob('*.json') if p.stem not in self.proved]))


def serve(area,control):
    area.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (area/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        production=sha(control/'payload/production.json')
        if stage_a_only(control, production):
            return
        prepare(area,control);ctl=Coordinator(area,control)
        while time.time()<ctl.cfg['deadline']:
            if stage_a_only(control, production):
                return
            try:ctl.tick();ctl.state['errors'].pop('tick',None)
            except Exception as exc:
                import traceback
                traceback.print_exc();ctl.state['errors']['tick']=str(exc);ctl.save()
            if (area/'final.json').is_file() and (control/'campaign/campaign/segmented-final.json').is_file():break
            time.sleep(8)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','serve'))
    parser.add_argument('--control',type=Path,default=ROOT/'.local/modelarts-r3/control');parser.add_argument('--area',type=Path,default=ROOT/'.local/r3-calibration-20261130')
    args=parser.parse_args();(prepare if args.action=='prepare' else serve)(args.area.resolve(),args.control.resolve())
