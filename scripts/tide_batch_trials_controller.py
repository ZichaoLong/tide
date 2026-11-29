"""Dispatch the finite Guiyang batch study as individual small jobs acquire resources."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tide_portable import read, require, sha, write


SEEDS = (2026112001, 2026112002)
FORMAL_SEED = 2026112011
MI = 2**20
FULL = 12 * MI
FLOOR = FULL / (72 * 3600)
SCREEN_SECONDS = {484: {2:420,16:480,32:600,64:720,128:900},
                  387: {2:600,8:780,16:900}, 475: {2:600,4:840,8:1080}}
ORDER = [(484,2),(484,16),(387,2),(387,16),(475,4),(475,8),(484,32),
         (387,8),(475,2),(484,64),(484,128)]
DEV_BATCHES = {484:(16,32,64,128),387:(8,16)}
TERMINAL = {'Completed','Terminated','Failed','Deleted','Cancelled','Canceled','Succeeded','Stopped','Killed'}
MAFLOW = Path(shutil.which('maflow') or Path.home()/'.local/bin/maflow').resolve()
sys.path.insert(0,str(MAFLOW.parent))
from ma_locations import target_context
from ma_obs import Store
from ma_visible_cli import client, scopes
from ma_jobs import job_prefix
import ma_oms


def cli(*args):
    proc = subprocess.run([str(MAFLOW),'job',*map(str,args)],capture_output=True,text=True,timeout=75)
    if proc.returncode:
        raise RuntimeError((proc.stderr or proc.stdout)[-650:])
    return json.loads(proc.stdout)


def case(kind,family,batch,seed=2026112021):
    return f'{kind}-{family}-g{batch}-s{seed}'


def estimate(row):
    return min(row.get('post_warmup_training_tokens_per_second') or 0,
               (row.get('training') or {}).get('tokens_per_second') or 0)


def choose_batch(family, results):
    for batch in DEV_BATCHES[family]:
        row=results.get(case('screen',family,batch))
        if not row:
            return None
        if row['status']=='completed' and estimate(row)>=55:
            return batch
    return None


def compare(kind,family,batch,results,seeds=SEEDS):
    rows=[]
    for seed in seeds:
        small=results.get(case(kind,family,2,seed))
        large=results.get(case(kind,family,batch,seed))
        if not small or not large:
            return {'state':'awaiting_pairs'}
        tokens={'quality':MI,'follow':2*MI,'full':FULL}[kind]
        if not all(r['status']=='completed' and r['training']['tokens']==tokens and r['selection']['tokens']==16384
                   and r['selection']['split']=='selection' for r in (small,large)):
            return {'state':'invalid_endpoint'}
        if not small.get('initialization_sha256') or small['initialization_sha256']!=large.get('initialization_sha256'):
            return {'state':'initialization_mismatch'}
        delta=large['selection']['nll']-small['selection']['nll']
        if not math.isfinite(delta):
            return {'state':'nonfinite'}
        seconds=large.get('worker_wall_seconds')
        wall_tokens=large['training']['segment_tokens']
        if not seconds or not math.isfinite(seconds) or seconds <= 0:
            return {'state':'invalid_timing'}
        if kind=='follow':
            previous=results.get(case('quality',family,batch,seed), {})
            if (previous.get('status')!='completed' or previous.get('initialization_sha256')!=large['initialization_sha256']
                    or not previous.get('worker_wall_seconds') or previous['training']['tokens']!=MI):
                return {'state':'invalid_continuation'}
            seconds+=previous['worker_wall_seconds']
            wall_tokens+=previous['training']['segment_tokens']
        if wall_tokens!=tokens:
            return {'state':'invalid_timing'}
        rows.append({'seed':seed,'delta_nll':delta,'candidate_wall_rate':wall_tokens/seconds})
    passed=all(r['delta_nll']<=0.02 and r['candidate_wall_rate']>=FLOOR for r in rows)
    return {'state':'passed' if passed else 'outside_margin_or_time','pairs':rows}


class Study:
    def __init__(self,area):
        self.area=area
        self.config=read(area/'controller-plan.json')
        plan_path=area/self.config.get('plan_directory','native-prepared')/'study.json'
        self.plan=read(plan_path)
        self.path=area/'dispatch-state.json'
        self.api=client(next(iter(scopes('guiyang').values())))
        self.region=Store.named('guiyang')
        self.east=Store.named('east')
        self.prefix=self.config['archive_prefix']
        self.state_key=self.prefix+'/'+self.plan['study']+'/dispatch-state.json'
        if self.path.is_file():
            self.state=read(self.path)
        elif self.east.head(self.state_key):
            self.state=json.loads(self.east.get_bytes(self.state_key,max_bytes=16*2**20))
        else:
            self.state={'claims':{},'results':{},'jobs':dict(self.config['jobs']),'comparisons':{},'closing':{},'issues':{}}
        digest=sha(plan_path)
        require(self.state.setdefault('plan_sha256',digest)==digest
                and all(self.state['jobs'][k]==job for k,job in self.config['jobs'].items()),
                'study or initial platform allocation differs from the recorded claims')
        for label, spec in self.config.get('project_slots', {}).items():
            require(label not in self.config['jobs'] and spec.get('project') is True
                    and spec['keys'] and len(set(spec['keys'])) == len(spec['keys'])
                    and all(self.plan['native'][k]['kind'] == 'quality' for k in spec['keys'])
                    and spec == self.state['jobs'].setdefault(label, spec),
                    'borrowed allocation or authorized quality cases differ')

    def formal_reference(self, family):
        """Reuse a slow, already allocated original at its matching final seed and exposure."""
        key = case('full', family, 2, FORMAL_SEED)
        parent = self.plan['native'][key]['parent']
        control = Path(self.config['production_control'])
        original = read(control/'state.json')['accepted'].get(parent)
        if not original or original['runq_status'] != 'completed':
            return None
        task_path, result_path = Path(original['task_path']), Path(original['result_path'])
        raw, task = read(result_path), read(task_path)
        receipt = read(original['receipt_path'])
        require(sha(task_path) == parent == raw['task_sha256'] and
                sha(result_path) == receipt['artifacts']['result.json']['sha256'] and
                task['phase'] == 'b' and task['batch_size'] == 2 and task['seed'] == FORMAL_SEED and
                raw['status'] == 'completed' and raw['health']['eligible'] and
                raw['recovery']['checkpoint_load']['status'] == 'exact', 'invalid original formal reference')
        return {'case':key, 'status':'completed', 'reference':'existing_B_formal',
                'parent_formal_sha256':parent, 'result_sha256':sha(result_path),
                'training':raw['training'], 'selection':raw['validation_final'],
                'initialization_sha256':raw['initialization']['parameter_sha256']}

    def persist(self):
        write(self.path,self.state)
        self.east.put_bytes(self.state_key,self.path.read_bytes(),overwrite=True)

    def observe(self,item):
        label,spec=item
        raw=self.api.read('/training-jobs/'+spec['id'])
        meta,res,st=raw['metadata'],raw['spec']['resource'],raw['status']
        require(meta['id']==spec['id'] and meta['name']==spec['name'] and res['pool_id']==spec['pool_id']
                and res['node_count']==1 and res['total_accelerator_num']==spec['chips'],'platform identity or shape differs')
        started=(st.get('start_time') or 0)/1000
        node={'phase':st['phase'],'secondary_phase':st.get('secondary_phase'),'started':started,
              'elapsed_seconds':(st.get('duration') or 0)/1000,
              'deadline':started+spec['seconds'] if started else None,'accepting':False,'tasks':{}}
        if node['phase']=='Pending':
            ev=self.api.read('/training-jobs/'+spec['id']+'/events',params={'offset':0,'limit':100})
            items=ev.get('events') or []
            node['placement_events']=[{'time':e.get('time'),'message':e.get('message','')[:450]} for e in items
                                      if 'WorkloadScheduleFail' in e.get('message','') or 'position' in e.get('message','')][:4]
        elif label!='475' and node['phase']=='Running':
            q=cli('queue','status','guiyang/'+spec['id'],'--json')
            tasks=(q.get('queue') or {}).get('tasks',[])
            node.update(accepting=bool(q.get('accepting')),queue_state=q.get('state'),
                        queue_counts=dict(Counter(t['state'] for t in tasks)))
            node['tasks']={v['key']:v['state'] for v in tasks if v.get('key')}
            if spec.get('project'):
                require(q['mode']=='project' and q['job_id']==spec['id'] and q['name']==spec['name']
                        and q['runtime']['sha256']==spec['runq_sha256'], 'unexpected project runq')
                workers=(q.get('queue') or {}).get('workers', [])
                idle=sum(1 for w in workers if w['state']=='serving' and not w.get('sample_error')
                         for card in w['cards'].values() if card.get('process_table_observed')
                         for chip in card['chips'].values() if chip['health']=='OK' and not chip['processes']
                         and chip['total']-chip['used']>=spec['hbm_mib']*2**20)
                node.update(accepting=q['state']=='serving', idle_chips=idle,
                            deadline=min(q['deadline'], spec['until']))
        return label,node

    def collect(self,nodes):
        changes=False
        for key,claim in self.state['claims'].items():
            if key in self.state['results']:
                continue
            label=claim['label']
            spec=self.state['jobs'][label]
            src=job_prefix(spec['name'])+'/products/batch-trials/'+self.plan['study']+'/'+key+'.json'
            if self.region.head(src):
                body=self.region.get_bytes(src,max_bytes=2**20)
                row=json.loads(body)
                require(row['case']==key and row['release']==self.plan['study'] and row['name']==spec['name']
                        and row['task_sha256']==self.plan['native'][key]['sha256'],'wrong pilot receipt')
                dst=self.prefix+'/'+self.plan['study']+'/results/'+key+'.json'
                self.east.put_bytes(dst,body)
                require(self.east.get_bytes(dst,max_bytes=2**20)==body,'east receipt differs')
                self.state['results'][key]=row
                changes=True
            else:
                node=nodes.get(label,{})
                state=node.get('tasks',{}).get(self.plan['study']+'-'+key)
                if state in ('failed','cancelled','completed','unconfirmed') or node.get('phase') in TERMINAL:
                    first=claim.setdefault('terminal_seen',time.time())
                    if time.time()-first>=90:
                        self.state['results'][key]={'case':key,'status':'failed','exit_reason':'missing verified result',
                                                   'queue_state':state,'platform_state':node.get('phase')}
                        changes=True
        gang=self.state['jobs']['475']
        if 'gang' not in self.state and nodes.get('475',{}).get('started'):
            src=job_prefix(gang['name'])+'/products/batch-trials/gang.json'
            if self.region.head(src):
                body=self.region.get_bytes(src,max_bytes=2**20)
                row=json.loads(body)
                require(row['job']==gang['name'] and row['source']==self.plan['source'],'wrong gang receipt')
                self.east.put_bytes(self.prefix+'/gang.json',body)
                self.state['gang']=row
                changes=True
        if changes:
            self.persist()

    def archive_evidence(self):
        """Copy raw endpoints by OMS and retain the authority readback for each comparison."""
        completed = self.state.setdefault('raw_archives', {})
        attempted = self.state.setdefault('archive_attempted', {})
        pending = [(k,r) for k,r in self.state['results'].items() if r.get('archived') and k not in completed]
        if not pending:
            return True
        key,row = min(pending,key=lambda item:attempted.get(item[0],0))
        attempted[key] = time.time()
        base = job_prefix(row['name'])+'/products/batch-trials/'+self.plan['study']+'/'+key+'/'
        hashes = {base+name:v['sha256'] for name,v in sorted(row['archived'].items())
                  if name!='checkpoint.pt' or key.startswith('full-')}
        operation = 'tide-batch-evidence-'+hashlib.sha256(base.encode()).hexdigest()[:32]
        try:
            sent = ma_oms.submit('guiyang','east',list(hashes),project='tide-learning-lab-c1dd49b83311',
                                 operation_id=operation,hashes=hashes)
            verified = ma_oms.wait(sent,timeout=0)
            proof = {'oms':verified['task_id'], 'objects':[
                {'uri':self.east.uri(o['destination_key']), 'sha256':o['sha256'], 'bytes':o['size']}
                for o in verified['objects']]}
            dest = self.prefix+'/'+self.plan['study']+'/raw-archives/'+key+'.json'
            self.east.put_bytes(dest,(json.dumps(proof,sort_keys=True)+'\n').encode())
            completed[key] = proof
            self.state['issues'].pop('archive:'+key,None)
        except TimeoutError:
            pass
        except (OSError,ValueError,RuntimeError) as exc:
            self.state['issues']['archive:'+key] = str(exc)[-500:]
        return len(pending)==1 and key in completed

    def candidates(self):
        results=self.state['results']
        choices=[]
        for family,batch in ORDER:
            key=case('screen',family,batch)
            failed_smaller=any(results.get(case('screen',family,b),{}).get('status')=='failed'
                               for b in SCREEN_SECONDS[family] if b < batch)
            if not failed_smaller:
                choices.append((key,SCREEN_SECONDS[family][batch]))
        full_ready=[]
        for family in DEV_BATCHES:
            batch=self.state.setdefault('selected_batch',{}).get(str(family))
            if batch is None and results.get(case('screen',family,2),{}).get('status')=='completed':
                batch=choose_batch(family,results)
                if batch:
                    self.state['selected_batch'][str(family)]=batch
            if not batch:
                continue
            kind='quality'
            decision=compare(kind,family,batch,results)
            self.state['comparisons'][f'{kind}-{family}']=decision
            if decision['state']=='outside_margin_or_time' and all(r['delta_nll']<=0.08 for r in decision['pairs']):
                kind='follow'
                decision=compare(kind,family,batch,results)
                self.state['comparisons'][f'{kind}-{family}']=decision
            if decision['state']=='awaiting_pairs':
                for b in (2,batch):
                    rate=estimate(results[case('screen',family,b)])
                    duration=math.ceil(MI/max(rate,1)*1.15+240)
                    for seed in SEEDS:
                        choices.append((case(kind,family,b,seed),duration))
            elif decision['state']=='passed':
                full_ready.append((family,batch))
        return choices,full_ready

    def claim(self,key,label,seconds,node):
        if key in self.state['claims']:
            return
        trial=self.plan['native'][key]
        now=time.time()
        deadline=min(node['deadline']-60, now+seconds if trial['kind']=='screen' else node['deadline']-60)
        self.state['claims'][key]={'label':label,'seconds':seconds,'deadline':int(deadline),'created':now}
        self.persist()

    def submit(self,key,claim):
        spec=self.state['jobs'][claim['label']]
        if spec.get('project'):
            payload=dict(key=key, study=self.plan['study'], release=self.config['native_release'],
                         plan_sha256=self.state['plan_sha256'], task_sha256=self.plan['native'][key]['sha256'],
                         script_sha256=sha(self.area/self.config['plan_directory']/'tide_batch_trial.py'),
                         job=spec['name'], job_id=spec['id'], runq_sha256=spec['runq_sha256'],
                         seconds=claim['seconds'], deadline=claim['deadline'], hbm_mib=spec['hbm_mib'])
            program=Path(__file__).with_name('tide_batch_project_submit.py').read_text()
            response=cli('exec','--json','--node','0','guiyang/'+spec['id'],'--','python3','-I','-B','-c',
                         program,json.dumps(payload))
            require(response['job_id']==spec['id'] and response.get('node')==0 and response['exit_code']==0,
                    'project queue submission failed: '+str(response.get('stderr',''))[-400:])
            receipt=json.loads(response['stdout'])
            require(receipt['key']==self.plan['study']+'-'+key and receipt['worker']==0, 'wrong project queue receipt')
            claim['receipt']=receipt
            self.persist()
            return
        args=['queue','submit','--json','--key',self.plan['study']+'-'+key,'--backend','npu','--threads','4','--ram-mib','65536',
              '--hbm-mib','53248','--estimated-seconds',claim['seconds'],'--env','OMP_NUM_THREADS=4',
              '--env','MKL_NUM_THREADS=4','--env','OPENBLAS_NUM_THREADS=1','--env','PYTHONDONTWRITEBYTECODE=1',
              '--env','TIDE_TRIAL_DEADLINE='+str(claim['deadline']),
              'guiyang/'+spec['id'],'--','python3','-B','-u',self.config['native_release']+'/tide_batch_trial.py',key]
        claim['receipt']=cli(*args)
        self.persist()

    def open_validation(self, label, family, batch, name):
        plans = self.state.setdefault('validations', {})
        if label not in plans:
            kind = 'follow' if self.state['comparisons'].get(f'follow-{family}', {}).get('state') == 'passed' else 'quality'
            small = self.state['results'][case(kind, family, 2, SEEDS[0])]
            control_seconds = FULL * small['worker_wall_seconds'] / small['training']['segment_tokens']
            # A separate original already trains to 12 Mi with the same formal seed.
            # A simultaneous exclusive-chip reference is feasible only on the first lease and within its limit.
            plans[label] = dict(family=family, batch=batch, name=name,
                                use_original=(label != 'full' or control_seconds + 600 >= self.config['full_lease_seconds']))
            self.persist()
        if label not in self.state['jobs']:
            plan = plans[label]
            result = cli('session','open','--target','guiyang','--spec','r3-board1-car','--nodes','1',
                         '--name',plan['name'],'--runq','--for',self.config['full_lease_seconds'],'--queue','24h','--json')
            self.state['jobs'][label] = dict(id=result['id'], name=plan['name'], chips=2,
                                            seconds=self.config['full_lease_seconds'],
                                            pool_id=self.config['jobs']['484']['pool_id'])
            self.persist()

    def validations(self, ready):
        plans = self.state.setdefault('validations', {})
        if ready and 'full' not in self.state['jobs']:
            self.open_validation('full', *ready[0], self.config['full_name'])
        waiting_for_reference = False
        for label, plan in list(plans.items()):
            family, batch = plan['family'], plan['batch']
            candidate = self.state['results'].get(case('full', family, batch, FORMAL_SEED))
            baseline = case('full', family, 2, FORMAL_SEED)
            if candidate and candidate['status'] != 'completed':
                self.state['comparisons'][label] = {'state':'invalid_endpoint'}
                continue
            if candidate and plan['use_original'] and baseline not in self.state['results']:
                reference = self.formal_reference(family)
                if reference is None:
                    waiting_for_reference = True
                else:
                    self.state['results'][baseline] = reference
            self.state['comparisons'][label] = compare('full', family, batch, self.state['results'], (FORMAL_SEED,))
        if self.state['comparisons'].get('full', {}).get('state') == 'passed':
            for family, batch in ready:
                label = 'rollout-'+str(family)
                if family != plans['full']['family'] and label not in self.state['jobs']:
                    name = self.config['full_name'].removesuffix('-fullpair')+'-next-'+str(family)
                    self.open_validation(label, family, batch, name)
        return waiting_for_reference

    def recover_unplaced_pairs(self, nodes, choices):
        # Unused time from finished pilot jobs can fund one early small wave
        # and one final wave. Outstanding leases still reserve their full cost.
        jobs = self.state['jobs']
        initial = {k:j for k,j in jobs.items() if k not in self.state['validations'] and not j.get('project')}
        if not all(k in nodes for k in initial):
            return
        finished = {k for k in initial if nodes[k]['phase'] in TERMINAL}
        label = 'topup' if len(finished) == len(initial) else 'spare'
        if not finished or label in jobs:
            return
        charged = 0
        for k, job in initial.items():
            seconds = job['seconds']
            if k in finished:
                seconds = (nodes[k]['elapsed_seconds'] or seconds) if nodes[k]['started'] else 0
            elif nodes[k].get('accepting'):
                live = [c for key,c in self.state['claims'].items()
                        if c['label']==k and key not in self.state['results']]
                if len(live)<2 or min(c['created']+c['seconds'] for c in live) <= time.time()+900:
                    return
            charged += seconds * job['chips']
        room = int((self.config.get('initial_cloud_chip_hours', 47)*3600 - charged) // 2)
        candidates = [seconds for key,seconds in choices if key not in self.state['claims']
                      and self.plan['native'][key]['kind'] in ('quality','follow') and seconds+240 <= room]
        if not candidates:
            return
        # A longest-first allocation can process several shorter arms on its two chips.
        lease = min(room, max(candidates)+sum(sorted(candidates, reverse=True)[2:])+240)
        suffix = '-finish-pairs' if label=='topup' else '-spare-pairs'
        name = self.config['full_name'].removesuffix('-fullpair')+suffix
        result = cli('session','open','--target','guiyang','--spec','r3-board1-car','--nodes','1',
                     '--name',name,'--runq','--for',lease,'--queue','24h','--json')
        jobs[label] = dict(id=result['id'],name=name,chips=2,seconds=lease,pool_id=jobs['484']['pool_id'])
        self.persist()

    def dispatch_project(self,label,node,choices):
        spec=self.state['jobs'][label]
        available=node['idle_chips']
        estimates=dict(choices)
        for key in spec['keys']:
            claim=self.state['claims'].get(key)
            if claim:
                if claim['label']==label and not claim.get('receipt') and key not in self.state['results']:
                    self.submit(key,claim)
                    available-=1
                elif claim['label']==label and key not in self.state['results'] and node['tasks'].get(
                        self.plan['study']+'-'+key)!='running':
                    available-=1
            elif available>0 and key in estimates and time.time()+estimates[key]+100<node['deadline']:
                self.claim(key,label,estimates[key],node)
                self.submit(key,self.state['claims'][key])
                available-=1

    def tick(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures={label:pool.submit(self.observe,(label,spec)) for label,spec in self.state['jobs'].items()}
            nodes={}
            for label,future in futures.items():
                try:
                    _,nodes[label]=future.result()
                    self.state['issues'].pop(label,None)
                except Exception as exc:
                    self.state['issues'][label]=str(exc)[-500:]
        self.collect(nodes)
        choices,ready=self.candidates()
        reference_pending=self.validations(ready)
        for label,node in nodes.items():
            if self.state['jobs'][label].get('project') and node.get('accepting'):
                self.dispatch_project(label,node,choices)
        self.recover_unplaced_pairs(nodes,choices)
        for label,node in nodes.items():
            if self.state['jobs'][label].get('project') or not node.get('accepting') or label in self.state['closing']:
                continue
            for key,c in self.state['claims'].items():
                if c['label']==label and not c.get('receipt') and key not in self.state['results']:
                    self.submit(key,c)
            active=[k for k,c in self.state['claims'].items() if c['label']==label and k not in self.state['results']]
            remaining=node['deadline']-time.time()-100
            if label in self.state['validations']:
                plan=self.state['validations'][label]
                batches=[plan['batch']] if plan['use_original'] else [2,plan['batch']]
                wave=[(case('full',plan['family'],b,FORMAL_SEED),max(1,int(remaining)-30)) for b in batches]
            else:
                def priority(item):
                    key,seconds=item
                    t=self.plan['native'][key]
                    preferred=t['family']=={'484':484,'387':387,'robot':475}.get(label)
                    if t['kind'] != 'screen':
                        return (0, -seconds)
                    if preferred and (t['batch']==2 or t['batch'] in DEV_BATCHES.get(t['family'], ())[:1]):
                        return (-1, 0)
                    return (1, not preferred)
                wave=sorted(choices,key=priority)
            for key,seconds in wave:
                if len(active)>=2:
                    break
                if key in self.state['claims'] or int(seconds)>remaining:
                    continue
                self.claim(key,label,seconds,node)
                self.submit(key,self.state['claims'][key])
                active.append(key)
            if not active:
                idle=self.state.setdefault('idle_since',{}).setdefault(label,time.time())
                # Let paired screens on another node finish. Release surplus capacity if no fitting work appears.
                if remaining < 140 or (time.time()-idle > 900 and (
                    label in self.state['validations'] or not any(k not in self.state['results'] for k in self.state['claims'])
                    or all(self.plan['native'][k]['kind']!='screen' for k in self.state['claims'] if k not in self.state['results']))):
                    self.state['closing'][label]=cli('queue','finish','guiyang/'+self.state['jobs'][label]['id'],'--json')
            else:
                self.state.setdefault('idle_since',{}).pop(label,None)
        self.state['nodes']=nodes
        self.state['sampled']=time.time()
        self.state['issues'].pop('dispatch',None)
        archives_ready=self.archive_evidence()
        self.persist()
        report={k:self.state[k] for k in ('jobs','nodes','comparisons','issues','sampled')}
        report.update(study=self.plan['study'],validations=self.state['validations'],
                      receipts={k:v['status'] for k,v in self.state['results'].items()},
                      claims={k:v['label'] for k,v in self.state['claims'].items()})
        report['native_screens']={k:{'train_tokens_per_second':v['training']['tokens_per_second'],
                                     'post_warmup_tokens_per_second':v['post_warmup_training_tokens_per_second'],
                                     'peak_reserved_bytes':v['peak_reserved_bytes']}
                                  for k,v in self.state['results'].items() if k.startswith('screen-') and v['status']=='completed'}
        report['gang_cases']={k:{f:e[f] for f in ('status','global_training_tokens_per_second','peak_reserved_by_rank') if f in e}
                              for k,e in self.state.get('gang',{}).get('cases',{}).items()}
        write(self.area/'status.json',report)
        self.east.put_bytes(self.prefix+'/status.json',(self.area/'status.json').read_bytes(),overwrite=True)
        terminal=all(nodes.get(k,{}).get('phase') in TERMINAL for k,j in self.state['jobs'].items() if not j.get('project'))
        settled=all(k in self.state['results'] for k in self.state['claims'])
        return terminal and settled and archives_ready and not reference_pending


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--area',required=True,type=Path)
    p.add_argument('--once',action='store_true')
    a=p.parse_args()
    with (a.area/'dispatch.lock').open('a') as guard, target_context('guiyang'):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=Study(a.area)
        while time.time()<s.config['campaign_deadline']:
            try:
                if s.tick() or a.once:
                    break
            except Exception as exc:
                s.state['issues']['dispatch']=repr(exc)[-600:]
                s.persist()
                print(time.strftime('%F %T'),repr(exc),flush=True)
                if a.once:
                    raise
            time.sleep(30)


if __name__=='__main__':
    main()
