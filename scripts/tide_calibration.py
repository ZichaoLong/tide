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
from tide_cloud_allocation import MAFLOW, PREFIX, PROJECT, Store, object_key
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
sys.path.insert(0,str(release));import tide_calibration_node as node
print(json.dumps(node.main(p)))'''


def remote(node, payload, files):
    bundle={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    packet={'files':files,'bundle':bundle,'release':digest(bundle),'payload':{**payload,'job':node['name'],'id':node['id'],
            'runq':node['queue']['runq_sha256'] if 'runq_sha256' in node['queue'] else node['runq_sha256']}}
    body=base64.b64encode(zlib.compress(raw(packet)))
    cmd=['python3','-I','-B','-c',SSH_BOOT]; pin=pinned_ssh(node)
    argv=[*pin,shlex.join(cmd)] if pin else [str(MAFLOW),'job','exec','--json','--node','0','guiyang/'+node['id'],'--',*cmd]
    res=subprocess.run(argv,input=body,capture_output=True,timeout=150)
    if not pin:
        answer=json.loads(res.stdout);require(answer['job_id']==node['id'] and answer['node']==0,'wrong job result')
        code,output,err=answer['exit_code'],answer['stdout'],answer['stderr']
    else:
        code,output,err=res.returncode,res.stdout,res.stderr.decode(errors='replace')
    require(code==0,'Guiyang '+payload['action']+' '+err[-800:]);return json.loads(output)


def source_files():
    paths={k:TOOLS/k for k in FILES};paths['runtime_migration3.py']=TOOLS.parent/'pilotlab/runtime_migration3.py'
    return {k:p.read_text() for k,p in paths.items()}


def prepare(area,control):
    sys.path.insert(0,str(TOOLS.parent))
    from pilotlab.runtime_migration3 import TARGET
    files=source_files();bundle={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    root,choices,hours=catalog(control); state=read(control/'state.json');status=read(control/'status.json')
    index=read(area/'models.json') if (area/'models.json').is_file() else {}
    provisional={p.stem:read(p) for p in (root/'provisional-selections').glob('*.json')}
    models=dict(provisional);models.update(choices)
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
        if mid in index and (bool(index[mid]['formal'])==formal or not formal):continue
        if not formal and mid not in provisional:continue
        try:
            spec=bind_model(control,root,mid,choice,state,bundle,TARGET,formal);h=digest(spec)
            path=area/'specs'/(h+'.json');path.parent.mkdir(parents=True,exist_ok=True)
            if not path.is_file():path.write_bytes(raw(spec))
            require(sha(path)==h,'different immutable model specification')
            release=area/'workers'/digest(bundle);release.mkdir(parents=True,exist_ok=True)
            for k,v in files.items():
                if not (release/k).is_file():(release/k).write_text(v)
                require(sha(release/k)==bundle[k],'worker release differs')
            index[mid]=dict(binding=h,formal=formal,source=spec['source'],family=spec['model_family'],original=spec['original_batch'],
                            candidates=spec['candidates'],legacy_hours=hours.get(mid),parents={s:p['sha256'] for s,p in spec['parents'].items()},
                            predecessor=index.get(mid,{}).get('binding'))
        except (ValueError,KeyError,OSError) as e:errors[mid]=str(e)
    write(area/'models.json',index); write(area/'inventory-review.json',errors)
    return index


def board_room(node, taken, hbm, world, ram):
    queue=node['queue'];host=queue.get('host_admission') or {}
    if time.time()-queue['at']>210 or host.get('free_threads',0)<4*world or host.get('free_ram_mib',0)<ram*world:return []
    options=[]
    for w in queue['workers']:
        if w['state']!='serving' or w.get('sample_error'):continue
        for board,card in w['cards'].items():
            if int(board) in taken or not card.get('process_table_observed'):continue
            chips=[v for v in card['chips'].values() if v['health']=='OK' and isinstance(v.get('processes'),list)
                   and (v['total']-v['used'])//2**20>=hbm]
            if chips:
                v=min(chips,key=lambda v:(bool(v['processes']),v.get('core') or 0,v['used']))
                options.append((bool(v['processes']),v.get('core') or 0,v['used'],int(board)))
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


class Coordinator:
    def __init__(self,area,control):
        self.area,self.control=area,control
        self.cfg=read(area/'config.json');self.path=area/'dispatch.json';self.state=read(self.path) if self.path.exists() else {'claims':{},'decisions':{},'endpoints':{},'errors':{}}
        self.specs={};self.workers={};self.next_inventory=time.monotonic()+300;self.next_archive=0.;self.next_inputs=0.;self.next_observation=0.;self.futures={};self.proved=set();self.nodes={}
        self.pool=ThreadPoolExecutor(8);self.region=Store.named('guiyang');self.east=Store.named('east')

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

    def frontier(self,mid,row,end,decisions):
        spec=self.spec(row['binding']);results=end.get(row['binding'],{});small=spec['original_batch'];baseline=f'g{small}r1';options=[f'g{b}r{w}' for b,w in spec['candidates']]
        jobs=[];representative=mid in (M388,M475) or row['family']!='tide' or (row['legacy_hours'] or 0)>72
        def add(case,until,order):
            if case not in spec['cases'] or f'{case}@{until}' in results:return
            parent=spec['cases'][case].get('prefix_case')
            if parent and f'{parent}@{MI}' not in results:
                jobs.append((order,parent,MI));return
            jobs.append((order,case,until))
        base_order=trial_order(mid,row)
        # Cover each family early before filling identical trajectories on every slot.
        for seed in (0,1):
            for j,arm in enumerate([baseline,*options]):
                add(f's{seed}-{arm}',SCREEN,10*base_order+seed*85+j)
        pairs_short=pairs(spec,results,SCREEN,0)
        if pairs_short:
            best=max(pairs_short,key=lambda v:v['candidate_rate']); arm=f"g{best['batch']}r{best['ranks']}"
            if representative or max(v['delta_nll'] for v in pairs_short)>0:
                for i in (0,1):
                    for name in (baseline,arm):
                        case=f's{i}-{name}'
                        if f'{case}@{SCREEN}' in results:add(case,FOLLOW,80+base_order)
        if row['formal']:
            add('s2-prefix',MI,145+base_order)
            if row['binding'] not in decisions:
                stage=FOLLOW if representative or any(p['delta_nll']>0 for p in pairs_short) else SCREEN
                rule=freeze_rule(spec,results,stage)
                if rule:
                    decisions[row['binding']]={**rule,'model':mid,'old_formal_sha256':spec['formal_sha256'],
                                                'model_binding':row['binding'],'at':time.time()}
                    self.save()
            if row['binding'] in decisions:
                d=decisions[row['binding']];add(f"s2-g{d['batch']}r{d['ranks']}",FORMAL,12+base_order)
        return set(jobs)

    def tick(self):
        now=time.monotonic();self.drain()
        if now>=self.next_inventory and 'inventory' not in self.futures:
            self.futures['inventory']=self.pool.submit(prepare,self.area,self.control);self.next_inventory=now+300
        rows=read(self.area/'models.json');st=read(self.control/'status.json');cfg=self.cfg;ledger=self.state
        self.nodes={n:{**v,'runq_sha256':cfg['runq']} for n,v in st['nodes'].items() if v['ready'] and cfg['jobs'].get(n)==v['id'] and not v['terminal']}
        claims=ledger['claims'];ends=ledger['endpoints'];decisions=ledger['decisions']
        if now>=self.next_inputs and 'inputs' not in self.futures:
            self.futures['inputs']=self.pool.submit(self.inputs,rows);self.next_inputs=now+65
        active=[x for x in claims.values() if not x.get('terminal')];busy={};qstates={}
        for n,node in self.nodes.items():
            qstates[n]={r['key']:r for r in node['queue']['tasks']};busy[n]=set()
            own=[x for x in active if x['job']==n]
            for x in own:
                spec=self.spec(x['binding']);keys=[x['key']+'-r'+str(i) for i in range(len(x['boards']))]
                active_rows=[qstates[n].get(k,{}) for k in keys];x['queue']=[{k:r[k] for k in ('state','id','started','finished','chip') if k in r} for r in active_rows]
                states=[r.get('state') for r in active_rows]
                if not all(q=='running' for q in states):busy[n].update(x['boards'])
                if any(s in END-{'completed'} for s in states) or ('running' in states and any(s in (None,'queued','reserved') for s in states) and time.time()-x['at']>360):
                    x['closing']=True
                    if not any(s and s not in END for s in states) and (x.get('fault') or time.time()-x['at']>360):x['terminal']='attempt_failed';continue
                    if 'cancel:'+x['key'] not in self.futures:
                        self.futures['cancel:'+x['key']]=self.pool.submit(remote,node,{'action':'cancel','keys':[k for k,s in zip(keys,states) if s and s not in END]},self.files(x['binding']))
                if x.get('closing') or x.get('ack') or x['key'] in self.futures:continue
                if time.time()>=x.get('retry_after',0):self.send(node,x)
            if own and 'inspect:'+n not in self.futures and now>=self.next_observation:
                self.futures['inspect:'+n]=self.pool.submit(remote,node,{'action':'inspect','claims':{x['key']:{k:x[k] for k in ('binding','case','until','generation')} for x in own}},self.files(own[0]['binding']))
        if now>=self.next_observation:self.next_observation=now+24
        alljobs=[]
        for mid,row in rows.items():
            for order,case,limit in self.frontier(mid,row,ends,decisions):alljobs.append((order,-(row['legacy_hours'] or 0),mid,case,limit))
        used=sum(len(x['boards']) for x in active); width=cfg['soft_width']
        # Width expands when the critical-path A queue has no ready NPU work.
        if st['phase'] not in ('stage-a-subjects','stage-a-controls','stage-a-control-capacity') or not st['pending_candidates']:width=32
        placed=0;canaries={self.spec(x['binding'])['cases'][x['case']]['ranks'] for x in claims.values() if x.get('progress',{}).get('steps',0)>0}
        for _,_,mid,case,limit in sorted(alljobs):
            if used>=width or placed>=8:break
            row=rows[mid];h=row['binding'];spec=self.spec(h);c=spec['cases'][case];world=c['ranks']
            previous=[x for x in claims.values() if (x['binding'],x['case'],x['until'])==(h,case,limit)]
            if previous and (any(not x.get('terminal') or x.get('terminal')=='completed' for x in previous) or len(previous)>=2):continue
            if any(x['binding']==h and x['case']==case and not x.get('terminal') for x in active):continue
            if world not in canaries and any(len(x['boards'])==world for x in active):continue
            if c.get('parent') and not (self.area/'inputs'/(c['parent']['sha256']+'.json')).exists():continue
            placements=[]
            for n,node in self.nodes.items():
                boards=board_room(node,busy[n],c['hbm_mib'],world,c['ram_mib'])
                if boards:
                    chips=[v for w in node['queue']['workers'] for d in w['cards'].values() for v in d['chips'].values()]
                    idle=sum(not v['processes'] for v in chips);loads=sum(len(x['boards']) for x in active if x['job']==n)
                    slots={x['port_slot'] for x in active if x['job']==n};port=next((i for i in range(64) if i not in slots),None)
                    if port is not None:placements.append((loads-idle,not n.endswith(('car-2r','car-4')),n,boards,port))
            if not placements:continue
            _,_,n,boards,port=min(placements);gen=1+max([x['generation'] for x in claims.values() if x['binding']==h and x['case']==case] or [0]);key=key_for(h,case,limit,gen)
            claim=dict(key=key,binding=h,case=case,until=limit,model=mid,generation=gen,job=n,allocation=self.nodes[n]['id'],boards=boards,
                       port_slot=port,priority=900000 if c['kind']=='formal' else 800000,seconds=max(600,int((limit-c['start'])/35)+600),at=time.time())
            claims[key]=claim;active.append(claim);busy[n].update(boards);used+=world;placed+=1;self.save();self.send(self.nodes[n],claim)
        self.save();self.report(st,rows)

    def send(self,node,x):
        spec=self.spec(x['binding']);c=spec['cases'][x['case']];p={k:x[k] for k in ('key','binding','model','case','until','generation','job','allocation','boards','port_slot','priority','seconds','at')}
        req=dict(action='submit',spec=spec,binding=x['binding'],claim=p)
        if c.get('parent'):req['grant']=signed_get(self.region,object_key(c['parent']['sha256']))
        if c['kind']=='formal':req['decision']=self.state['decisions'][x['binding']]
        self.futures[x['key']]=self.pool.submit(remote,node,req,self.files(x['binding']))

    def drain(self):
        for name,work in list(self.futures.items()):
            if not work.done():continue
            del self.futures[name]
            try:
                data=work.result();self.state['errors'].pop(name,None)
                if name.startswith('inspect:'):
                    for key,r in data.items():
                        x=self.state['claims'][key]
                        if r['progress']:x['progress']=r['progress']
                        if r['error']:x['fault']=r['error']
                        if r['result']:
                            result=r['result'];require(result['model']==x['model'] and result['case']==x['case'] and result['tokens']==x['until'],'remote endpoint claim mismatch')
                            qs=x.get('queue',[])
                            if len(qs)!=len(x['boards']) or not all(q.get('state')=='completed' for q in qs):continue
                            require(all(str(q['id'])==str(j['id']) for q,j in zip(qs,result['runq'])),'endpoint belongs to different runq generation')
                            wall=max(q['finished'] for q in qs)-min(q['started'] for q in qs)
                            spec=self.spec(x['binding']);case=spec['cases'][x['case']];prior=self.state['endpoints'].get(x['binding'],{}).get(f"{x['case']}@{SCREEN}") if x['until']==FOLLOW else None
                            result['wall_seconds']=wall+(prior['wall_seconds'] if prior else 0);result['rate']=(x['until']-case['start'])/result['wall_seconds'];result['chip_hours']=result['wall_seconds']*len(qs)/3600
                            self.state['endpoints'].setdefault(x['binding'],{})[f"{x['case']}@{x['until']}"]=result;x['terminal']='completed'
                elif name in self.state['claims']:
                    self.state['claims'][name]['ack']=data
            except Exception as e:
                self.state['errors'][name]=str(e)[-950:]
                if name in self.state['claims']:self.state['claims'][name]['retry_after']=time.time()+45

    def report(self,status,rows):
        claims=self.state['claims'];snapshot=dict(schema='tide-calibration-status/v1',at=time.time(),started=self.cfg['started'],target=self.cfg['target'],
              production_sha256=self.cfg['production'],models=len(rows),selected_subjects=status['selected_subjects'],provisional_controls=sum(1 for _ in (self.control/'campaign/campaign/provisional-selections').glob('*.json')),
              counts=dict(Counter(x.get('terminal') or ('running' if x.get('progress') else 'submitted') for x in claims.values())),
              endpoints=sum(len(v) for v in self.state['endpoints'].values()),decisions=len(self.state['decisions']),errors=self.state['errors'])
        write(self.area/'status.json',snapshot)
        for hour in self.cfg['check_hours']:
            path=self.area/'milestones'/f'{hour}h.json'
            if time.time()>=self.cfg['started']+hour*3600 and not path.exists():
                write(path,{**snapshot,'stage_a':status['phase'],'gate_blockers':status['gate_blockers'],'budget_blockers':status['budget_blockers']})
        if time.monotonic()>=self.next_archive and 'ledger' not in self.futures:
            self.next_archive=time.monotonic()+180;self.futures['ledger']=self.pool.submit(self.archive,dict(snapshot))
    def archive(self,snapshot):
        prefix=PREFIX+'/segmented/20261130/'
        for name in ('config.json','models.json','dispatch.json','status.json','inventory-review.json'):
            data=(self.area/name).read_bytes(); self.east.put_bytes(prefix+name,data,overwrite=True)
        for p in (self.area/'milestones').glob('*.json'):self.east.put_file(prefix+'milestones/'+p.name,p)
        for x in self.state['claims'].copy().values():
            h=x['binding']
            if h not in self.proved:
                self.east.put_file(prefix+'specs/'+h+'.json',self.area/'specs'/(h+'.json'),sha256=h);self.proved.add(h)


def serve(area,control):
    area.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (area/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(area,control);ctl=Coordinator(area,control)
        while time.time()<ctl.cfg['deadline']:
            try:ctl.tick();ctl.state['errors'].pop('tick',None)
            except Exception as exc:
                import traceback
                traceback.print_exc();ctl.state['errors']['tick']=str(exc);ctl.save()
            time.sleep(8)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','serve'))
    parser.add_argument('--control',type=Path,default=ROOT/'.local/modelarts-r3/control');parser.add_argument('--area',type=Path,default=ROOT/'.local/r3-calibration-20261130')
    args=parser.parse_args();(prepare if args.action=='prepare' else serve)(args.area.resolve(),args.control.resolve())
