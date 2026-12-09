"""Bounded OS-placement trial. Write the recovery record before touching native TIDs."""
import argparse
import fcntl
import json
import os
import time
from collections import Counter
from pathlib import Path

from tide_portable import read, require, write
from tide_a3_chip_trial import rq

from tide_a3_handoff_study import CONTROL

boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()

def thread_stat(tid):
    fields=(Path('/proc')/str(tid)/'stat').read_text().rsplit(')',1)[1].split()
    return int(fields[19]),int(fields[11])+int(fields[12])

def mask(tid):
    return sorted(os.sched_getaffinity(tid))

def cores():
    d={}
    for line in Path('/proc/stat').read_text().splitlines():
        k,*vals=line.split()
        if k.startswith('cpu') and k[3:].isdigit():
            a=list(map(int,vals))
            d[int(k[3:])]=(sum(a[:8]),sum(a[3:5]))
    return d

def interval(first,last):
    return dict(from_step=first['step'],step=last['step'],from_time=first['time_unix'],at=last['time_unix'],
                tokens=last['tokens']-first['tokens'],seconds=last['time_unix']-first['time_unix'],
                rate=(last['tokens']-first['tokens'])/(last['time_unix']-first['time_unix']))

def steps(path):
    with Path(path).open('rb') as src:
        start=max(0,src.seek(0,2)-131072)
        src.seek(start)
        if start: src.readline()
        return [json.loads(x) for x in src.read().split(b'\n')[:-1][-80:] if x]

def validate(z):
    j=rq('show',z['id'])
    require(j['job_key']==z['attempt'] and j['state']=='running' and j['pid']==z['pid']
            and thread_stat(z['pid'])[0]==z['ticks'] and boot==z['boot'],'native worker identity changed')

def plan(area,jobs,exclude):
    planfile=area/'plan.json'
    if planfile.exists():
        require(sorted(v['id'] for v in read(planfile)['seeds'].values())==sorted(jobs),'previous affinity trial covers different jobs')
        return
    a=cores()
    time.sleep(5)
    b=cores()
    idle={c:(b[c][1]-a[c][1])/max(1,b[c][0]-a[c][0]) for c in a}
    attempts=read(CONTROL/'state.json')['attempts']
    result={}
    taken=set(exclude)
    owners={j['id']:j for j in rq('status')['jobs'] if j['id'] in jobs}
    for ident in jobs:
        j=owners[ident]
        claim=attempts[j['job_key']]
        path=CONTROL/'local-work/attempts'/claim['attempt']/'output'
        hb=read(path/'heartbeat.json')
        pid=hb['pid']
        require(j['state']=='running' and j['backend']=='cpu' and j['pid']==pid
                and claim['task']==hb['task_id'] and (Path('/proc')/str(pid)).stat().st_uid==os.getuid()
                and j['request']['threads']['cpu']==4,'wrong active project CPU worker')
        mem=Counter()
        for line in (Path('/proc')/str(pid)/'numa_maps').read_text().splitlines():
            for field in line.split():
                if field.startswith('N') and '=' in field and field[1:].split('=')[0].isdigit():
                    node,count=field[1:].split('=');mem[int(node)]+=int(count)
        node,local=mem.most_common(1)[0]
        require(local/sum(mem.values())>.70,'memory has no stable home node')
        topology=Path('/sys/devices/system/cpu')
        allowed=set(mask(pid))
        clusters={}
        for f in (Path('/sys/devices/system/node')/f'node{node}').glob('cpu[0-9]*'):
            core=int(f.name[3:])
            if core in allowed:
                cls=(topology/f.name/'topology/cluster_cpus_list').read_text().strip()
                clusters.setdefault(cls,[]).append(core)
        chosen=max((sorted(group) for group in clusters.values() if len(group)==4 and not (set(group)&taken)),key=lambda xs:sum(idle[i] for i in xs))
        taken.update(chosen)
        threads=[int(t.name) for t in (Path('/proc')/str(pid)/'task').iterdir()]
        stats={tid:thread_stat(tid) for tid in threads}
        hot=sorted(threads,key=lambda t:stats[t][1],reverse=True)[:4]
        require(pid in hot and stats[hot[-1]][1]>1000,'four CPU compute threads required')
        items=[dict(tid=tid,ticks=stats[tid][0],before=mask(tid),assigned=c) for tid,c in zip(hot,chosen)]
        log=str(path/'steps.jsonl')
        records=steps(log)
        require(len(records)>=33 and records[-1]['step']-records[-33]['step']==32,
                'need 32 consecutive optimizer intervals before changing placement')
        result[str(ident)]=dict(task=claim['task'],boot=boot,id=j['id'],pid=pid,ticks=stats[pid][0],attempt=j['job_key'],node=node,
            node_page_fraction=local/sum(mem.values()),cpus=chosen,idle=[idle[i] for i in chosen],threads=items,
            log=log,prior={str(n):interval(records[-1-n],records[-1]) for n in (8,16,32)},old_step=records[-1]['step'])
    write(planfile,dict(at=time.time(),seeds=result))

def change(area,restore,selected=()):
    for seed,z in read(area/'plan.json')['seeds'].items():
        if selected and z['id'] not in selected:
            continue
        marker=area/(seed+'-applied.json')
        restored=area/(seed+'-restored.json')
        if (restore and restored.exists()) or (not restore and marker.exists() and not restored.exists()):
            continue
        validate(z)
        for t in z['threads']:
            require((Path('/proc')/str(z['pid'])/'task'/str(t['tid'])).is_dir() and thread_stat(t['tid'])[0]==t['ticks'],
                    'thread identity changed')
            current=mask(t['tid'])
            require(current in ([t['assigned']],t['before']),'external affinity change')
        for t in z['threads']:
            target=t['before'] if restore else [t['assigned']]
            if thread_stat(t['tid'])[0]!=t['ticks']:
                raise RuntimeError('thread exited during the change; the saved plan can be replayed')
            os.sched_setaffinity(t['tid'],target)
            require(mask(t['tid'])==target,'affinity did not stick')
        write(restored if restore else marker,dict(at=time.time(),tids=[t['tid'] for t in z['threads']]))
        if not restore:
            restored.unlink(missing_ok=True)


def report(area):
    out={}
    for seed,z in read(area/'plan.json')['seeds'].items():
        records=steps(z['log'])
        start=read(area/(seed+'-applied.json'))['at']
        restored=area/(seed+'-restored.json')
        end=read(restored)['at'] if restored.is_file() else time.time()
        window=[r for r in records if start<=r['time_unix']<=end]
        out[seed]=dict(before=z['prior']['16']['rate'],steps=max(0,len(window)-1),
                       restored=restored.is_file(),after=interval(window[0],window[-1]) if len(window)>1 else None)
    return out


def review(area):
    """Decide each running worker once, using equal-length optimizer-step windows."""
    verdict=area/'decisions.json'
    with (area/'affinity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        results=read(verdict) if verdict.exists() else {}
        for label,z in read(area/'plan.json')['seeds'].items():
            if label in results:
                continue
            marker=area/(label+'-applied.json')
            if not marker.is_file():
                continue
            start=read(marker)['at']
            rows=[r for r in steps(z['log']) if r['time_unix']>=start]
            owner=rq('show',z['id'])
            if owner['state']!='running' or owner['job_key']!=z['attempt'] or owner['pid']!=z['pid']:
                results[label]=dict(id=z['id'],decision='worker_exited',at=time.time())
            elif len(rows)>=17:
                before=z['prior']['16']
                after=interval(rows[0],rows[16])
                require(after['step']-after['from_step']==16 and after['tokens']==before['tokens'],
                        'different CPU measurement windows')
                speedup=after['rate']/before['rate']
                keep=speedup>=1.02
                if not keep:
                    change(area,True,[z['id']])
                results[label]=dict(id=z['id'],decision='kept' if keep else 'restored',at=time.time(),
                                    cpus=z['cpus'],before=before,after=after,speedup=speedup)
            if label in results:
                write(verdict,results)
        return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('apply','restore','report','review'))
    parser.add_argument('area',type=Path)
    parser.add_argument('--jobs',type=int,nargs='+',default=[])
    parser.add_argument('--exclude',type=int,nargs='*',default=[])
    args=parser.parse_args()
    args.area.mkdir(mode=0o700,parents=True,exist_ok=True)
    if args.action=='review':
        print(json.dumps(review(args.area)))
        raise SystemExit(0)
    with (args.area/'affinity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.action=='apply':
            require(bool(args.jobs) and len(set(args.jobs))==len(args.jobs),'distinct job IDs required')
            plan(args.area,args.jobs,args.exclude)
            change(args.area,False)
        elif args.action=='restore':
            change(args.area,True,args.jobs)
        else:
            print(json.dumps(report(args.area)))
