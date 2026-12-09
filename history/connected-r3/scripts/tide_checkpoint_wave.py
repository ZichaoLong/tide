"""Use released project-runq chips for a finite list of original R3 trajectories."""

import argparse
from pathlib import Path
import time

from tide_cpu_handoff import relocate
from tide_portable import read, require, write


def tick(control, plan):
    state, snapshot = read(control/'state.json'), read(control/'status.json')
    require(plan['production_sha256']==state['production_sha256'], 'checkpoint wave belongs to another campaign')
    destination=snapshot['nodes'][plan['target']]
    require(destination['id']==plan['target_id'], 'checkpoint wave target changed')
    result={}
    for key in plan['attempts']:
        c=state['attempts'][key]
        fp=c['fingerprint']
        generation=int(key.rsplit('-',1)[-1])
        later=[a for a in state['attempts'].values() if a['fingerprint']==fp
               and int(a['attempt'].rsplit('-',1)[-1])>generation]
        signals=control/'relocations'/(c['job']+'-signals.json')
        signalled=signals.is_file() and key in read(signals)
        if fp in state['accepted']:
            result[key]='formal_result'
        elif later:
            # Wait for a visible successor before using a second vacancy.
            successor=max(later,key=lambda a:int(a['attempt'].rsplit('-',1)[-1]))
            tasks=(snapshot['nodes'].get(successor['job'],{}).get('queue') or {}).get('tasks',[])
            result[key]=('resumed' if any(q['key']==successor['attempt'] and q['state']=='running' for q in tasks)
                         else 'waiting_for_successor')
        elif signalled or c['status']=='interrupted':
            result[key]='waiting_for_successor'
        elif c['status']=='dispatched':
            result[key]='original_active'
        else:
            result[key]='review'
    if (not destination.get('ready') or destination.get('terminal') or time.time()-snapshot['observed_unix']>=180
            or 'waiting_for_successor' in result.values() or 'original_active' not in result.values()):
        return result
    if not any(q['key'] in plan['pilot_keys'] and q['state'] in ('completed','failed','cancelled')
               for q in destination['queue']['tasks']):
        return result
    key=next(k for k in plan['attempts'] if result[k]=='original_active')
    hbm=plan['hbm_mib']
    free=any(chip['health']=='OK' and not chip['processes'] and chip['total']-chip['used']>=hbm*2**20
             for w in destination['queue']['workers'] if not w.get('sample_error') for card in w['cards'].values()
             if card.get('process_table_observed') for chip in card['chips'].values())
    if free:
        relocate(control,plan['target'],[key],hbm)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    plan=read(args.plan)
    require(plan['attempts'] and len(set(plan['attempts']))==len(plan['attempts']), 'empty or repeated checkpoint moves')
    report=args.plan.with_name('wave-status.json')
    while time.time()<plan['until']:
        try:
            statuses=tick(args.control,plan)
            write(report,dict(at=time.time(),attempts=statuses,until=plan['until']))
            if all(v in ('resumed','formal_result','review') for v in statuses.values()):
                return
        except (ValueError, OSError, RuntimeError) as exc:
            write(report,dict(at=time.time(),issue=str(exc)[-420:],until=plan['until']))
        time.sleep(45)
    write(report,{**(read(report) if report.is_file() else {}),'closed':time.time()})


if __name__=='__main__':
    main()
