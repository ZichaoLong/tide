"""Prepare per-model scheduling rows from the new R3 study's actual rank receipts."""
from collections import Counter, defaultdict
from pathlib import Path
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL, pairs
from tide_portable import read


def stage_a_checkpoint(control,status):
    root=control/'campaign/campaign';final=root/'control-catalog.json'
    catalog=read(final if final.exists() else root/'early-control-full.json')
    selected={m['id'] for m in catalog['models']}
    pending=read(control/'completion-plan.json')
    tasks=[t for t in pending['tasks'] if t['phase'] in ('preflight','init','a1','a2','a3')]
    subjects=[{k:t.get(k) for k in ('model','phase','id','state','remaining_tokens','hours','finish_hours','site','speed_source')}
              for t in tasks if not t['model'].startswith('control-') and t['state'] not in ('accepted','completed')]
    phases=defaultdict(Counter)
    for x in read(control/'state.json')['attempts'].values():
        r=x['row']
        if r['id'].startswith('control-') and r['phase'] in ('preflight','init','a1','a2','a3'):
            phases[r['phase']][x['status']]+=1
    est=[t['finish_hours'] for t in subjects if t['finish_hours'] is not None]
    return dict(phase=status['phase'],selected_subjects=status['selected_subjects'],subject_tail=subjects,
                subject_last_priced_hours=max(est,default=0),forecast_at=pending['at'],pending_candidates=status['pending_candidates'],
                controls=len(selected),relations=len(catalog['matches']),final_matching=final.is_file(),control_attempts=dict(phases),
                final_controls_selected=status['selected_controls'],audit=(root/'stage-a-report.json').is_file())


def rows(area, status):
    if not (area/'status.json').is_file():return [],{}
    index=read(area/'models.json');ledger=read(area/'dispatch.json');summary=read(area/'status.json')
    history=defaultdict(list);cases=[];comparisons=[];comparison_by_model={};lengths=Counter();states=Counter()
    for x in ledger['claims'].values():history[x['binding'],x['case'],x['until']].append(x)
    usage={};projections=[]
    for name,node in status['nodes'].items():
        for w in (node.get('queue') or {}).get('workers',[]):
            for card in w.get('cards',{}).values():
                for chip in card['chips'].values():
                    for proc in chip.get('processes') or []:
                        unit=proc.get('unit') or '';suffix=unit.removesuffix('.service').split('-')
                        if len(suffix)>=4 and suffix[-2].isdigit():
                            key=name,int(suffix[-2]);usage[key]=usage.get(key,0)+proc.get('bytes',0)
    for mid,m in index.items():
        h=m['binding'];dev=m.get('development_binding',h);decision=ledger['decisions'].get(h) or {}
        model_start=len(cases)
        for owner in dict.fromkeys((h,dev)):
            spec=read(area/'specs'/(owner+'.json'));end=ledger['endpoints'].get(owner,{})
            for limit in (SCREEN,FOLLOW):
                for i in (0,1):
                    if owner==dev:
                        for p in pairs(spec,end,limit,i):
                            comparisons.append(dict(model=mid,**p));comparison_by_model[mid,p['seed'],p['batch'],limit]=p['delta_nll']
            for case,c in spec['cases'].items():
                formal=case.startswith('s2-');seed=spec['tasks'][c['task']]['seed']
                if owner!=(h if formal else dev) or (formal and not m['formal']):continue
                if c['kind']=='formal' and (c['batch'],c['ranks'])!=(decision.get('batch'),decision.get('ranks')):continue
                limits=c['milestones'];prior=c['start']
                for limit in limits:
                    obs=end.get(f'{case}@{limit}');attempts=[];arr=sorted(history[owner,case,limit],key=lambda x:x['at']);state='conditional';done=0;site=None
                    if limit==FOLLOW and not arr and not obs:continue
                    for x in arr:
                        q=x.get('queue',[]);progress=x.get('progress') or {};tokens=progress.get('tokens',prior)
                        elapsed=progress.get('elapsed_seconds');phase=x.get('terminal');site=x['job']
                        state='completed' if phase=='completed' else 'failed' if phase else 'running' if any(v.get('state')=='running' for v in q) or tokens>prior else 'queued' if x.get('ack') else 'claimed'
                        if phase=='moved_before_start':state='not_started'
                        if phase=='allocation_checkpoint':state='interrupted'
                        done=max(0,min(limit,tokens)-prior);rids=[v['id'] for v in q if v.get('id') is not None]
                        if phase=='allocation_checkpoint' and x.get('checkpoint_tokens') is not None:
                            done=max(0,min(limit,x['checkpoint_tokens'])-prior)
                        used=[usage[site,i] for i in rids if (site,i) in usage]
                        obsrate=obs['rate'] if obs else (tokens-c['start'])/elapsed if elapsed and tokens>c['start'] else None
                        attempts.append(dict(key=x['key'],at=progress.get('at',x['at']),site=site,state=state,
                             mode='runq '+', '.join(map(str,rids)),physical=', '.join(str(v['chip']['physical']) for v in q if v.get('chip')),
                             fromTokens=prior,toTokens=tokens,wall=obsrate if obs else None,recent=obsrate if not obs else None,
                             peakHbm=obs['peak_mib']*2**20 if obs else None,currentHbm=max(used) if used else None))
                    if obs:state='completed';done=limit-prior
                    stage=('b-prefix' if formal else 'cal-prefix') if c['kind']=='prefix' else 'b-suffix' if formal else 'cal-follow' if limit==FOLLOW else 'cal-short'
                    rate=obs['rate'] if obs else (attempts[-1].get('recent') if attempts else None)
                    cases.append(dict(id=mid+'-'+case+'-'+str(limit),model=mid,phase=stage,seed=seed,batch=c['batch'],threads=c['threads']*c['ranks'],chips=c['ranks'],
                        backend='npu',start=prior,target=limit,done=done,state=state,site=site,attempts=attempts,hbm=c['hbm_mib'],ram=c['ram_mib']*c['ranks'],
                        nll=obs['nll'] if obs else None,delta=comparison_by_model.get((mid,seed,c['batch'],limit)),
                        eta=(limit-prior-done)/rate/3600 if rate else None,estimate='calibration_observed',fp=owner,
                        path=str(area/'specs'/(owner+'.json')),parent=(c.get('parent') or {}).get('sha256') or (obs or {}).get('parent'),
                        note='原正式任务 '+str(spec['formal_sha256'] or '待最终匹配') if formal else '开发种子，同父检查点配对'))
                    if state=='running':lengths[c['ranks']]+=1
                    states[stage,state]+=1;prior=limit
            for i,seed in enumerate(spec['seed_order']):
                parent=spec['parents'].get(str(seed),{})
                if parent.get('tokens')!=MI or (owner!=(h if i==2 else dev)) or (i==2 and not m['formal']):continue
                stage='b-prefix' if i==2 else 'cal-prefix'
                cases.append(dict(id=mid+f'-s{i}-reused-prefix',model=mid,phase=stage,seed=seed,batch=spec['original_batch'],
                                  backend='npu',chips=1,start=0,target=MI,done=MI,state='completed',attempts=[],parent=parent['sha256'],
                                  note='复用已核验的同种子原 batch 1 Mi 检查点',eta=0))
                states[stage,'completed']+=1
        if m['formal'] and not decision:
            cases.append(dict(id=mid+'-segmented-formal-suffix',model=mid,phase='b-suffix',seed=2026112011,start=MI,target=FORMAL,
                              done=0,state='awaiting_dependency',backend='npu',batch=None,chips=None,threads=None,attempts=[],note='后段 batch 和芯片数待配方校准'))
        if m['formal']:
            work=ledger.get('confirmation_work',{}).get(mid,{})
            held=ledger.get('confirmation_results',{}).get(mid)
            state='completed' if held else work.get('state','queued') if work else 'awaiting_dependency'
            cases.append(dict(id=mid+'-segmented-held',model=mid,phase='b-held',seed=2026112011,start=0,target=131072,
                              done=131072 if held else 0,state=state,backend='npu',site=work.get('job'),chips=1,threads=4,
                              nll=held['nll'] if held else None,attempts=[],note='全体新正式端点封存后评估独立留出集'))
        options=[p for p in comparisons if p['model']==mid]
        if options:
            measured=defaultdict(list)
            for p in options:
                measured[p['tokens'],p['batch'],p['ranks']].append(p)
            if decision:
                offered=[(limit,b,w,v) for (limit,b,w),v in measured.items() if (b,w)==(decision['batch'],decision['ranks'])]
                if not offered:offered=[(limit,m['original'],1,[{**p,'candidate_rate':p['baseline_rate']} for p in v]) for (limit,_,_),v in measured.items()]
            else:offered=[(limit,b,w,v) for (limit,b,w),v in measured.items()]
            limit,b,w,v=max(offered,key=lambda o:(len(o[3]),o[0],min(p['candidate_rate'] for p in o[3])))
            speed=min(p['candidate_rate'] for p in v)
            suffix=next((r for r in cases[model_start:] if r['phase']=='b-suffix'),{})
            projections.append(dict(model=mid,old_remaining_hours=m.get('legacy_hours'),batch=b,ranks=w,seeds=len(v),limit=limit,
                                    frozen=bool(decision),rate=speed,suffix_hours=max(0,FORMAL-MI-suffix.get('done',0))/speed/3600))
    return cases,{**summary,'pairs':comparisons,'widths':lengths,'formalDone':states['b-suffix','completed'],
                  'formalPrefixes':states['b-prefix','completed'],'formalRunning':states['b-suffix','running'],
                  'projections':projections,'formalComparisons':list(ledger.get('formal_comparisons',{}).values()),
                  'controlOrder':ledger.get('control_order',{}),'milestones':[read(f) for f in sorted((area/'milestones').glob('*.json'))]}
