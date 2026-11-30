"""Archive recoverable segmented endpoints and seal the single independent B confirmation list."""
from collections import Counter
import base64
from email.utils import formatdate
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from urllib.parse import quote

from tide_calibration_plan import FORMAL, SCREEN, FOLLOW, digest, pairs, raw
from tide_cloud_allocation import PREFIX, object_key
from tide_cloud_results import readback
from tide_portable import read, require, sha, write


def immutable(path,value):
    if path.is_file():require(read(path)==value,'immutable record changed: '+path.name)
    else:write(path,value)


def archive_record(store,key,path,value):
    """A visible local receipt means that the small immutable OBS record was read back."""
    body=raw(value)
    store.put_bytes(key,body)
    require(store.get_bytes(key)==body,'archived receipt differs: '+path.name)
    immutable(path,value)


def upload_grant(region,checksum):
    from tide_cloud_blobs import validate
    validate(checksum,0)
    require(region.side=='guiyang','unexpected training region')
    path='/'+quote(region.full_key(object_key(checksum)),safe='/~')
    date=formatdate(usegmt=True)
    headers={'date':date,'content-type':'application/octet-stream','x-obs-forbid-overwrite':'true','x-obs-meta-sha256':checksum}
    extra=''.join(k+':'+headers[k]+'\n' for k in sorted(headers) if k.startswith('x-obs-'))
    signed='\n'.join(('PUT','',headers['content-type'],date,extra+'/'+region.bucket+path))
    _,public,secret=region.credentials
    headers['authorization']='OBS '+public+':'+base64.b64encode(hmac.digest(secret.encode(),signed.encode(),'sha1')).decode()
    return dict(host=region.host,path=path,headers=headers)


def publish(ctl,node,h,case,limit,rec):
    if node.get('local'):
        return ctl.local.publish(h,case,limit,rec)
    hashes=[r['sha256'] for r in rec['checkpoints']]
    grants={v:upload_grant(ctl.region,v) for v in hashes if not ctl.region.head(object_key(v))}
    result=ctl.artifact_rpc(node,{'action':'publish','binding':h,'case':case,'limit':limit,'grants':grants},h)
    require(result['plan']==rec['plan'] and result['checkpoint_sha256']==hashes and set(result['files'])==set(hashes),'wrong exported rank set')
    for checksum,item in result['files'].items():
        key=object_key(checksum)
        regional=ctl.control/'regional-objects'/(checksum+'.json')
        if not regional.is_file():
            observed=readback(ctl.region,key,checksum,item['size'],node)
            record=dict(schema='tide-segmented-checkpoint/v1',sha256=checksum,verified_sha256=checksum,size=item['size'],
                        etag=observed['etag'],version=observed.get('version'),verified_unix=time.time(),uri=ctl.region.uri(key),
                        producer={'model_binding':h,'case':case,'plan':rec['plan'],'limit':limit})
            write(regional,record)
        require(read(regional)['verified_sha256']==checksum,'regional digest has no readback')
    location=ctl.area/'published'/h/(case+'@'+str(limit)+'.json')
    plan=result['model_plan'].encode()
    require(hashlib.sha256(plan).hexdigest()==rec['plan'] and json.loads(result['records']['resume.json'])['ranks']==rec['checkpoints'],
            'native plan or per-rank recovery records changed')
    base=PREFIX+'/segmented/20261130/'
    ctl.east.put_bytes(base+'model-plans/'+h+'.json',plan)
    archive_record(ctl.east,base+'rank-records/'+h+'/'+location.name,ctl.area/'rank-records'/h/location.name,
                   dict(binding=h,plan=rec['plan'],case=case,tokens=limit,records=result['records']))
    archive_record(ctl.east,PREFIX+'/segmented/20261130/endpoints/'+h+'/'+location.name,location,
                   dict(binding=h,case=case,tokens=limit,plan=rec['plan'],hashes=hashes,endpoint=rec))


def seal_cohort(root,index,decisions,endpoints,manifest_sha,audit_sha):
    manifest=read(root/'model-manifest.json');report=read(root/'stage-a-report.json');catalog=read(root/'control-catalog.json')
    subjects={m['id'] for m in manifest['subjects']};controls={m['id'] for m in catalog['models']};all_models=subjects|controls
    roles={(m['subject_id'],m['kind']) for m in catalog['matches']}
    require(report['status']=='passed' and len(subjects)==344 and len(catalog['matches'])==1032 and
            roles=={(s,k) for s in subjects for k in ('dense_total','dense_active','moe_joint')} and
            {m['control_id'] for m in catalog['matches']}==controls and
            {m['id'] for m in manifest['models']}==all_models and not subjects&controls,'incomplete final catalog')
    entries={}
    for mid in sorted(all_models):
        row=index.get(mid,{})
        if not row.get('formal'):return None
        h=row['binding'];d=decisions.get(h)
        if not d:return None
        name=f"s2-g{d['batch']}r{d['ranks']}";rec=endpoints.get(h,{}).get(name+'@'+str(FORMAL))
        if not rec:return None
        require(rec['model']==mid and rec['seed']==2026112011 and rec['tokens']==FORMAL and rec['selection_tokens']==16384 and
                math.isfinite(rec['nll']) and rec['nll']>=0 and rec['batch']==d['batch'] and rec['world']==d['ranks'] and
                len(rec['checkpoints'])==d['ranks'] and d['model_binding']==h,'wrong frozen formal result')
        entries[mid]=dict(binding=h,plan=rec['plan'],case=name,seed=rec['seed'],tokens=rec['tokens'],
                          checkpoint_sha256=[r['sha256'] for r in rec['checkpoints']],selection_nll=rec['nll'],
                          old_formal_sha256=d['old_formal_sha256'],decision_sha256=digest(d))
    return dict(schema='tide-segmented-confirmation-list/v1',stage_a_status='passed',stage_a_report_sha256=audit_sha,
                model_manifest_sha256=manifest_sha,control_catalog_sha256=sha(root/'control-catalog.json'),
                relation_count=1032,matched_controls=len(controls),repeat_status='cancelled',models=entries)


def control_order(ctl,rows):
    root=ctl.control/'campaign/campaign';path=root/'control-catalog.json';final=path.is_file()
    near=read(path if final else root/'early-control-full.json');e=ctl.state['endpoints'];d=ctl.state['decisions']
    values={}
    for mid,row in rows.items():
        if mid in ctl.state.get('model_review',{}):continue
        dev=row.get('development_binding',row['binding']);ends=e.get(dev)
        if not ends:continue
        spec=ctl.spec(dev);rule=d.get(row['binding'],{})
        for limit in (SCREEN,FOLLOW):
            for i in (0,1):
                group=pairs(spec,ends,limit,i)
                if group:
                    picked=next((v for v in group if v['batch']==rule.get('batch') and v['ranks']==rule.get('ranks')),None)
                    value=picked or max(group,key=lambda v:v['candidate_rate'])
                    if rule.get('batch')==spec['original_batch']:
                        value={**value,'batch':rule['batch'],'ranks':1,'candidate_nll':value['baseline_nll']}
                    values[mid,limit,i]=value
    comparisons=[]
    for m in near['matches']:
        mid,ctrl=m['subject_id'],m['control_id']
        for limit in (SCREEN,FOLLOW):
            for i in (0,1):
                a,b=values.get((mid,limit,i)),values.get((ctrl,limit,i))
                if not a or not b:continue
                before=a['baseline_nll']-b['baseline_nll'];after=a['candidate_nll']-b['candidate_nll']
                comparisons.append(dict(subject=mid,control=ctrl,kind=m['kind'],seed=a['seed'],tokens=limit,
                                        subject_batch=a['batch'],subject_ranks=a['ranks'],control_batch=b['batch'],control_ranks=b['ranks'],
                                        original_gap=before,switched_gap=after,reversal=before*after<0))
    return dict(final_matching=final,rows=comparisons)


def persistent_reversals(records):
    """Attribute a rank reversal only when both seeds compare exactly the same configurations."""
    votes={}
    for r in records:
        if not r['reversal'] or 'subject_batch' not in r:continue
        subject=(r['subject'],r['tokens'],r['subject_batch'],r['subject_ranks'])
        control=(r['control'],r['tokens'],r['control_batch'],r['control_ranks'])
        votes.setdefault((subject,control,r['original_gap']>0),set()).add(r['seed'])
    return {option for (s,c,_),seeds in votes.items() if seeds=={2026112001,2026112002} for option in (s,c)}


def compare_formals(ctl,rows):
    ledger=ctl.state;comparisons=ledger.setdefault('formal_comparisons',{})
    complete=[]
    for mid,row in rows.items():
        h=row['binding'];rule=ledger['decisions'].get(h)
        if not rule or mid in comparisons:continue
        name=f"s2-g{rule['batch']}r{rule['ranks']}@{FORMAL}"
        new=ledger['endpoints'].get(h,{}).get(name)
        if new:complete.append((mid,h,new,rule))
    if not complete:return
    accepted=read(ctl.control/'state.json')['accepted']
    for mid,h,new,rule in complete:
        fp=rule['old_formal_sha256'];old=accepted.get(fp)
        if not old or old.get('runq_status')!='completed':continue
        task=read(old['task_path']);rec=read(old['result_path']);ev=rec['validation_final']
        require(sha(old['task_path'])==fp==rec['task_sha256'] and rec['phase']=='b' and rec['status']=='completed'
                and sha(old['result_path'])==read(old['receipt_path'])['artifacts']['result.json']['sha256']
                and rec['model_id']==mid==new['model'] and rec['source_identity']==task['source_identity']
                and task['seed']==new['seed']==2026112011 and task['target_tokens']==rec['training']['tokens']==new['tokens']==FORMAL
                and ev['status']=='completed' and ev['split']=='selection' and ev['tokens']==new['selection_tokens']==16384,
                'unaligned original formal endpoint '+mid)
        comparisons[mid]=dict(model=mid,seed=new['seed'],old_task=fp,old_result=sha(old['result_path']),
            source=ctl.spec(h)['source'],old_backend=task['device'].split(':')[0],old_batch=task['batch_size'],
            new_batch=rule['batch'],ranks=rule['ranks'],old_nll=ev['nll'],new_nll=new['nll'],delta_nll=new['nll']-ev['nll'],
            selection_tokens=ev['tokens'],tokens=FORMAL,old_initial=rec['initialization']['parameter_sha256'])


def advance(ctl,rows,status):
    ledger=ctl.state;area=ctl.area;root=ctl.control/'campaign/campaign';nodes=ctl.nodes
    if not nodes:return
    if ledger['endpoints']:
        ledger['control_order']=control_order(ctl,rows)
        compare_formals(ctl,rows)
    in_flight=sum(k.startswith('product:') for k in ctl.futures)
    for h,points in ledger['endpoints'].items():
        for entry,rec in points.items():
            if in_flight>=2:break
            case,limit=entry.split('@');limit=int(limit);ticket='product:'+h+'/'+entry
            if all((area/group/h/(entry+'.json')).is_file() for group in ('published','rank-records')) or ticket in ctl.futures:continue
            node=nodes.get(rec['runq'][0]['job']) or next(iter(nodes.values()))
            ctl.futures[ticket]=ctl.pool.submit(publish,ctl,node,h,case,limit,rec);in_flight+=1
    if not (root/'stage-a-report.json').exists():return
    seal_file=area/'confirmation-list.json'
    if not seal_file.exists():
        pending=seal_cohort(root,rows,ledger['decisions'],ledger['endpoints'],sha(root/'model-manifest.json'),sha(root/'stage-a-report.json'))
        if not pending:return
        source=Path(__file__).with_name('tide_calibration_products.py')
        checksum=sha(source);path=area/'held-workers'/(checksum+'.py')
        from tide_calibration_node import install
        install(path,source.read_bytes())
        ctl.east.put_file(PREFIX+'/segmented/20261130/held-workers/'+path.name,path,sha256=checksum)
        pending['confirmation_worker_sha256']=checksum
        archive_record(ctl.east,PREFIX+'/segmented/20261130/confirmation-lists/'+digest(pending)+'.json',seal_file,pending)
    seal=read(seal_file);binding=digest(seal);entries=seal['models'];work=ledger.setdefault('confirmation_work',{});results=ledger.setdefault('confirmation_results',{})
    queues={n:{q['key']:q for q in v['queue']['tasks']} for n,v in nodes.items()};loads=Counter(x['job'] for m,x in work.items() if m not in results)
    for mid,r in entries.items():
        if mid in results:continue
        x=work.get(mid);generation=1;excluded=None
        if x:
            q=queues.get(x['job'],{}).get(x['key']) or {};x['state']=q.get('state',x.get('state','submitted'))
            gone=status['nodes'].get(x['job'],{}).get('terminal')
            if (q.get('state') in ('failed','blocked','cancelled','unconfirmed') or gone) and x.get('generation',1)<3 and not (area/'held-results'/(mid+'.json')).is_file():
                excluded=x['job'];generation=x.get('generation',1)+1
                ledger.setdefault('confirmation_retries',[]).append(dict(x));loads[x['job']]-=1;del work[mid];x=None
        if not x:
            names=sorted(nodes,key=lambda n:(loads[n]>=16,n==excluded,loads[n],n))
            if not names or loads[names[0]]>=16:continue
            n=names[0];work[mid]=dict(key=f"sc30-held-{binding[:12]}-{r['binding'][:16]}-g{generation}",job=n,at=time.time(),generation=generation)
            loads[n]+=1
    ctl.save()
    for n,node in nodes.items():
        ticket='held:'+n
        if ticket in ctl.futures:continue
        batch={m:x for m,x in work.items() if x['job']==n and m not in results and x.get('state') not in ('failed','blocked','cancelled','unconfirmed')}
        batch=dict(sorted(batch.items(),key=lambda kv:kv[1].get('polled',0))[:8])
        if not batch:continue
        bundle=ctl.spec(entries[next(iter(batch))]['binding'])['bundle']
        batch={mid:x for mid,x in batch.items() if ctl.spec(entries[mid]['binding'])['bundle']==bundle}
        def transfer(node=node,items={m:dict(x) for m,x in batch.items()}):
            response=ctl.artifact_rpc(node,dict(action='submit_confirmation',seal=seal,seal_sha=binding,items=items),entries[next(iter(items))]['binding'])
            for mid,answer in response.items():
                if 'result' not in answer:continue
                rec=answer['result'];entry=entries[mid];ev=rec['confirmation']
                require(rec['seal']==binding and rec['binding']==entry['binding'] and rec['model']==mid and rec['seed']==2026112011
                        and rec['training_tokens']==0 and rec['parent']==entry['checkpoint_sha256'][0] and ev['status']=='completed'
                        and ev['split']=='confirmation' and ev['tokens']==131072 and math.isfinite(ev['nll'])
                        and rec['coverage']==ctl.state['endpoints'][entry['binding']][entry['case']+'@'+str(FORMAL)]['coverage']
                        and rec['causality']['within_tolerance'] and rec['finite_parameters'],'invalid held-out receipt')
                target=area/'held-results'/(mid+'.json')
                archive_record(ctl.east,PREFIX+'/segmented/20261130/confirmation/'+binding+'/'+mid+'.json',target,rec)
            return response
        for mid in batch:work[mid]['polled']=time.time()
        ctl.futures[ticket]=ctl.pool.submit(transfer)
    for mid,entry in entries.items():
        file=area/'held-results'/(mid+'.json')
        if file.exists() and mid not in results:
            rec=read(file);key=rec['queue_key']
            q=queues.get(rec['job'],{}).get(key,{})
            if q.get('state')=='completed' and str(q.get('id'))==str(rec['runq']) and key.startswith('sc30-held-'+binding[:12]+'-'+entry['binding'][:16]+'-g'):
                results[mid]=dict(sha256=sha(file),nll=rec['confirmation']['nll'],tokens=131072)
    if set(results)!=set(entries):return
    if any(not x.get('terminal') for x in ledger['claims'].values()):return
    hashes=set()
    for h,points in ledger['endpoints'].items():
        for name,record in points.items():
            if not (area/'published'/h/(name+'.json')).is_file():return
            hashes.update(r['sha256'] for r in record['checkpoints'])
    if not all((ctl.control/'east-objects'/(h+'.json')).is_file() for h in hashes):return
    if any(p.stem not in ctl.proved for p in (area/'specs').glob('*.json')):return
    final=dict(schema='tide-r3-segmented-final/v1',production_sha256=ctl.cfg['production'],model_manifest_sha256=seal['model_manifest_sha256'],
               stage_a_report_sha256=seal['stage_a_report_sha256'],confirmation_list_sha256=binding,formal=len(entries),
               confirmed=len(results),matched_controls=seal['matched_controls'],repeats=0,results=results,
               original_formal_comparisons=ledger.get('formal_comparisons',{}))
    archive_record(ctl.east,PREFIX+'/segmented/20261130/final.json',area/'final.json',final)
    immutable(root/'segmented-final.json',dict(sha256=sha(area/'final.json'),path=str(area/'final.json')))
