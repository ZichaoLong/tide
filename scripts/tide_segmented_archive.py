"""Seal and restore complete segmented endpoints, including each rank's private training state."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from tide_cloud_allocation import PREFIX, Store, object_key, wire
from tide_portable import ident, read, relative, require, sha, write

STUDIES=PREFIX+"/segmented/20261129"


def put_object(store,path,digest):
    key=object_key(digest)
    prior=store.head(key)
    if prior:
        require(prior['size']==path.stat().st_size, 'content-addressed object size differs')
        if prior.get('sha256')!=digest:
            store.stream(key,expected=digest,etag=prior['etag'])
        return
    store.put_file(key,path,sha256=digest)


def archive_inputs(area,store,remote):
    freeze=read(area/'frozen/freeze.json')
    plan=read(area/'plan.json')
    require(sha(area/'frozen/freeze.json')==plan['freeze_sha256'], 'wrong segmented freeze')
    files={str(Path('frozen')/k):v['sha256'] for k,v in freeze['files'].items()}
    files.update(plan['inputs'])
    files.update({'frozen/freeze.json':plan['freeze_sha256'], 'plan.json':sha(area/'plan.json')})
    for case in plan['cases'].values():
        parent=case.get('parent')
        if parent:
            files['objects/'+parent['sha256']+'.pt']=parent['sha256']
    def put(item):
        name,digest=item
        put_object(store,relative(area,name),digest)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(put,files.items()))
    index=dict(schema='tide-segmented-inputs/v1',plan=sha(area/'plan.json'),files=files)
    store.put_bytes(remote+'/inputs.json',wire(index))
    return index


def archive_endpoint(area,plan,case_id,store,remote):
    out=area/'out'/case_id
    case=plan['cases'][case_id]
    # Seal the manifest last. A partial multipart upload is never an endpoint.
    resume=read(out/'resume.json')
    require(resume['case']==case_id and resume['plan']==sha(area/'plan.json') and
            resume['tokens']==case['target'] and len(resume['ranks'])==case['ranks'], 'incomplete rank set')
    files={p.name:sha(p) for p in [out/'resume.json',*sorted(out.glob('selection-*.json'))]}
    if (out/'runq-timing.json').is_file():
        files['runq-timing.json']=sha(out/'runq-timing.json')
    for rank,part in enumerate(resume['ranks']):
        done=out/f'done-{rank}.json'
        d=read(done)
        require(d['rank']==rank and d['case']==case_id and d['plan']==resume['plan'] and d['tokens']==case['target']
                and part['tokens']==case['target'] and part['coverage']==resume['coverage']
                and part['parameters']==resume['ranks'][0]['parameters'], 'mismatched rank endpoint')
        rank_file=Path(part['path']).resolve()
        require(rank_file.parent==(out/'checkpoints').resolve() and rank_file.name.endswith(f'-r{rank}.pt'),
                'checkpoint outside the case')
        files[done.name]=sha(done)
        files[str(rank_file.relative_to(out))]=part['sha256']
    if case['kind']=='prefix':
        prefix=read(out/'prefix.json')
        require(prefix['checkpoint']['sha256']==resume['ranks'][0]['sha256'],'prefix refers to another checkpoint')
        files['prefix.json']=sha(out/'prefix.json')
    require(f"selection-{case['target']}.json" in files,'selection endpoint absent')
    for name,digest in files.items():
        put_object(store,relative(out,name),digest)
    index=dict(schema='tide-segmented-endpoint/v1',plan=resume['plan'],case=case_id,tokens=resume['tokens'],
               rank_checkpoints=[p['sha256'] for p in resume['ranks']],files=files)
    store.put_bytes(remote+'/endpoints/'+case_id+'.json',wire(index))
    return index


def fetch_files(root,files,store,reuse=None):
    for name,digest in files.items():
        dest=relative(root,name)
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            cached=relative(reuse,name) if reuse else None
            if cached and cached.is_file() and sha(cached)==digest and cached.stat().st_dev==dest.parent.stat().st_dev:
                os.link(cached,dest)
            else:
                store.download(object_key(digest),dest,sha256=digest)
        require(sha(dest)==digest, 'restored bytes differ: '+name)


def restore_endpoint(area,binding,case_id,store,reuse_inputs=None):
    import re
    require(re.fullmatch('[0-9a-f]{64}',binding) is not None,'invalid study digest')
    remote=STUDIES+'/'+binding
    case_id=ident(case_id)
    entry=json.loads(store.get_bytes(remote+'/endpoints/'+case_id+'.json',max_bytes=2**20))
    inputs=json.loads(store.get_bytes(remote+'/inputs.json',max_bytes=4*2**20))
    require(entry['plan']==inputs['plan']==binding and entry['case']==case_id
            and inputs['files']['plan.json']==binding,'restore target differs')
    area.mkdir(parents=True,exist_ok=True)
    fetch_files(area,inputs['files'],store,reuse=reuse_inputs)
    plan=read(area/'plan.json')
    require(entry['tokens']==plan['cases'][case_id]['target'],'wrong endpoint exposure')
    # Preserve the original hashed receipts separately. Local path views can be rebuilt in any directory.
    proof=area/'receipts'/case_id
    out=area/'out'/case_id
    immutable={k:v for k,v in entry['files'].items() if k in ('resume.json','prefix.json')}
    fetch_files(proof,immutable,store)
    fetch_files(out,{k:v for k,v in entry['files'].items() if k not in immutable},store)
    def local_part(part):
        path=relative(out,'checkpoints/'+Path(part['path']).name)
        require(entry['files'][str(path.relative_to(out))]==part['sha256'],'wrong rank member')
        return {**part,'path':str(path)}
    resume=read(proof/'resume.json')
    require([p['sha256'] for p in resume['ranks']]==entry['rank_checkpoints'],'wrong rank order')
    write(out/'resume.json',{**resume,'ranks':[local_part(part) for part in resume['ranks']]})
    if 'prefix.json' in immutable:
        prefix=read(proof/'prefix.json')
        write(out/'prefix.json',{**prefix,'checkpoint':local_part(prefix['checkpoint'])})
    return entry


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--restore',required=True,metavar='CASE')
    p.add_argument('--plan',required=True)
    p.add_argument('--to',type=Path,required=True)
    p.add_argument('--reuse-inputs',type=Path,help='reuse verified local input files; endpoint bytes come from OBS')
    args=p.parse_args()
    require(not args.to.exists() or not any(args.to.iterdir()), 'restore into an empty directory')
    print(json.dumps(restore_endpoint(args.to.resolve(),args.plan,args.restore,Store.named('east'),args.reuse_inputs)))
