"""A resource trial changes only the covered live CPU owner and makes one decision per job."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import tide_cpu_affinity as affinity
from tide_portable import write


def test_fixed_windows_reverse_only_an_unhelpful_live_binding(tmp_path,monkeypatch):
    previous=dict(rate=10.,tokens=1600)
    jobs={}
    states={}
    for ident,seconds in ((1,9),(2,10),(3,9)):
        folder=tmp_path/str(ident)
        folder.mkdir()
        log=folder/'steps.jsonl'
        records=[dict(step=i,tokens=i*100,time_unix=20+i*seconds) for i in range(17)]
        log.write_text(''.join(json.dumps(r)+'\n' for r in records[:16]))
        jobs[str(ident)]=dict(id=ident,pid=ident,attempt=str(ident),log=str(log),
                              cpus=[1,2,3,4],prior={'16':previous})
        write(tmp_path/f'{ident}-applied.json',dict(at=19))
        states[ident]=dict(state='running',pid=ident,job_key=str(ident))
    states[3]['state']='completed'
    write(tmp_path/'plan.json',dict(seeds=jobs))
    monkeypatch.setattr(affinity,'rq',lambda _,i:states[i])
    restored=[]
    monkeypatch.setattr(affinity,'change',lambda area,restore,selected:restored.extend(selected))
    assert set(affinity.review(tmp_path))=={'3'}
    for ident,seconds in ((1,9),(2,10)):
        log=Path(jobs[str(ident)]['log'])
        with log.open('a') as f:
            f.write(json.dumps(dict(step=16,tokens=1600,time_unix=20+16*seconds))+'\n')
    result=affinity.review(tmp_path)
    assert result['1']['decision']=='kept' and result['2']['decision']=='restored'
    assert result['3']['decision']=='worker_exited'
    assert affinity.review(tmp_path)==result and restored==[2]
