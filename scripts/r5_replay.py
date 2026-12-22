"""Paired CPU event replay of R5. Synthetic winners are stress inputs, never research evidence."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from pilotlab.r4_campaign import initial_tasks, following, task
from runqlib import decision, scaling, workload
from runqlib.simulation import build_node

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "docs/evidence/r5/research.json").read_bytes())
H = 3600
SCENES = ("one", "two", "four", "small", "wide", "mixed", "many", "late", "drop", "churn", "storm", "slow8", "straggler")
POLICIES = ("S0", "S1", "S2", "S3", "S4", "S5")


def meta(t):
    return t["metadata"]["r4"]


def graph(plan, extreme):
    """Materialize conditional successors with simulated release gates."""
    initial = initial_tasks(plan)
    d = plan["design"]
    tasks = {t["id"]: t for t in initial}
    exp = defaultdict(list)
    for t in initial:
        if meta(t)["stage"] == "exploration24":
            exp[t["family"]].append(t)
    def add(t, deps=()):
        if t["id"] not in tasks:
            tasks[t["id"]] = dict(t, after=sorted(set(t["after"]) | set(deps)))
    for group, models in d["bins"].items():
        tune = [t for t in initial if meta(t)["stage"] == "tune4" and t["family"] in models]
        for t in tune:
            if meta(t)["case"]["lr"] == plan["default_lr"]:
                add(following(plan,t,"tune24"), [s["id"] for s in tune])
    panels = {}
    for key, models in d["fixed_groups"].items():
        wild = key.startswith("wild-")
        pool = [m for m in models if not wild or plan["rows"][m]["window"] == 128]
        deps = [t["id"] for m in pool for t in (exp[m] if wild else exp[m][:1])]
        if wild and extreme:
            pool.sort(key=lambda m: -exp[m][0]["variants"][0]["seconds"])
        for m in pool[:2] if wild else pool:
            long = following(plan,exp[m][0],"long96")
            add(long,deps)
            add(following(plan,long,"continue128"))
        panels[key] = (pool, deps)
    for name in d["core"]:
        if name.startswith("match-"):
            anchor = d["match"]["panel-"+name[-1]]
            models = [anchor, *d["groups"]["A"][:3]]
            deps = [exp[m][0]["id"] for m in [anchor,*d["groups"]["A"]]]
        else:
            models, deps = panels[name]
        for m in models:
            for seed in plan["formal_seeds"]:
                formal = task(plan,"formal96",m,seed=seed)
                add(formal,deps)
                add(following(plan,formal,"confirmation",target=plan["stages"]["formal96"],confirm=True))
    return workload.parse(dict(schema=workload.SCHEMA, id="replay", rolling=True, tasks=list(tasks.values())))["tasks"]


@lru_cache(None)
def definitions(extreme):
    ts = graph(PLAN, extreme)
    tables = {}
    for k,t in ts.items():
        vs = [v for v in t["variants"] if v["memory_level"] == 0]
        tables[k] = dict(t, variants=vs)
    return tables


def events(scene, seed, sessions=None):
    if sessions:
        start = min(t[0] for t in sessions.values())
        last = max(t[1] for t in sessions.values())
        ev = []
        for i,(a,b,n,*_) in enumerate(sessions.values()):
            if n:
                ev.append((a-start,i,n))
                if b < last-120:
                    ev.append((max(b-a,30)+a-start,i,0))
        return sorted(ev)
    sizes = dict(one=[1],two=[2]*4,small=[1,2,1,4],four=[4]*32,mixed=[1,2,4,8]*16,
                 many=[1,2,4,8]*50,late=[2]*2+[8]*30).get(scene, [8]*32)
    ev = [((0 if i<2 else 12 if scene=="late" else 2)*H,i,n) for i,n in enumerate(sizes)]
    if scene=="drop":
        ev += [(18*H,i,0) for i in range(2,len(sizes))]
    if scene in ("churn","storm","mixed","many"):
        rng = random.Random(seed)
        for t in range(6,500,3 if scene=="storm" else 12):
            # Two instances stay stable for the whole replay.
            for i in rng.sample(range(2,len(sizes)),(len(sizes)-2)//2):
                ev.extend([(t*H,i,0), ((t+rng.uniform(.25,2.5))*H,i,sizes[i])])
    return sorted(ev)


def baseline(t):
    m = meta(t)
    if m["stage"]=="batch96":
        return 18
    if m["stage"]=="exploration24":
        if t["variants"][0]["seconds"]>=96*H:
            return 40
        return 35 if t["family"] in PLAN["design"]["fixed_groups"]["panel-"+m["cohort"]] else 15
    return t["priority"]


@lru_cache(1024)
def node(n):
    return build_node(dict(id="site", threads=8*n,ram_mib=32768*n,chips=[64000]*n))


@lru_cache(16384)
def choose(rates, n, others, want, floor):
    # Share real alternative admission, local forecast and soft-width ranking.
    def desc(values):
        return dict(id="replay",variants=[dict(id=str(w),seconds=t,threads=2,ram_mib=6144,
                    hbm_mib="whole",nodes=1,chips=w,max_workers=1) for w,t in values])
    t = desc(rates)
    picked = decision.choose(t,[node(n)],others=[desc(r) for r in others])
    if want:
        picked = scaling.adapt(t,picked,want,floor)
    return int(picked["variant"]) if picked["action"]=="start" else 0


def replay(args):
    scene, seed, policy, observed = args
    ts = definitions(scene=="straggler")
    rates = {k:tuple((v["chips"],v["seconds"]) for v in t["variants"]) for k,t in ts.items()}
    cost = {k:dict(r) for k,r in rates.items()}
    priority = {k:(baseline(t) if policy in ("S0","S1","S2","S3") else t["priority"]) for k,t in ts.items()}
    if policy == "S4":
        priority = {k: 15 if 15 < p < 22 else p for k,p in priority.items()}
    ev = events(scene,seed,observed.get("sessions"))
    schedule = {k:t["capacity"]["key"] for k,t in ts.items()}
    # Same task noise and arrival stream across policies, independent of launch order.
    rng = random.Random(139*seed)
    actual = {k:{w:observed.get("times",{}).get(k,{}).get(w,s*factor*(1.55 if scene=="slow8" and w==8 else 1))
                 for w,s in rates[k]} for k in ts for factor in [math.exp(rng.gauss(0,.18))]}
    deps = {k:set(t["after"]) for k,t in ts.items()}
    children = defaultdict(list)
    for k,parents in deps.items():
        for p in parents:
            children[p].append(k)
    waiting = {k:0 for k in ts if not deps[k]}
    finished, free, sizes, live, seen = {}, {}, {}, {}, set()
    trials, done, moved = Counter(), Counter(), Counter()
    lost = waste = idle = now = until = 0
    start = 0
    def advance(k,reason):
        nonlocal lost,waste
        i,n,tm,eta = live.pop(k)
        elapsed = max(0,now-tm)
        if reason=="lost":
            lost += 1
            wasted = min(elapsed, 600)
            waste += n*wasted
            elapsed -= wasted
        done[k] = min(1.,done[k]+elapsed/actual[k][n])
        free[i] += n
        trials[schedule[k]] -= 1
        if reason=="finish":
            finished[k] = now
            seen.add(schedule[k])
            for c in children[k]:
                deps[c].remove(k)
                if not deps[c]:
                    waiting[c] = now
        else:
            waiting[k] = now
    def launch(k,i,n,delay=0):
        waiting.pop(k)
        free[i] -= n
        trials[schedule[k]] += 1
        tm = now+60+delay
        live[k] = (i,n,tm,tm+(1-done[k])*actual[k][n])
    while len(finished)<len(ts):
        for k in [k for k,s in live.items() if s[3]<=now]:
            advance(k,"finish")
        if len(finished) == len(ts):
            break
        while start<len(ev) and ev[start][0]<=now:
            _,i,n = ev[start]
            start += 1
            if not n:
                for k in [k for k,r in live.items() if r[0]==i]:
                    advance(k,"lost")
                free.pop(i,None)
                sizes.pop(i,None)
                until = now+300
            else:
                sizes[i]=free[i]=n
        peak = max(sizes.values(),default=0)
        if (policy in ("S3","S4","S5") and now>=until and
                (policy!="S5" or scaling.migration_capacity(sum(sizes.values()),len(waiting)))):
            high = max((priority[k] for k in waiting),default=-100)
            empty = sorted(((n,i) for i,n in free.items() if n==sizes[i]),reverse=True)
            for _,k in sorted(((s[3],k) for k,s in live.items() if ts[k].get("scale", {}).get("migrate") and priority[k]>=high),reverse=True):
                if not empty:
                    break
                cap,index = empty[0]
                i,n,tm,eta = live[k]
                rule = ts[k]["scale"]
                w = max((z for z in cost[k] if z<=min(cap,scaling.preferred(ts[k]))),default=0)
                if w>n and n<rule.get("prefer",99) and moved[k]<2 and scaling.benefit(
                        rule,eta-now,cost[k][n]/cost[k][w],now-tm,300):
                    advance(k,"resize")
                    launch(k,index,w,240)
                    empty.pop(0)
                    moved[k]+=1
        offer = sorted((i for i in free if free[i]),key=lambda i:(-free[i],i))
        order = sorted(waiting,key=lambda k:(-priority[k],-int((now-waiting[k])//21600),
                        -min(cost[k].values())*(1-done[k])+2*waiting[k],k))
        retry = math.inf
        for pos,k in enumerate(order):
            if not offer:
                break
            if schedule[k] not in seen and trials[schedule[k]]>=2:
                continue
            t = ts[k]
            i = offer[0]
            maxfree = free[i]
            want=floor=0
            if policy=="S1" and baseline(t)==40 and cost[k][1]>=96*H:
                if maxfree<8:
                    continue
                want=floor=8
            if policy=="S5" and "scale" in t and scaling.scarce(len(waiting),sum(sizes.values())):
                want = scaling.efficient(t)
            elif policy not in ("S0","S1") and t.get("scale", {}).get("migrate"):
                want = scaling.preferred(t,backlog=len(waiting)>2*len(sizes))
                floor = scaling.minimum(t,want,now-waiting[k],maxfree,peak,can_grow=now<120)
                if maxfree<floor:
                    retry = min(retry,now+120)
                    continue
            others = () if len(order)<=len(offer) else tuple(rates[x] for x in order[pos+1:pos+5])
            w = choose(rates[k],maxfree,others,want,floor)
            if not w:
                retry = min(retry,now+120)
                continue
            launch(k,i,w)
            if not free[i]:
                offer.pop(0)
            else:
                offer.sort(key=lambda j:(-free[j],j))
        tick = min([ev[start][0] if start<len(ev) else math.inf, retry, *[r[3] for r in live.values()]])
        if math.isinf(tick):
            break
        assert tick>now and min(free.values(),default=0)>=0
        idle += (tick-now)*sum(free.values())
        now = tick
    def last(keys):
        return round(max(finished[k] for k in keys)/H,2) if keys and all(k in finished for k in keys) else None
    exp = [k for k in ts if meta(ts[k])["stage"]=="exploration24"]
    mix = [k for k in ts if meta(ts[k])["stage"]=="batch96" and meta(ts[k])["case"].get("sampling_arm")]
    return dict(scene=scene,seed=seed,policy=policy,registered=len(ts),incomplete=len(ts)-len(finished),
                required_h=last([k for k,t in ts.items() if t["priority"]>=0]),all_h=last(list(ts)),
                baseline_h=last([k for k in exp if meta(ts[k])["cohort"]=="A"]),
                mechanism_h=last([k for k in exp if meta(ts[k])["case"]["seed"]==5011 and ts[k]["family"]
                                 in PLAN["design"]["fixed_groups"]["panel-"+meta(ts[k])["cohort"]]]),
                mix_first_h=last([k for k in mix if meta(ts[k])["case"]["seed"]==5041]),mix_h=last(mix),
                losses=lost,moves=sum(moved.values()),idle_h=round(idle/H,1),redo_h=round(waste/H,1))


def observed(path):
    from scripts.r5_return import read
    p = read(path)
    if p.get("partial") or p["batch"]!=PLAN["batch"] or not p.get("scheduling",{}).get("sessions"):
        raise ValueError("需要同批且含会话记录的全站小表")
    sessions = {k:v for k,v in p["scheduling"]["sessions"].items() if v[0] and v[1] and v[2]}
    if not sessions:
        raise ValueError("尚无可回放的会话区间")
    samples = defaultdict(list)
    for k,m in p["members"].items():
        c=m["case"]
        exposure = c["target_tokens"] - c["start_tokens"]
        if exposure <= 0 or c.get("mode") != "train":
            continue  # Confirmation evaluates an existing model, without optimizer updates.
        for a in m.get("schedule",[]):
            if a.get("compute",0)>300 and a.get("first_step") and a.get("step") and a.get("cards"):
                steps=a["step"]-a["first_step"]+1
                if steps > 0 and math.isfinite(a["compute"]):
                    samples[k,a["cards"]].append(a["compute"]/steps*exposure/c["update_tokens"])
    times = defaultdict(dict)
    for (k,width), values in samples.items():
        times[k][width] = median(values)
    return dict(sessions=sessions,times=dict(times))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=5)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--scene",nargs="+",default=SCENES,choices=SCENES)
    p.add_argument("--policy",nargs="+",default=POLICIES,choices=POLICIES)
    p.add_argument("--observed",type=Path)
    a=p.parse_args()
    evidence=observed(a.observed) if a.observed else {}
    args=[(s,i,p,evidence) for s in (["observed"] if evidence else a.scene) for i in range(a.seeds) for p in a.policy]
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(replay,args))
    a.output.write_text(json.dumps(rows,indent=2)+"\n")
    for s in dict.fromkeys(r["scene"] for r in rows):
        print(s,*(p+"="+str(median(v) if (v:=[r["required_h"] for r in rows if r["scene"]==s and r["policy"]==p and r["required_h"]]) else "incomplete") for p in a.policy))
