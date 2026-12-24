"""Scheduling sensitivity on a disposable R5 journal. Virtual time, never an ETA.

Run on the registered 552 + 200 definitions, without reading attempts. Apply
runq's live economic tests and class thresholds to an event-driven approximation.
Compare like-for-like starts and losses. No worker, file or accelerator is reserved.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import median
from types import SimpleNamespace

from runqlib import scaling, work_gain, work_supply
from runqlib.work_ledger import Journal
from scripts.remote_site.r4_dispatch import expandable

H = 3600
MODES = ("029", "auto", "abundant", "scarce", "manual")
SCENES = {"one": [1], "two": [2], "four": [4], "eight": [8], "32cards": [8]*4,
          "64cards": [8]*8, **{f"churn{n}":[8]*n for n in (32,48,64,128,200)},
          "late":[8]*32, "false_gain":[8]*32, "flat_prior":[8]*32}


@lru_cache(maxsize=1)
def inputs(path):
    plan = Journal(path).config["tasks"]
    if len(plan) != 752:
        raise ValueError("use a disposable 752-task R5 registration")
    return {k:dict(t, variants=[v for v in t["variants"] if not v.get("memory_level")],
                   expand=expandable(t)) for k,t in plan.items()}


def arrivals(scene, sizes, seed):
    rng = random.Random(seed)
    late = scene in ("late","false_gain","flat_prior")
    events = [(0 if i < 2 else H*(16 if late else rng.random()*.4), i, n) for i,n in enumerate(sizes)]
    if scene.startswith("churn"):
        for t in range(3,241,3):
            for i in rng.sample(range(2,len(sizes)), len(sizes)//3):
                events.extend([(t*H,i,0), ((t+rng.uniform(.15,1.8))*H,i,sizes[i])])
    return sorted(events)


def simulate(args):
    path, scene, seed, mode = args
    modern = mode != "029"
    sizes = SCENES[scene]
    if scene in ("late","false_gain","flat_prior"):
        # Synthetic tail of independent producers with dependent follow-ups.
        tasks = {}
        for i in range(108):
            flat = scene=="flat_prior" or i%3==0
            name = str(i)
            tasks[name] = dict(after=[] if i<72 else [str(i-72)], expand=True, priority=33 if i<36 else 30,
                scale=dict(migrate=i%4==0), capacity=dict(key=name),
                metadata=dict(r4=dict(stage="long96" if i>=72 else "exploration24",cohort="J")),
                variants=[dict(id=str(n), chips=n, seconds=H*(100 if i<12 else 24)/(1 if flat else n**.78))
                          for n in (1,2,4,8)])
    else:
        tasks = inputs(path)
    events = arrivals(scene, sizes, seed)
    rng = random.Random(37*seed)
    after = {k:set(v["after"]) for k,v in tasks.items()}
    children = defaultdict(list)
    for k,deps in after.items():
        for d in deps:
            children[d].append(k)
    waiting = {k for k in tasks if not after[k]}
    hints, cost, plans, groups, pref, efficient = {}, {}, {}, {}, {}, {}
    for k,t in tasks.items():
        variants = plans[k] = {v["chips"]:v for v in t["variants"]}
        groups[k] = t.get("capacity",{}).get("key",k)
        pref[k] = scaling.preferred(t) if t.get("scale") else 1
        efficient[k] = scaling.efficient(t)
        prior = variants[1]["seconds"]
        factor = rng.uniform(.72,1.36)
        exponent = rng.choice((.2,.52,.76,.9))
        speed = {n:(prior/v["seconds"])**.6 * n**(.4*exponent) for n,v in variants.items()}
        if scene in ("late","flat_prior"):
            speed = {n:n**exponent for n in variants}
        if scene=="false_gain":
            speed = {n:1 if n<=2 else .82 for n in variants}
        cost[k] = {n:max(20, prior*factor/speed[n]) for n in variants}
        hints[k] = min(v["seconds"] for v in variants.values())
    ready_time = {k:0 for k in waiting}
    elapsed = free_s = rented_s = waste = rejected = lost = moves = trials = fails = test_s = 0
    now = cursor = paused = 0
    p = SimpleNamespace(pressure=False, delay=45, loss_rate=0, spares={})
    live, room, finished, cache = {}, {}, {}, {}
    remaining = defaultdict(lambda:1.)
    used = Counter()
    proven, history, errors = set(), defaultdict(list), []
    trial = None
    def chip(i):
        return "B1" if i%3 else "B2"
    def seconds(k,i,n):
        return cost[k][n] * (1 if chip(i)=="B1" else 1.08)
    def slot(k,i):
        return groups[k],chip(i)
    def start(k,i,n,delay=60):
        waiting.remove(k)
        room[i] -= n
        used[slot(k,i)] += 1
        live[k] = (i,n,now+delay,now+delay+remaining[k]*seconds(k,i,n))
    def stop(k,why):
        nonlocal lost,waste,trial,fails
        i,n,tm,eta = live.pop(k)
        work = max(0,now-tm)
        if why=="lost":
            lost += 1
            redo = min(300,work)
            waste += n*redo
            work -= redo
        remaining[k] = max(0,remaining[k]-work/seconds(k,i,n))
        room[i] += n
        used[slot(k,i)] -= 1
        if trial and trial[0]==k:
            room[trial[1]] += trial[2]
            trial = None
            fails += 1
        if why=="done":
            finished[k] = now
            proven.add(slot(k,i))
            for child in children[k]:
                after[child].remove(k)
                if not after[child]:
                    waiting.add(child)
                    ready_time[child] = now
        else:
            waiting.add(k)
            ready_time[k] = now

    while len(finished)<len(tasks):
        for k in [k for k,s in live.items() if s[3]<=now]:
            stop(k,"done")
        if len(finished)==len(tasks):
            break
        while cursor<len(events) and events[cursor][0]<=now:
            _,i,n = events[cursor]
            cursor += 1
            if n:
                room[i] = n
            else:
                if trial and trial[1]==i:
                    trial = None
                    fails += 1
                for k in [k for k,s in live.items() if s[0]==i]:
                    stop(k,"lost")
                del room[i]
                paused = now+300
        if trial and trial[3]<=now:
            k,i,n,_ = trial
            room[i] += n
            cache[k,chip(i),n] = (now,seconds(k,i,n))
            trial = None
        override = mode if mode in ("abundant","scarce") else "auto"
        p.now, p.pressure = now, now < paused
        # The model places waiting work before offering the remaining cards
        # to running work. No packing through another instance.
        order = sorted(waiting,key=lambda k:(-tasks[k]["priority"], -int((now-ready_time[k])/21600),
                                               -int(bool(children[k])), -remaining[k]*hints[k],k))
        available = {i for i in room if room[i]}
        start_slots = Counter()
        full = len(waiting) >= max(1, .8*sum(room.values()))
        for k in order:
            if not available:
                break
            eligible = [i for i in available if used[slot(k,i)]<2 or slot(k,i) in proven]
            if not eligible:
                continue
            i = max(eligible,key=lambda j:(room[j],-j))
            tight = (modern and (override=="scarce" or override=="auto" and full or p.pressure)
                     or override!="abundant" and scaling.scarce(len(waiting),sum(sizes)))
            if (modern and override=="auto" and tasks[k].get("scale",{}).get("migrate")
                    and len(room)>3 and not scaling.scarce(len(waiting),sum(sizes))):
                tight = False
            want = efficient[k] if tight else pref[k]
            n = max(w for w in plans[k] if w<=min(want,room[i]))
            start(k,i,n)
            start_slots[chip(i)] += n
            if not room[i]:
                available.remove(i)
        modes = {}
        for name in ("B1","B2"):
            members = [i for i in room if chip(i)==name]
            left = sum(room[i] for i in members)
            record = dict(total=sum(sizes[i] for i in members),spare=left,usable=left+start_slots[name],
                          matched=start_slots[name], largest=max((room[i] for i in members),default=0))
            p.spares[name] = work_supply.classify(p,name,record,override,True)
            modes[name] = record["mode"]
        p.supply_at = now
        if available and not waiting and not p.pressure and trial is None and max(room.values())>=2:
            candidates = sorted(live,key=lambda k:(-tasks[k]["priority"],-int(bool(children[k])),-live[k][3],k))
            for k in candidates:
                t = tasks[k]
                src,n,tm,eta = live[k]
                if not t["expand"] or eta-now < 300 or now-tm<180 or n==max(plans[k]):
                    continue
                old = t["scale"].get("migrate")
                manual = mode=="manual" and bool(children[k])
                if not modern and not old or not manual and (now-tm<1800 or history[k] and now-history[k][-1]<3600):
                    continue
                if sum(t0>now-10800 for t0 in history[k])>=2:
                    continue
                hosts = [i for i in available if room[i]>n and i!=src and
                         (slot(k,i) in proven or used[slot(k,i)]<2)]
                if not hosts:
                    continue
                target = max(hosts,key=lambda i:(room[i],chip(i)==chip(src),-i))
                load = modes[chip(target)] if modern else "normal"
                if not old and load=="scarce" and not manual:
                    continue
                cap = max(plans[k]) if manual or modern and load=="abundant" else pref[k]
                w = max(v for v in plans[k] if v<=min(room[target],cap))
                if w<=n:
                    continue
                prior = plans[k][n]["seconds"]/plans[k][w]["seconds"]
                measure = chip(src)!=chip(target) or modern and (manual or not old or load=="abundant")
                datum = cache.get((k,chip(target),w))
                if modern and datum and not manual:
                    if 10800<now-datum[0]<86400 and datum[0]>=tm and seconds(k,src,n)/datum[1]<1.2:
                        continue
                    if now-datum[0]<=10800:
                        measure = True
                check = measure and (not datum or now-datum[0]>10800)
                hint = dict(remaining_s=eta-now,rate_stable=True,cross_source_s=seconds(k,src,n))
                choice = dict(basis="trial" if measure and not check else "declared",
                              seconds=datum[1] if measure and not check else plans[k][w]["seconds"])
                saved,data = work_gain.estimate(t,plans[k][n],plans[k][w],hint,dict(started_at=tm),
                                   p,load,choice,measure,check,{},manual=manual)
                if check:
                    if not saved and not (load=="abundant" and prior>=1 and eta-now>=max(14400,8*data["cost_s"])):
                        continue
                    trial = (k,target,w,now+240)
                    room[target] -= w
                    trials += 1
                    break
                if not saved or not modern and prior<1.2:
                    rejected += 1
                    continue
                ratio = seconds(k,src,n)/seconds(k,target,w)
                errors.append(abs(prior/ratio-1))
                moves += 1
                history[k].append(now)
                stop(k,"resize")
                start(k,target,w,delay=240)
                break
        assert all(0<=room[i]<=sizes[i] for i in room)
        # Sample just the tail at one-minute intervals. Saturated periods
        # jump to the next completion, admission change or interrupted lease.
        tick = min([events[cursor][0] if cursor<len(events) else float("inf"),
                    trial[3] if trial else float("inf"), *[s[3] for s in live.values()]])
        if (available and max(room.values(),default=0)>=2 and not waiting and len(room)>1
                and any(r[1]<max(plans[k]) for k,r in live.items())):
            tick = min(tick,now+60)
        assert tick>now and tick<float("inf"), (scene,mode,now)
        elapsed = tick-now
        if trial:
            test_s += elapsed*trial[2]
        free_s += elapsed*sum(room.values())
        rented_s += elapsed*sum(sizes[i] for i in room)
        now = tick
    milestones = [finished[k] for k,t in tasks.items() if children[k] and t["metadata"]["r4"]["cohort"]=="J"]
    return dict(scene=scene, seed=seed, mode=mode, tasks=len(tasks), hours=round(now/H,2),
                unlock_h=round(max(milestones,default=0)/H,2), paid=round(rented_s/H,2),
                busy=round((rented_s-free_s)/H,2), idle=round(free_s/H,2),
                checks=trials, check_card_h=round(test_s/H,2), interrupted_checks=fails, moves=moves,
                lost=lost, redo_card_h=round(waste/H,2), prior_error=round(median(errors),3) if errors else None)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seeds",type=int,default=3)
    parser.add_argument("--scene", choices=SCENES,action="append")
    a = parser.parse_args()
    runs = [(a.state,s,b,m) for s in (a.scene or SCENES) for b in range(1,a.seeds+1) for m in MODES]
    with ProcessPoolExecutor(a.workers) as pool:
        for record in pool.map(simulate,runs,chunksize=1):
            print(json.dumps(record),flush=True)
