"""Run frozen R3 calibration claims on the account queue after a cloud handoff."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from tide_calibration_node import endpoint, install, prepare, wire
from tide_cloud_allocation import PREFIX, object_key
from tide_local_cpu import LOCAL_NPU, RUNQ, LIVE, extra_room, queue
from tide_portable import ident, read, require, sha, write


class LocalCalibration:
    node_name = LOCAL_NPU
    def __init__(self, ctl):
        self.ctl = ctl
        self.home = ctl.area / "local"
        self.home.mkdir(mode=0o700, exist_ok=True)
        self.release = Path(__file__).resolve().parent
        self.data = {v["sha256"]: Path(v["path"]) for v in read(ctl.control / "data-objects.json")}
        self.policy = read(ctl.control / "local-execution.json")
        require(self.policy["host"] == socket.gethostname() and self.policy["production_sha256"] == ctl.cfg["production"],
                "local calibration owner differs")
        self.saved = {}
        for record in (ctl.control / "consolidation/paused-ranks").glob("*.json"):
            entry = read(record)
            self.saved.setdefault((entry["binding"], entry["case"]), []).append(entry["resume_record"])
        self.handoff = read(ctl.control / "local-retirement-20261130/verified.json")
        attempt, item = next(iter(self.handoff["native"].items()))
        location = read(ctl.control/"attempts"/attempt/"checkpoint.pt.location.json")
        require(location["verified_sha256"]==item["checkpoint"], "local cache root lacks its verified checkpoint")
        self.cache = Path(location["path"]).resolve().parent
        for entry in self.handoff["segments"].values():
            self.saved.setdefault((entry["binding"], entry["case"]), []).append(entry["resume"])
        self.last_devices = {}
        self.sample_time = 0.

    def node(self):
        raw = queue()
        if time.monotonic() >= self.sample_time:
            self.last_devices = json.loads(subprocess.check_output(
                [str(RUNQ), "--json", "devices", "--utilization"], timeout=60))["cards"]
            self.sample_time = time.monotonic() + 30
        tasks, busy = [], set()
        for job in raw["jobs"]:
            chip = job.get("physical_card")
            if job["state"] in LIVE:
                if chip is not None:
                    busy.add(chip)
                elif str(job.get("target")).startswith("npu:"):
                    busy.add(int(job["target"][4:]))
            if (job.get("job_key") or "").startswith("sc30-"):
                task = {k:job[k] for k in ("id","generation","state","started","finished","reason")}
                tasks.append(dict(task,key=job["job_key"],backend="npu",
                                  chip={"physical":chip,"board":chip} if chip is not None else None))
        thresholds = read(self.ctl.control / "stage-a-local-npu.json")
        cards = {}
        for i,card in self.last_devices.items():
            if (int(i) in busy or card["health"] != "OK" or card.get("core") is None
                    or card["core"] > thresholds["max_aicore_percent"] or card.get("aicpu_percent_chip") is None
                    or card["aicpu_percent_chip"] > thresholds["max_aicpu_percent"]
                    or not isinstance(card["processes"], list) or any(not p.get("identity") for p in card["processes"])):
                continue
            capacity = raw["cards"].get(i,{}).get("available_bytes",0)
            cards[i] = {"process_table_observed":True, "chips":{i:dict(card,physical=int(i),admissible_bytes=capacity)}}
        threads, ram = extra_room(raw)
        worker = dict(state="serving", sample_error=raw["sample_error"], cards=cards)
        return dict(name=LOCAL_NPU, id=self.policy["host"], local=True,
                    slots=max(0,raw["limits"]["cards"]-len(busy)),
                    queue=dict(at=raw["observed_at"],workers=[worker],tasks=tasks,
                               host_admission=dict(free_threads=threads,free_ram_mib=ram//2**20)))

    def blob(self, checksum):
        require(len(checksum)==64 and all(c in "0123456789abcdef" for c in checksum),"invalid checkpoint digest")
        dest = self.cache / checksum
        if not dest.is_file():
            try:
                self.ctl.east.download(object_key(checksum), dest, sha256=checksum)
            except FileExistsError:
                pass
        require(sha(dest)==checksum, "restored local rank checksum differs")
        return dest

    def install_resume(self, area, claim, case):
        binding, name, until = claim["binding"], claim["case"], claim["until"]
        out = area / "out" / name
        previous = list(self.saved.get((binding,name),[]))
        records = self.ctl.area / "rank-records" / binding
        for path in records.glob(name+"@*.json"):
            previous.append(json.loads(read(path)["records"]["resume.json"]))
        usable = [r for r in previous if case["start"] <= r["tokens"] < until]
        resume = out / "resume.json"
        if usable:
            best = max(usable, key=lambda r:r["tokens"])
            if not resume.exists() or read(resume)["tokens"] < best["tokens"]:
                require(best["plan"]==sha(area/"plan.json") and best["case"]==name
                        and len(best["ranks"])==case["ranks"]
                        and all(r["tokens"]==best["tokens"] and r["coverage"]==best["coverage"]
                                and r["task_id"]==case["task"] for r in best["ranks"]), "different calibration parent")
                parts = [{**r,"path":str(self.blob(r["sha256"]))} for r in best["ranks"]]
                write(resume,{**best,"ranks":parts})
        if case.get("prefix_case"):
            parent = case["prefix_case"]
            prefix = area / "out" / parent / "prefix.json"
            if not prefix.exists():
                entry = read(records / f"{parent}@{case['start']}.json")
                record = json.loads(entry["records"]["prefix.json"])
                require(record["tokens"]==case["start"] and entry["plan"]==record["plan"]==sha(area/"plan.json"),
                        "prefix belongs to another model")
                item = record["checkpoint"]
                install(prefix,wire({**record,"checkpoint":{**item,"path":str(self.blob(item["sha256"]))}}))
        elif case.get("parent") and not resume.exists():
            from tide_calibration_node import link
            h = case["parent"]["sha256"]
            link(self.blob(h),area/"objects"/(h+".pt"))

    def submit(self, payload):
        claim, spec = payload["claim"], payload["spec"]
        h = claim["binding"]
        require(hashlib.sha256(wire(spec)).hexdigest()==h and claim["job"]==LOCAL_NPU
                and claim["allocation"]==self.policy["host"] and time.time()<spec["deadline"], "unbound local claim")
        area = prepare(self.ctl.control,None,self.home,spec,h,self.release,local_inputs=self.data)
        case = spec["cases"][claim["case"]]
        require(claim["until"] in case["milestones"] and len(set(claim["boards"]))==case["ranks"]==len(claim["boards"]),
                "invalid local group")
        if case["kind"]=="formal":
            auth = payload["decision"]
            require(auth["model_binding"]==h and auth["old_formal_sha256"]==spec["formal_sha256"]
                    and (auth["batch"],auth["ranks"])==(case["batch"],case["ranks"]), "unbound formal suffix")
            install(area/"decision.json",wire(auth))
        key = ident(claim["key"])
        owner_file = area/"claims"/(key+".json")
        if not owner_file.exists():
            self.install_resume(area,claim,case)
            install(owner_file,wire(dict(claim,plan=sha(area/"plan.json"),host=socket.gethostname(),
                                         release=str(self.release),worker_sha256=sha(self.release/"tide_segmented_worker.py"))))
        owner=read(owner_file)
        require(all(owner[k]==v for k,v in claim.items()) and owner["plan"]==sha(area/"plan.json"),"local claim changed")
        release=Path(owner["release"])
        ids=[]
        ports=34000+claim["port_slot"]*64
        for rank,chip in enumerate(claim["boards"]):
            argv=[str(RUNQ),"--json","submit","--key",key+"-r"+str(rank),"--backend","npu","--target",f"npu:{chip}",
                  "--threads",str(case["threads"]),"--ram-mib",str(case["ram_mib"]),"--hbm-mib",str(case["hbm_mib"]),
                  "--priority",str(claim["priority"]),"--estimated-seconds",str(claim["seconds"])]
            for variable in (f"OMP_NUM_THREADS={case['threads']}",f"MKL_NUM_THREADS={case['threads']}","OPENBLAS_NUM_THREADS=1",
                             f"HCCL_NPU_SOCKET_PORT_RANGE={ports}-{ports+23}",f"HCCL_HOST_SOCKET_PORT_RANGE={ports+24}-{ports+47}"):
                argv.extend(("--env",variable))
            argv+=["--","bash",str(release/"tide_local_npu.sh"),sys.executable,"-B","-u",
                   str(release/"tide_segmented_worker.py"),str(area),owner["plan"],claim["case"],str(rank),
                   str(claim["generation"]),"--until",str(claim["until"]),"--account-claim",str(owner_file)]
            ids.append(json.loads(subprocess.check_output(argv,cwd=area,timeout=45))["id"])
        return dict(key=key,ids=ids,plan=owner["plan"])

    def inspect(self, claims):
        reply={}
        for key,c in claims.items():
            area=self.home/"models"/c["binding"]
            out=area/"out"/c["case"]
            p=out/"progress-0.json"
            faults=list(out.glob("failure-g"+str(c["generation"])+"-r*.json"))
            reply[key]=dict(result=endpoint(area,c["case"],c["until"]) if (area/"plan.json").is_file() else None,
                            progress=read(p) if p.exists() else None,error=read(faults[0])["trace"][-1000:] if faults else None)
        return reply

    def publish(self,h,case,limit,rec):
        from tide_calibration_finish import archive_record
        from tide_calibration_products import case_products
        area=self.home/"models"/h
        data=case_products(area,case,limit,{})
        hashes=[r["sha256"] for r in rec["checkpoints"]]
        require(data["checkpoint_sha256"]==hashes and sha(area/"plan.json")==rec["plan"],"local endpoint differs")
        for r in rec["checkpoints"]:
            checksum=r["sha256"]; path=Path(r["path"]);key=object_key(checksum)
            self.ctl.east.put_file(key,path,sha256=checksum)
            observed=self.ctl.east.stream(key,expected=checksum)
            write(self.ctl.control/"east-objects"/(checksum+".json"),
                  dict(sha256=checksum,size=observed["size"],uri=self.ctl.east.uri(key),verified=time.time()))
        prefix=PREFIX+"/segmented/20261130/"
        self.ctl.east.put_bytes(prefix+"model-plans/"+h+".json",data["model_plan"].encode())
        fname=f"{case}@{limit}.json"
        for group,folder,body in (("rank-records","rank-records",dict(binding=h,plan=rec["plan"],case=case,tokens=limit,records=data["records"])),
                                  ("endpoints","published",dict(binding=h,case=case,tokens=limit,plan=rec["plan"],hashes=hashes,endpoint=rec))):
            archive_record(self.ctl.east,prefix+group+"/"+h+"/"+fname,self.ctl.area/folder/h/fname,body)

    def confirmation(self,node,payload):
        from tide_calibration import board_room
        seal = payload["seal"]
        checksum=payload["seal_sha"]
        require(hashlib.sha256(wire(seal)).hexdigest()==checksum,"confirmation seal changed")
        guard=self.home/"confirmation"/checksum
        install(guard/"list.json",wire(seal))
        worker=self.release/"tide_calibration_products.py"
        require(sha(worker)==seal["confirmation_worker_sha256"],"confirmation executable changed")
        known={j["key"] for j in node["queue"]["tasks"]}
        used=set();replies={}
        for mid,claim in payload["items"].items():
            result=guard/"results"/(ident(mid)+".json")
            if result.is_file():
                replies[mid]={"result":read(result)}
                continue
            if claim["key"] in known or len(used)>=node["slots"]:
                continue
            entry=seal["models"][mid]; area=self.home/"models"/entry["binding"]
            case=read(area/"plan.json")["cases"][entry["case"]]
            chips=board_room(node,used,case["hbm_mib"],1,case["ram_mib"])
            if chips:
                used.update(chips)
                args=[str(RUNQ),"--json","submit","--key",claim["key"],"--target",f"npu:{chips[0]}",
                      "--backend","npu","--threads","4","--ram-mib",str(case["ram_mib"]),"--hbm-mib",str(case["hbm_mib"]),
                      "--priority","850000","--env","OMP_NUM_THREADS=4","--env","MKL_NUM_THREADS=4","--env","OPENBLAS_NUM_THREADS=1",
                      "--","bash",str(self.release/"tide_local_npu.sh"),sys.executable,"-B",str(worker),str(area),
                      checksum,mid,claim["key"],"--account"]
                replies[mid]={"submitted":json.loads(subprocess.check_output(args,cwd=area,timeout=45))}
        return replies
