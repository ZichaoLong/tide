"""Translate a single owned generation into frozen worker commands and validate its products."""

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time

from .assets import read, sha
from .ledger import bind, preserve, wire
import runtime_migration3 as migration
from tide_calibration_node import endpoint, prepare
from tide_calibration_plan import MI, SCREEN, FOLLOW, FORMAL, digest
from tide_cloud_node import hydrate
from tide_portable import require


class Execution:
    def __init__(self, study, objects, checkpoints, cache, programs=None, *, allocation=None):
        self.study, self.release, self.objects = study, study.release, objects
        self.entrypoint = (programs or self.release) / "job.py"
        self.allocation = allocation
        self.checkpoints, self.cache = checkpoints, cache
        self.static = study.ledger.static
        self.data_inputs = {
            h: objects / h for h, row in read(self.release / "objects.json").items() if "data" in row["roles"]
        }

    def folder(self, claim):
        return self.checkpoints / "attempts" / claim.token

    def blob(self, h):
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("invalid input digest")
        p = self.objects / h
        if not p.is_file():
            p = self.checkpoints / "objects" / h
        if not p.is_file():
            raise FileNotFoundError(p)
        return p

    def pin_ranks(self, area, rec):
        for r in rec["ranks"]:
            h = r["sha256"]
            p = area / "out" / rec["case"] / "checkpoints" / Path(r["path"]).name
            if not p.is_file():
                p = self.blob(h)
            preserve(self.checkpoints / "objects", p, h, static=self.static)

    def recovery(self, claim, *, through=None):
        a = self.folder(claim)
        if not (a / "task.json").is_file():
            return None
        w = read(a / "task.json")
        if w["name"] != claim.task:
            raise ValueError("wrong checkpoint owner")
        if w["kind"] == "held":
            return None
        for suffix in ("", "-previous"):
            try:
                point = self.saved(a, w, suffix)
                if through is None or point["record"]["tokens"] <= through:
                    return point
            except FileNotFoundError:
                continue
            except (KeyError, TypeError, ValueError) as error:
                print(f"skipping invalid checkpoint for {w['name']}: {error}", file=sys.stderr)
        return None

    def saved(self, a, w, suffix):
        if w["kind"] == "native":
            obs = read(a / "output" / ("resume-observation" + suffix + ".json"))
            cp = obs["checkpoint"]
            plan = read(a / "runtime-plan.json")
            require(
                obs["task_sha256"] == plan["fingerprint"]
                and obs["execution_runtime"]["runtime_plan_sha256"] == sha(a / "runtime-plan.json"),
                "unbound live checkpoint",
            )
            preserve(
                self.checkpoints / "objects",
                a / "output/checkpoints" / Path(cp["path"]).name,
                cp["sha256"],
                static=self.static,
            )
            return dict(
                kind="native",
                resume=dict(sha256=cp["sha256"], size=cp["size_bytes"], steps=cp["steps"]),
                plan_owner=a.name,
                plan_sha256=sha(a / "runtime-plan.json"),
                observation=obs,
            )
        area = a / "models" / w["binding"]
        rec = read(area / "out" / w["case"] / ("resume" + suffix + ".json"))
        require(
            rec["plan"] == sha(area / "plan.json")
            and rec["case"] == w["case"]
            and len(rec["ranks"]) == w["world"]
            and all(r["tokens"] == rec["tokens"] and r["coverage"] == rec["coverage"] for r in rec["ranks"]),
            "incomplete checkpoint group",
        )
        self.pin_ranks(area, rec)
        return dict(kind="segment", record=rec)

    def native(self, a, w, recovery, resume_from=None):
        r = self.study.data["native"][w["model"]]
        fp = r["fingerprint"]
        request = self.release / "native" / (fp + ".json")
        require(
            sha(request) == self.study.manifest["files"]["native/" + request.name]["sha256"],
            "native dispatch changed",
        )
        spec = read(request)
        d = spec["descriptor"]
        task = json.loads(base64.b64decode(d["task_bytes"]))
        require(
            task["id"] == w["name"] and task["model_id"] == w["model"] and fp == d["fingerprint"],
            "wrong native task",
        )
        base = hydrate(
            self.cache / "native" / fp,
            None,
            {**d, "resume": None},
            bases=self.release / "payload/bases",
            resolve_blob=lambda r: self.blob(r["sha256"]),
        )
        plan = spec["plan"]
        resume = d.get("resume")
        if recovery:
            require(recovery["kind"] == "native", "wrong native recovery kind")
            p = self.checkpoints / "attempts" / recovery["plan_owner"] / "runtime-plan.json"
            require(sha(p) == recovery["plan_sha256"], "wrong predecessor plan")
            old = read(p)
            event = recovery["observation"]
            body = wire(event)
            plan = {
                **old,
                "prior_results": [
                    *old["prior_results"],
                    dict(
                        path=recovery["plan_owner"] + "/resume-observation.json",
                        sha256=hashlib.sha256(body).hexdigest(),
                        json=body.decode(),
                    ),
                ],
            }
            plan["reserved_evaluation_tokens"] = (
                old["reserved_evaluation_tokens"] + old["evaluation"]["additional_reservation"]
            )
            resume = recovery["resume"]
        if self.allocation and self.allocation.get("image") == migration.EFS_910B_IMAGE and plan.get("placement") == "efs":
            # Bind this attempt to its worker image; predecessor receipts keep their own images.
            plan = {**plan, "image": self.allocation["image"], "image_digest": self.allocation["image_digest"]}
        if recovery:
            history = migration.history_for(plan, task, fp)
            plan["evaluation"] = migration.evaluation_plan(task, history, plan["reserved_evaluation_tokens"])
        bind(a / "runtime-plan.json", plan, not self.static)
        plan_sha = sha(a / "runtime-plan.json")
        plan, history = migration.read_plan(a / "runtime-plan.json", plan_sha, task, fp)
        require(
            plan["evaluation"]["future_upper_bound"] <= r["evaluation_limit"]
            and bool(history) == bool(resume)
            and (not history or resume["sha256"] == history[-1]["checkpoint"]["sha256"]),
            "native continuation or booking differs",
        )
        worker = self.release / "worker/tide_portable.py"
        if (self.entrypoint.parent / "runtime_migration3.py").is_file():
            worker = self.entrypoint.parent / "tide_portable.py"
        cmd = [
            sys.executable,
            "-B",
            "-u",
            str(worker),
            "worker",
            "--frozen",
            str(base),
            "--task",
            w["name"],
            "--fingerprint",
            fp,
            "--output",
            str(a / "output"),
            "--device",
            "cpu" if w["backend"] == "cpu" else "npu:0",
            "--deadline-unix",
            "inf",  # The frozen native worker takes a numeric upper bound.
            "--runtime-plan",
            str(a / "runtime-plan.json"),
            "--runtime-plan-sha",
            plan_sha,
        ]
        if resume:
            cmd += [
                "--resume",
                str(resume_from or self.blob(resume["sha256"])),
                "--resume-sha",
                resume["sha256"],
            ]
        return [cmd]

    def restored(self, rec):
        return {**rec, "ranks": [{**r, "path": str(self.blob(r["sha256"]))} for r in rec["ranks"]]}

    def install_product(self, area, p):
        rec = p["endpoint"]
        out = area / "out" / rec["case"]
        out.mkdir(parents=True, exist_ok=True)
        for n, v in p["records"].items():
            if n == "resume.json":
                v = self.restored(v)
            if n == "prefix.json":
                v = {**v, "checkpoint": {**v["checkpoint"], "path": str(self.blob(v["checkpoint"]["sha256"]))}}
            bind(out / n, v, not self.static)
        local = {**rec, "checkpoints": [{**r, "path": str(self.blob(r["sha256"]))} for r in rec["checkpoints"]]}
        bind(out / f"endpoint-{rec['tokens']}.json", local, not self.static)

    def segment(self, a, w, recovery, g):
        b = w["binding"]
        spec = self.study.spec(b)
        case = w["case"]
        c = spec["cases"][case]
        template = prepare(
            self.release, None, self.cache, spec, b, self.release / "worker", local_inputs=self.data_inputs
        )
        area = a / "models" / b
        area.mkdir(parents=True, exist_ok=True)
        for name in ("plan.json", "spec.json"):
            shutil.copyfile(template / name, area / name)
        (area / "frozen").symlink_to(template / "frozen", target_is_directory=True)
        out = area / "out" / case
        out.mkdir(parents=True, exist_ok=True)
        if c.get("parent"):
            p = c["parent"]
            target = area / p["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(self.blob(p["sha256"]))
        if c.get("prefix_case"):
            self.install_product(area, self.study.products[b, c["prefix_case"] + "@" + str(MI)])
        if c["kind"] == "formal":
            d = self.study.decisions[b]
            require(
                spec["formal_sha256"] == d["old_formal_sha256"]
                and d["model_binding"] == b
                and (d["batch"], d["ranks"]) == (c["batch"], c["ranks"]),
                "missing selected formal recipe",
            )
            bind(a / "recipe.json", d, not self.static)
        if w["kind"] == "held":
            seal = self.study.seal
            h = digest(seal)
            bind(a / "confirmation" / h / "list.json", seal, not self.static)
            self.install_product(area, self.study.products[b, case + "@" + str(FORMAL)])
            return [
                [sys.executable, "-B", str(self.entrypoint), "_held", str(area), h, w["model"], a.name]
            ]
        start = self.segment_resume(w, recovery)
        if start:
            anchor = self.study.data.get("warm_starts", {}).get(b + "/" + case)
            if anchor and start == anchor["resume"]:
                bind(a / "local-anchor.json", dict(binding=b, case=case, tokens=start["tokens"],
                                                   result=anchor["result_sha256"]), not self.static)
            require(
                start["plan"] == sha(area / "plan.json")
                and start["case"] == case
                and len(start["ranks"]) == w["world"],
                "resume belongs to a different plan or rank set",
            )
            bind(out / "resume.json", self.restored(start), not self.static)
        return [
            [
                sys.executable,
                "-B",
                str(self.entrypoint),
                "_rank",
                str(area),
                sha(area / "plan.json"),
                case,
                str(i),
                str(g),
                str(w["limit"]),
            ]
            for i in range(w["world"])
        ]

    def segment_resume(self, w, recovery):
        b, case, limit = w["binding"], w["case"], w["limit"]
        if w.get("k1_probe"):
            return None  # The first four-rank wall clock and HBM peaks must cover the whole screen.
        if recovery:
            return recovery["record"]
        paused = self.study.initial_resume(b, case, limit)
        if paused:
            return paused
        if limit == FOLLOW:
            return self.study.products[b, case + "@" + str(SCREEN)]["records"]["resume.json"]
        return None

    def commands(self, w, claim, recovery, resume_from=None):
        a = self.folder(claim)
        a.mkdir(parents=True, exist_ok=True)
        bind(a / "task.json", w, not self.static)
        if w["kind"] == "native":
            return self.native(a, w, recovery, resume_from)
        return self.segment(a, w, recovery, claim.generation)

    def product(self, w, claim):
        a = self.folder(claim)
        if w["kind"] == "native":
            v = read(a / "output/project-verdict.json")
            n = self.study.data["native"][w["model"]]
            result = read(a / "output/result.json")
            require(
                v["status"] == "completed"
                and v["task"] == w["name"]
                and v["fingerprint"] == n["fingerprint"]
                and result["status"] == "completed"
                and result["training"]["tokens"] == FORMAL
                and result["model_id"] == w["model"]
                and result["validation_final"]["tokens"] == 16384
                and math.isfinite(result["validation_final"]["nll"]),
                "original B endpoint has not passed",
            )
            cp = result["checkpoint"]
            preserve(
                self.checkpoints / "objects",
                a / "output/checkpoints" / Path(cp["path"]).name,
                cp["sha256"],
                static=self.static,
            )
            return dict(
                fingerprint=n["fingerprint"],
                nll=result["validation_final"]["nll"],
                result=sha(a / "output/result.json"),
                checkpoint=cp["sha256"],
                attempt=claim.token,
                evaluation=result["evaluation"],
            )
        b, case, limit = w["binding"], w["case"], w["limit"]
        if w["kind"] == "held":
            h = digest(self.study.seal)
            rec = read(a / "confirmation" / h / "results" / (w["model"] + ".json"))
            ev = rec["confirmation"]
            formal = self.study.products[b, case + "@" + str(FORMAL)]["endpoint"]
            require(
                rec["seal"] == h
                and rec["model"] == w["model"]
                and rec["binding"] == b
                and rec["seed"] == 2026112011
                and rec["parent"] == formal["checkpoints"][0]["sha256"]
                and rec["coverage"] == formal["coverage"]
                and rec["training_tokens"] == 0
                and ev["split"] == "confirmation"
                and ev["status"] == "completed"
                and ev["tokens"] == 131072
                and math.isfinite(ev["nll"])
                and rec["finite_parameters"]
                and rec["causality"]["within_tolerance"],
                "invalid independent confirmation",
            )
            return rec
        area = a / "models" / b
        out = area / "out" / case
        c = self.study.spec(b)["cases"][case]
        rec = endpoint(area, case, limit)
        require(
            rec
            and rec["model"] == w["model"]
            and rec["tokens"] == limit
            and rec["plan"] == sha(area / "plan.json"),
            "unqualified rank set",
        )
        names = ["resume.json", f"selection-{limit}.json"]
        done = [
            (f"done-{i}.json" if limit == c["target"] else f"done-{limit}-{i}.json") for i in range(w["world"])
        ]
        names.extend(done)
        if c["kind"] == "prefix":
            names.append("prefix.json")
        records = {n: read(out / n) for n in names}
        require(
            all(
                part["generation"] == claim.generation
                and part["task_id"] == c["task"]
                and part["tokens"] == limit
                for part in rec["checkpoints"]
            )
            and records[f"selection-{limit}.json"]["tokens"] == limit
            and rec["world"] == w["world"]
            and rec["case"] == case
            and rec["batch"] == c["batch"],
            "rank generation or scientific exposure differs",
        )
        if c["kind"] == "development":
            sample = [records[n]["efs_timing"] for n in done]
            require(
                all(
                    v["begin"] == limit - MI // 8
                    and v["end"] == v["measured_to"] == limit
                    and v["seconds"] > 0
                    and v["site"] == sample[0]["site"]
                    for v in sample
                ),
                "incomparable calibration timing",
            )
            rec = {**rec, "rate": (MI // 8) / max(v["seconds"] for v in sample), "efs_timing": sample}
        self.pin_ranks(area, records["resume.json"])
        product = dict(endpoint=rec, records=records, attempt=claim.token)
        if w.get('k1_probe'):
            first = [out / f'first-g{claim.generation}-r{i}.json' for i in range(w['world'])]
            require(all(p.is_file() for p in first), 'missing first-update probe measurements')
            product['first_updates'] = [read(p) for p in first]
        return product


def run_rank(area, plan, case, rank, generation, limit):
    from .dispatch import rank_capacity_observation

    rank_capacity_observation(area, rank)
    from tide_segmented_worker import main
    world = read(area / "plan.json")["cases"][case]["ranks"]
    peers = area / "arrivals"
    entry = dict(
        rank=rank,
        chip=int(os.environ["RUNQ_PHYSICAL_CHIP"]) if os.environ.get("RUNQ_DEVICE") == "npu:0" else None,
        job=os.environ["MAFLOW_RUN"],
        host=socket.gethostname(),
    )
    bind(peers / f"{rank}.json", entry, os.environ.get("TIDE_EFS_STATIC") != "1")
    deadline = time.monotonic() + 240
    while not all((peers / f"{i}.json").is_file() for i in range(world)):
        if time.monotonic() > deadline:
            raise TimeoutError("runq rank group admission timed out")
        time.sleep(0.25)
    arrivals = [read(peers / f"{i}.json") for i in range(world)]
    require(
        len({r["chip"] for r in arrivals}) == world
        and (entry["chip"] is not None or (world == 1 and os.environ.get("RUNQ_DEVICE") == "cpu"))
        and all(
            r["job"] == entry["job"] and r["host"] == entry["host"] and r["rank"] == i
            for i, r in enumerate(arrivals)
        ),
        "rank group placement differs",
    )
    sys.argv = [sys.argv[0], str(area), plan, case, str(rank), str(generation), "--until", str(limit)]
    main(deadline=math.inf)
