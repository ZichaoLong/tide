"""Reconcile completed attempts for one enrolled development recipe on the target EFS."""
import hashlib
import re
import time

from .assets import read
from .capacity import SCREEN, FOLLOW, build_target_oom, validate_review
from .dispatch import group_profile
from .ledger import Claim, bind, publish, wire


class OomReviews:
    def __init__(self, study, checkpoints):
        self.study = study
        self.checkpoints = checkpoints
        self.directory = study.directory / "oom-reviews"
        self.release = study.exchange.identity["release"]
        self.unavailable = {}
        self.next_scan = {}

    def request(self, model, batch, ranks, *, binding=None):
        study = self.study
        if model not in study.exchange.scope["models"]:
            raise ValueError(f"本目标站的模型名单中没有 {model}")
        row = study.models[model]
        active = row.get("development_binding", row["binding"])
        trial = getattr(study,'trial',None)
        if binding is None:
            binding = active
        elif binding != active and not (trial and model == trial.spec['model'] and binding in trial.keys):
            raise ValueError('复核所用的模型绑定不在本批或 K1 登记中')
        if [batch, ranks] not in study.spec(binding)["candidates"]:
            raise ValueError(f"{model} 没有 {batch}/{ranks} 这一开发候选")
        return dict(model=model, binding=binding, batch=batch, ranks=ranks, release=self.release)

    def enroll_legacy(self, trial):
        request = self.request(trial.spec['model'], 32, 4, binding=trial.enrollment['old'])
        return bind(self.directory / self.filename(request), request, not self.study.ledger.static)

    def enroll(self, model, recipe):
        if not re.fullmatch(r"[1-9]\d*/[1-9]\d*", recipe):
            raise ValueError("配方格式为 全局batch/rank数，例如 32/4")
        request = self.request(model, *map(int, recipe.split("/")))
        path = self.directory / self.filename(request)
        bind(path, request, not self.study.ledger.static)
        return request

    @staticmethod
    def filename(request):
        return "{binding}-g{batch}r{ranks}.json".format(**request)

    def review_attempt(self, request, claim, directory, decision):
        folder = self.checkpoints / "attempts" / claim.token
        work = read(folder / "task.json")
        if (work["name"] != claim.task or work["binding"] != request["binding"] or work["model"] != request["model"]
                or work["site"] != "target-npu" or work["kind"] != "segment" or work["world"] != request["ranks"]):
            raise ValueError("现场任务与本代目标站认领或冻结配方不符")
        receipt = read(folder / "runq-receipt.json")
        profile = group_profile(folder, receipt["placements"])
        raw = build_target_oom(work, claim, folder, receipt, profile, self.release, read_worker=True)
        if (raw["batch"], raw["ranks"]) != (request["batch"], request["ranks"]):
            raise ValueError("现场 batch 或 rank 数与登记的配方不同")
        assignment = read(directory / "site.json")
        allocation = read(self.study.results / "sessions" / claim.owner / "allocation.json")
        if (any(assignment[k] != v for k, v in vars(claim).items()) or assignment["site"] != "target-npu"
                or assignment["epoch"] != 0 or assignment["release"] != self.release or allocation["release"] != self.release
                or any(allocation[k] != profile[k] for k in ("image_digest", "runtime"))):
            raise ValueError("认领的站点、镜像或运行栈与本代现场不同")
        review = dict(**vars(claim), status="reviewed", decision_sha256=hashlib.sha256(wire(decision)).hexdigest(),
                      capacity_oom=raw)
        validate_review(review, decision)
        return review

    def inspect(self, request, claim, directory, decision, *, write):
        ledger = self.study.ledger
        key = (claim.task, claim.generation)
        if not decision:
            return "在途，保留这次认领"
        if any(decision[k] != v for k, v in vars(claim).items()):
            raise ValueError("原裁决与本代认领不符")
        if decision.get("capacity_oom"):
            return "原裁决已有独占 OOM 证明"
        if decision["status"] not in ("retry", "blocked"):
            return {"completed": "完成", "fenced": "失联关闭", "released": "已释放"}.get(decision["status"], decision["status"])
        if key in ledger.capacity_failures:
            return "已复核独占 OOM"
        path = directory / "capacity-review.json"
        if path.is_file():
            review = read(path)
        elif not write:
            return "待复核"
        else:
            # A missing EFS record can become visible later. Avoid reopening every
            # rank's files on every scheduler poll while retaining that recovery path.
            last, message = self.unavailable.get(key, (0, ""))
            if message and time.monotonic() - last < 60:
                return message
            try:
                review = self.review_attempt(request, claim, directory, decision)
            except (OSError, KeyError, TypeError, ValueError) as error:
                message = f"未登记容量不足 · {error}"
                self.unavailable[key] = (time.monotonic(), message)
                return message
            if not publish(path, review, exclusive=not ledger.static):
                review = read(path)
        validate_review(review, decision)
        raw = review["capacity_oom"]
        if any(raw[k] != request[k] for k in ("release", "binding", "model", "batch", "ranks")):
            raise ValueError("已有复核回执属于其他发布、模型或配方")
        ledger.capacity_failures[key] = review
        return f"已复核独占 OOM · {raw['profile']['chip_model']} · rank {raw['log']['rank']}"

    def scan(self, *, write=False, only=None):
        rows = []
        if only is None:
            now = time.monotonic()
            if now < self.next_scan.get(write, 0):
                return rows
            self.next_scan[write] = now + 10
        for path in sorted(self.directory.glob("*.json")):
            request = read(path)
            if only is not None and request != only:
                continue
            if (request != self.request(request["model"], request["batch"], request["ranks"], binding=request["binding"])
                    or path.name != self.filename(request)):
                raise ValueError(f"登记的容量复核与冻结发布不符 {path}")
            for seed in range(2):
                case = f"s{seed}-g{request['batch']}r{request['ranks']}"
                for limit in (SCREEN, FOLLOW):
                    name = f"seg/{request['binding']}/{case}@{limit}"
                    generation = 1
                    while True:
                        directory = self.study.ledger.files(name, generation)
                        owner = directory / "owner.json"
                        if not owner.is_file():
                            break
                        claim = Claim(**read(owner))
                        if (claim.task != name or claim.generation != generation or not claim.owner
                                or claim.owner in (".", "..") or "/" in claim.owner):
                            raise ValueError(f"容量复核的认领路径与身份不符 {owner}")
                        path_decision = directory / "decision.json"
                        decision = read(path_decision) if path_decision.is_file() else {}
                        status = self.inspect(request, claim, directory, decision, write=write)
                        if only is not None:
                            rows.append(f"{case}@{limit} · 第 {generation} 代 · {status}")
                        if not decision or decision["status"] == "completed" or (
                                decision["status"] == "blocked" and not (directory / "retry.json").is_file()):
                            break
                        generation += 1
        return rows
