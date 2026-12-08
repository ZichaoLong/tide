"""Validate sealed held-out evaluations and recover the pre-006 process-exit error."""
import ast
import hashlib
import math
import os

from .assets import read
from .ledger import Claim, bind, execution_receipt, key, publish, wire
from .sites import INDEPENDENT

SCHEMA = "tide-r3-held-exit-review/v1"
MAX_LINE = 64 * 1024


def require(value, message):
    if not value:
        raise ValueError(message)


def confirmation_product(study, folder, work):
    from tide_calibration_plan import FORMAL, digest
    early = work.get("model_seal")
    seal = digest(early or study.seal)
    record = read(folder / "confirmation" / seal / "results" / (work["model"] + ".json"))
    ev = record["confirmation"]
    formal = study.products[work["binding"], work["case"] + "@" + str(FORMAL)]["endpoint"]
    require(
        record["seal"] == seal and record["model"] == work["model"] and record["binding"] == work["binding"]
        and record["seed"] == 2026112011 and record["parent"] == formal["checkpoints"][0]["sha256"]
        and record["coverage"] == formal["coverage"] and record["training_tokens"] == 0
        and ev["split"] == "confirmation" and ev["status"] == "completed" and ev["tokens"] == 131072
        and math.isfinite(ev["nll"]) and record["finite_parameters"] and record["causality"]["within_tolerance"],
        "invalid independent confirmation",
    )
    if early:
        from tide_calibration_rules import formal_entry
        from .sites import model_seal
        binding, mid = work["binding"], work["model"]
        entry = formal_entry(mid, binding, study.decisions[binding], formal)
        require(early == model_seal(study.exchange.scope, study.exchange.proof.seal_hashes, mid, entry)
                and early == read(folder / "confirmation" / seal / "list.json")
                and record["formal"] == entry["old_formal_sha256"] and record["plan"] == entry["plan"]
                and record["queue_key"] == folder.name and ev["requested_tokens"] == 131072 and ev["nll"] >= 0,
                "逐模型确认与本代原始回执不符")
        return {**record, "model_seal": early}
    return record


def review_claim(source):
    return Claim(source.task, source.generation + 1, key(SCHEMA + "/" + source.token)[:32])


def printed_result(path):
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - MAX_LINE - 1))
        lines = stream.read().rstrip().splitlines()
    require(lines and len(lines[-1]) <= MAX_LINE, "缺少旧入口打印的完整结果")
    return lines[-1].decode()


def reviewed_attempt(owner, decision, assignment, blocked, previous_site, allocation):
    """Recheck the small original evidence, also during detached verification."""
    proof = decision["confirmation_review"]
    source = Claim(*(blocked[k] for k in ("task", "generation", "owner")))
    require(owner == vars(review_claim(source)) and decision["status"] == "completed"
            and proof["schema"] == SCHEMA and proof["blocked_sha256"] == hashlib.sha256(wire(blocked)).hexdigest()
            and blocked["status"] == "blocked" and blocked["reason"] == "runq rank state ['failed']"
            and blocked["product"] is None, "复核与上一代退出裁决不符")
    work, queue = proof["work"], proof["runq"]
    require(all(previous_site[k] == v for k, v in vars(source).items())
            and assignment == {**previous_site, **owner}
            and (work["site"], work["ownership_epoch"], work["policy_revision"]) ==
                (assignment["site"], assignment["epoch"], assignment["policy_revision"])
            and work["kind"] == "held" and work["world"] == 1 and work["name"] == source.task == "held/" + work["model"],
            "复核与原确认任务、站点或策略不符")
    product = decision["product"]
    runtime = allocation.get("device_runtime") or {}
    require(runtime.get("protocol") == INDEPENDENT and int(runtime.get("program_revision") or 0) < 6,
            "该会话没有使用受影响的独立确认入口")
    require(queue["state"] == "failed" and queue["rc"] == 1 and queue["reason"] == "rank 0 exited 1"
            and queue["key"] == product["queue_key"] == source.token and str(queue["id"]) == product["runq"]
            and product["execution"] == execution_receipt(work, queue)
            and product["model"] == work["model"] and product["binding"] == work["binding"]
            and product["execution_profile"]["threads"] == work["threads"]
            and product["execution_profile"]["backend"] == work["backend"] == "npu"
            and allocation["name"] == product["job"] and allocation["release"] == assignment["release"]
            and allocation["backend"] == assignment["site"] and allocation["name"].endswith("-" + source.owner),
            "原确认回执、失败进程与会话身份不符")
    line = proof["printed_result"]
    require(isinstance(line, str) and len(line.encode()) <= MAX_LINE and line.startswith("{"),
            "进程退出日志不符合旧入口的结果字典特征")
    raw = {k: v for k, v in product.items() if k != "execution"}
    try:
        printed = ast.literal_eval(line)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ValueError("退出日志末行不是完整的结果字典") from error
    require(printed == raw, "退出时打印的结果与落盘评估回执不一致")
    return source.token


def recover_one(study, checkpoints, name):
    ledger = study.ledger
    generation, blocked, active = ledger.inspect(name)
    if active or not blocked or blocked["status"] != "blocked":
        return False
    source = Claim(name, generation, blocked["owner"])
    folder = checkpoints / "attempts" / source.token
    previous = ledger.files(name, generation)
    require(read(previous / "owner.json") == vars(source), "原确认代次与裁决不符")
    site = read(previous / "site.json")
    allocation = read(study.results / "sessions" / source.owner / "allocation.json")
    work = read(folder / "task.json")
    entry = study.seal["models"][name[5:]]
    require(work["model"] == name[5:] and work["kind"] == "held" and work["binding"] == entry["binding"]
            and work["case"] == entry["case"] and work["limit"] == entry["tokens"], "该次确认不属于当前封存名单")
    product = confirmation_product(study, folder, work)
    require(product["plan"] == entry["plan"] and product["formal"] == entry["old_formal_sha256"]
            and product["confirmation"]["requested_tokens"] == 131072
            and product["confirmation"]["nll"] >= 0, "原确认结果与冻结配方不符")
    queue = read(folder / "runq-receipt.json")
    product["execution"] = execution_receipt(work, queue)
    proof = dict(schema=SCHEMA, blocked_sha256=hashlib.sha256(wire(blocked)).hexdigest(), work=work,
                 runq=queue, printed_result=printed_result(folder / "rank-0.log"))
    claim = review_claim(source)
    assignment = {**site, **vars(claim)}
    decision = dict(**vars(claim), status="completed", product=product, reason=None, failures=0, recovery=None,
                    confirmation_review=proof)
    reviewed_attempt(vars(claim), decision, assignment, blocked, site, allocation)
    # Prepare the complete verification generation before exposing the ordinary retry permit.
    # A repeated review uses the same identity; an actual worker retains any claim it won.
    dest = ledger.files(name, claim.generation)
    path = dest / "owner.json"
    if not publish(path, vars(claim), exclusive=not ledger.static) and read(path) != vars(claim):
        return False
    bind(dest / "site.json", assignment, not ledger.static)
    if not ledger.decide(claim, "completed", product=product, confirmation_review=proof):
        if read(dest / "decision.json") != decision:
            return False
    ledger.retry_blocked(name, generation)
    return True


def recover_confirmations(study, checkpoints, only=None):
    scope = getattr(study.exchange, "scope", None)
    if only and (not only.startswith("held/") or scope and only[5:] not in scope["models"]):
        raise ValueError("--task 需要本站的 held/模型ID")
    study.refresh()
    if scope and not study.seal:
        # A controller can exit after the final training receipt and before publishing the roster.
        study.ready(set())
    if not scope or not study.seal:
        return dict(status="waiting_for_site_seal", recovered=[], skipped={}, site_final=False)
    recovered, skipped = [], {}
    for model in scope["models"]:
        name = "held/" + model
        if name not in study.blocked or only and name != only:
            continue
        try:
            if recover_one(study, checkpoints, name):
                recovered.append(name)
            else:
                skipped[name] = "其他会话已处理或正在接续"
        except (OSError, KeyError, ValueError, TypeError, SyntaxError, RecursionError) as error:
            skipped[name] = str(error)
    study.ready(set())
    return dict(recovered=recovered, skipped=skipped, confirmations=len(study.confirmed), site_final=study.finish())
