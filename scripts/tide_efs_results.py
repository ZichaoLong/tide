"""Export an R3 EFS evidence bundle on a mounted client with just Python's standard library."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def archive_bytes(archive, name, data):
    if archive is None:
        return
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o600
    archive.addfile(entry, io.BytesIO(data))


def archive_json(archive, path, name):
    data = path.read_bytes()
    value = json.loads(data)
    archive_bytes(archive, name, data)
    return value


def accepted_attempts(archive, state, results, states, blocked):
    for folder in sorted((state / "tasks").glob("*")):
        generation = 1
        while (folder / str(generation) / "owner.json").is_file():
            src = folder / str(generation)
            dest = f"state/tasks/{folder.name}/{generation}/"
            owner = archive_json(archive, src / "owner.json", dest + "owner.json")
            task = owner["task"]
            check(owner["generation"] == generation and sha(task.encode()) == folder.name
                  and Path(owner["owner"]).name == owner["owner"], "认领身份不符 " + dest)
            if not (src / "decision.json").is_file():
                states["claimed"] += 1
                break
            rec = archive_json(archive, src / "decision.json", dest + "decision.json")
            check(all(rec[k] == owner[k] for k in ("task", "owner", "generation")), "裁决身份不符 " + dest)
            status = rec["status"]
            states[status] += 1
            if status == "blocked":
                permit = src / "retry.json"
                if not permit.is_file():
                    blocked[task] = rec["reason"]
                    break
                value = archive_json(archive, permit, dest + "retry.json")
                check(value == dict(task=task, generation=generation, blocked_sha256=sha(wire(rec))),
                      "人工重试授权与阻塞裁决不符 " + task)
                generation += 1
                continue
            if status != "completed":
                check(status in ("released", "retry", "fenced"), "未知裁决 " + status)
                generation += 1
                continue
            product = rec["product"]
            receipt = dict(task=task, generation=generation, product=product)
            cached = results / "accepted" / (folder.name + ".json")
            if archive is None:
                check(cached.is_file(), "返回包缺少接受回执 " + task)
            if cached.is_file():
                check(json.loads(cached.read_bytes()) == receipt, "接受回执与裁决不符 " + task)
            archive_bytes(archive, "results/accepted/" + folder.name + ".json", wire(receipt))
            yield task, product, f"{folder.name}-g{generation}-{owner['owner']}"
            break


def verify_final(final, cohort, models, recipes, originals, formals, held):
    check(cohort and final["cohort"] == sha(wire(cohort)) and cohort["models"].keys() == models
          and held.keys() == models and formals.keys() == models and recipes.keys() == models,
          "终态与扫描到的必做证据不全，请核对挂载目录后重新导出")
    is_v1 = final["schema"] == "tide-r3-efs-final/v1"
    check(is_v1 or final["schema"] in ("tide-r3-efs-final/v2", "tide-r3-efs-final/v3", "tide-r3-efs-final/v4"), "未知终态格式")
    final_rows = final["comparisons"] if is_v1 else final["models"]
    check(final_rows.keys() == models, "终态模型名单不一致")
    if is_v1:
        check(originals.keys() == models, "v1 终态缺少原配方结果")
    for mid, entry in final_rows.items():
        seal = cohort["models"][mid]
        check(entry["selected_nll"] == seal["selection_nll"] == formals[mid]
              and entry["confirmation"] == held[mid]
              and entry["decision"] == seal["decision_sha256"] == sha(wire(recipes[mid])),
              "终态数值或配方与逐项证据不符 " + mid)
        if is_v1:
            check(entry["original_nll"] == originals[mid]["nll"] and entry["original"] == originals[mid]["fingerprint"]
                  and entry["delta"] == formals[mid] - originals[mid]["nll"], "v1 配对结果不一致 " + mid)


def collect(archive, run, release, state, checkpoints, results, *, detached=None):
    started = now()
    run_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(run_bytes)
    release_bytes = (release / "release.json").read_bytes()
    catalog = json.loads(release_bytes)
    versions = {"tide-r3-efs-run/" + v: "tide-r3-efs/" + v for v in ("v1", "v2", "v3", "v4")}
    check(manifest["schema"] in versions and versions[manifest["schema"]] == catalog["schema"]
          and manifest["release"] == sha(release_bytes) and manifest["production"] == catalog["production"],
          "运行目录与发布版本不匹配")
    archive_bytes(archive, "run/manifest.json", run_bytes)
    archive_bytes(archive, "release/release.json", release_bytes)

    def frozen(name):
        data = (release / name).read_bytes()
        check(sha(data) == catalog["files"][name]["sha256"], "发布文件校验失败 " + name)
        return data

    layout_file = run / "locations.json"
    if layout_file.exists():
        layout = archive_json(archive, layout_file, "run/locations.json")
        check(layout["release"] == manifest["release"], "运行布局绑定错误")
        if detached is None:
            for role, folder in (("state", state), ("checkpoints", checkpoints), ("results", results)):
                marker = json.loads((folder / ".tide-efs-root.json").read_bytes())
                check(marker == dict(role=role, id=layout["roots"][role], release=manifest["release"]),
                      "请核对共享目录 --" + ("checkpoint" if role == "checkpoints" else role) + "-dir")
    else:
        check(not any((p / f).exists() for p, f in ((state, "tasks"), (results, "accepted"), (results, "final.json"))),
              "已有运行记录但缺少绑定的 locations.json")

    study_bytes = frozen("study.json")
    study = json.loads(study_bytes)
    check(study["deadline"] == manifest["deadline"] and
          (catalog["schema"] != "tide-r3-efs/v4" or manifest["deadline"] is None), "运行截止与发布不一致")
    archive_bytes(archive, "release/study.json", study_bytes)
    static = ["campaign/campaign/" + n + ".json" for n in ("model-manifest", "control-catalog", "stage-a-report")]
    static.extend(n for n in sorted(catalog["files"]) if n.startswith("specs/") and n.endswith(".json"))
    if "policy.json" in catalog["files"]:
        static.append("policy.json")
    for name in static:
        archive_bytes(archive, "release/" + name, frozen(name))

    # Read the batch gate first. New decisions may appear while scanning a live batch.
    final = archive_json(archive, results / "final.json", "results/final.json") if (results / "final.json").is_file() else None
    cohort = archive_json(archive, results / "cohort.json", "results/cohort.json") if (results / "cohort.json").is_file() else None
    cohort_digest = sha(wire(cohort)) if cohort else None
    for path, dest in ((run / "shards.json", "run/shards.json"), (state / "site.json", "state/site.json")):
        if path.is_file():
            archive_json(archive, path, dest)
    if (state / "strategy.json").is_file():
        current = archive_json(archive, state / "strategy.json", "state/strategy.json")
        check((state / "strategies" / (sha(wire(current)) + ".json")).is_file(), "当前派发策略缺少记录")
    for path in sorted((state / "strategies").glob("*.json")):
        value = archive_json(archive, path, "state/strategies/" + path.name)
        check(path.stem == sha(wire(value)), "派发策略摘要不符")
    for path in sorted((results / "sessions").glob("*/allocation.json")):
        archive_json(archive, path, "results/sessions/" + path.parent.name + "/allocation.json")
        sample = path.with_name("status.json")
        if sample.is_file():
            archive_json(archive, sample, "results/sessions/" + path.parent.name + "/status.json")
    for path in sorted((state / "sessions").glob("*.json")):
        archive_json(archive, path, "state/sessions/" + path.name)

    recipes = {}
    for path in sorted((state / "decisions").glob("*.json")):
        recipe = archive_json(archive, path, "state/decisions/" + path.name)
        mid = recipe["model"]
        check(mid not in recipes and path.stem == recipe["model_binding"] == study["models"][mid]["binding"],
              "选方绑定错误 " + path.name)
        recipes[mid] = recipe

    # Collect original B from the audited source and the *accepted* onsite attempt only.
    originals = {}

    def native(mid, record, body, verdict_bytes, task):
        result, verdict = json.loads(body), json.loads(verdict_bytes)
        fp = record["fingerprint"]
        check(sha(body) == record["result"] and result["task_sha256"] == fp == verdict["fingerprint"]
              and result["model_id"] == mid and result["id"] == task == verdict["task"]
              and result["status"] == verdict["status"] == "completed"
              and result["training"]["tokens"] == 12 * 2**20 and result["validation_final"]["tokens"] == 16384
              and result["checkpoint"]["sha256"] == record["checkpoint"]
              and result["validation_final"]["nll"] == record["nll"], "原配方结果或验收记录不符 " + mid)
        check(mid not in originals, "原配方结果重复 " + mid)
        archive_bytes(archive, "native/" + fp + "/result.json", body)
        archive_bytes(archive, "native/" + fp + "/project-verdict.json", verdict_bytes)
        originals[mid] = record

    verdicts = {}
    if detached is None:
        paths = json.loads(frozen("audit/paths.json"))
        for name, h in paths.items():
            if name.endswith("/result.json"):
                verdict = paths.get(name.removesuffix("result.json") + "project-verdict.json")
                if verdict:
                    verdicts[h] = verdict
    for mid, record in study["completed"].items():
        h = record["result"]
        if detached is None:
            body, verdict = frozen("audit/by-sha/" + h), frozen("audit/by-sha/" + verdicts[h])
        else:
            out = detached / "native" / record["fingerprint"]
            body, verdict = (out / "result.json").read_bytes(), (out / "project-verdict.json").read_bytes()
        native(mid, record, body, verdict, json.loads(body)["id"])

    native_ids = {row["task"]: mid for mid, row in study["native"].items()}
    stages, states = Counter(), Counter()
    formals, held, blocked, formal_endpoints = {}, {}, {}, {}
    for task, product, attempt in accepted_attempts(archive, state, results, states, blocked):
        if task in native_ids:
            mid = native_ids[task]
            check(product["attempt"] == attempt and product["fingerprint"] == study["native"][mid]["fingerprint"],
                  "原配方尝试与裁决不符 " + task)
            out = (checkpoints / "attempts" / attempt / "output" if detached is None
                   else detached / "native" / product["fingerprint"])
            native(mid, product, (out / "result.json").read_bytes(), (out / "project-verdict.json").read_bytes(), task)
            stages["original_b"] += 1
        elif task.startswith("held/"):
            mid = product["model"]
            if cohort is None:
                cohort = archive_json(archive, results / "cohort.json", "results/cohort.json")
                cohort_digest = sha(wire(cohort))
            entry = cohort["models"][mid]
            ev = product["confirmation"]
            check(mid in study["models"] and task == "held/" + mid and cohort
                  and product["seal"] == cohort_digest and product["queue_key"] == attempt
                  and product["binding"] == entry["binding"] == study["models"][mid]["binding"]
                  and product["plan"] == entry["plan"] and product["seed"] == entry["seed"] == 2026112011
                  and product["parent"] == entry["checkpoint_sha256"][0]
                  and product["training_tokens"] == 0 and product["finite_parameters"] and product["causality"]["within_tolerance"]
                  and ev["split"] == "confirmation" and ev["status"] == "completed" and ev["tokens"] == 131072
                  and math.isfinite(ev["nll"]) and ev["nll"] >= 0, "确认与封存名单不符 " + task)
            held[mid] = ev["nll"]
            stages["confirmation"] += 1
        else:
            ep = product["endpoint"]
            _, binding, point = task.split("/")
            model = study["models"][ep["model"]]
            expected = model["binding"] if ep["case"].startswith("s2-") else model.get("development_binding", model["binding"])
            check(product["attempt"] == attempt and task.startswith("seg/") and binding == expected
                  and point == f"{ep['case']}@{ep['tokens']}", "分段回执身份不符 " + task)
            if ep["case"].startswith("s2-") and ep["tokens"] == 12 * 2**20:
                check(binding == model["binding"] and ep["model"] not in formals, "正式绑定不符 " + task)
                formals[ep["model"]] = ep["nll"]
                formal_endpoints[ep["model"]] = ep
                stages["new_b"] += 1
            else:
                stages["calibration_or_prefix"] += 1
    if cohort:
        for mid, ep in formal_endpoints.items():
            entry = cohort["models"][mid]
            check(ep["case"] == entry["case"] and ep["plan"] == entry["plan"]
                  and ep["seed"] == entry["seed"] == 2026112011 and ep["tokens"] == entry["tokens"]
                  and ep["selection_tokens"] == 16384 and ep["nll"] == entry["selection_nll"]
                  and ep["world"] == len(entry["checkpoint_sha256"])
                  and [r["sha256"] for r in ep["checkpoints"]] == entry["checkpoint_sha256"],
                  "正式各 rank 端点与封存名单不符 " + mid)
    if final is not None:
        check(final["schema"].rsplit("/", 1)[-1] == catalog["schema"].rsplit("/", 1)[-1], "终态发布版本不符")
        verify_final(final, cohort, study["models"].keys(), recipes, originals, formals, held)
    comparisons = {}
    for mid, row in study["models"].items():
        orig = originals.get(mid)
        selection = formals.get(mid)
        comparisons[mid] = dict(binding=row["binding"], original_nll=orig["nll"] if orig else None,
                                original_result=orig["result"] if orig else None, selected_nll=selection,
                                delta=selection - orig["nll"] if selection is not None and orig else None,
                                confirmation_nll=held.get(mid))
    archive_bytes(archive, "comparisons.json", wire(comparisons))
    summary = dict(schema="tide-r3-results/v1", status="final" if final is not None else "partial",
                   started_utc=started, ended_utc=now(), release=manifest["release"], models=len(comparisons),
                   imported_originals=len(study["completed"]), imported_endpoints=sum(map(len, study["endpoints"].values())),
                   onsite_accepted=dict(stages), originals=len(originals), recipes=len(recipes), new_b=len(formals),
                   confirmations=len(held), paired=sum(r["delta"] is not None for r in comparisons.values()),
                   generations=dict(states), blocked=blocked)
    archive_bytes(archive, "summary.json", wire(summary))
    if detached is not None:
        stored = json.loads((detached / "summary.json").read_bytes())
        check(all(value == stored[k] for k, value in summary.items() if k not in ("started_utc", "ended_utc")),
              "回传摘要与逐项证据不符")
        check(json.loads((detached / "comparisons.json").read_bytes()) == comparisons, "回传配对表与逐项证据不符")
        check(sum(1 for _ in (results / "accepted").glob("*.json")) == sum(stages.values()),
              "返回包包含缺少裁决的接受回执")
        return stored
    return summary


def export(run, release, state, checkpoints, results, output):
    output = output.absolute()
    sidecar = output.with_name(output.name + ".sha256")
    check(not any(c in output.name for c in "\n\r\\"), "请选择常规的输出文件名")
    check(not output.exists() and not sidecar.exists(), "输出已存在，请给本次快照取新文件名")
    with tempfile.TemporaryDirectory(prefix=".r3-results-", dir=output.parent) as tmp:
        staged = Path(tmp) / "archive"
        with tarfile.open(staged, "w:gz", compresslevel=6) as archive:
            summary = collect(archive, run, release, state, checkpoints, results)
        h = hashlib.sha256()
        with staged.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                h.update(block)
        # Exclusive names also work on mounts without hard links; the checksum is published last.
        with output.open("xb"):
            pass
        try:
            os.replace(staged, output)
            with sidecar.open("x", encoding="utf-8") as f:
                f.write(f"{h.hexdigest()}  {output.name}\n")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return dict(**summary, archive=str(output), bytes=output.stat().st_size, sha256=h.hexdigest())


def main():
    parser = argparse.ArgumentParser(description="在挂载 EFS 的客户机上导出 R3 结果、配方和验收记录。")
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--run-dir", type=Path)
    op.add_argument("--check-dir", type=Path, help="在接收端从解包的逐项证据重算汇总及配对表")
    parser.add_argument("--require-final", action="store_true", help="接收端要求全批正式终态")
    parser.add_argument("--release-dir", type=Path, help="默认在相邻 releases/ 中按运行清单摘要选择")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--output", type=Path, help="本次快照的新文件，例如 r3-results.tar.gz")
    args = parser.parse_args()
    try:
        if args.check_dir:
            root = args.check_dir.resolve(strict=True)
            if args.release_dir:
                check(sha((root / "release/release.json").read_bytes()) == sha((args.release_dir / "release.json").read_bytes()),
                      "带回的结果与指定发布不匹配")
            value = collect(None, root / "run", root / "release", root / "state", None, root / "results", detached=root)
            check(not args.require_final or value["status"] == "final", "逐项核对通过，目前只到中期")
            print(json.dumps(value, ensure_ascii=False))
            return
        if not args.output or args.require_final:
            parser.error("导出需要 --output，--require-final 仅用于 --check-dir")
        run = args.run_dir.resolve()
        release = args.release_dir
        if not release:
            expected = json.loads((run / "manifest.json").read_bytes())["release"]
            release = next((p.parent for p in (run.parents[1] / "releases").glob("*/release.json")
                            if sha(p.read_bytes()) == expected), None)
            check(release is not None, "未找到匹配的发布，请指定 --release-dir")
        value = export(run, release, args.state_dir or run / "state", args.checkpoint_dir or run / "checkpoints",
                       args.results_dir or run / "results", args.output)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"结果导出失败：{exc}\n")
    print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()
