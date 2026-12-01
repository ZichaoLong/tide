"""Export an R3 EFS evidence bundle on a mounted client with just Python's standard library."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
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
                blocked[task] = rec["reason"]
                break
            if status != "completed":
                check(status in ("released", "retry", "fenced"), "未知裁决 " + status)
                generation += 1
                continue
            product = rec["product"]
            receipt = dict(task=task, generation=generation, product=product)
            cached = results / "accepted" / (folder.name + ".json")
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
    check(is_v1 or final["schema"] == "tide-r3-efs-final/v2", "未知终态格式")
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


def collect(archive, run, release, state, checkpoints, results):
    started = now()
    run_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(run_bytes)
    release_bytes = (release / "release.json").read_bytes()
    catalog = json.loads(release_bytes)
    versions = {"tide-r3-efs-run/v1": "tide-r3-efs/v1", "tide-r3-efs-run/v2": "tide-r3-efs/v2"}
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
        for role, folder in (("state", state), ("checkpoints", checkpoints), ("results", results)):
            marker = json.loads((folder / ".tide-efs-root.json").read_bytes())
            check(marker == dict(role=role, id=layout["roots"][role], release=manifest["release"]),
                  "请核对共享目录 --" + ("checkpoint" if role == "checkpoints" else role) + "-dir")
    else:
        check(not any((p / f).exists() for p, f in ((state, "tasks"), (results, "accepted"), (results, "final.json"))),
              "已有运行记录但缺少绑定的 locations.json")

    study_bytes = frozen("study.json")
    study = json.loads(study_bytes)
    check(study["deadline"] == manifest["deadline"], "运行截止与发布不一致")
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
    for path in sorted((results / "sessions").glob("*/allocation.json")):
        archive_json(archive, path, "results/sessions/" + path.parent.name + "/allocation.json")
    for path in sorted((state / "sessions").glob("*.json")):
        archive_json(archive, path, "state/sessions/" + path.name)

    recipes = {}
    for path in sorted((state / "decisions").glob("*.json")):
        recipe = archive_json(archive, path, "state/decisions/" + path.name)
        check(recipe["model_binding"] == path.stem, "选方绑定错误 " + path.name)
        recipes[recipe["model"]] = recipe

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

    paths = json.loads(frozen("audit/paths.json"))
    verdicts = {}
    for name, h in paths.items():
        if name.endswith("/result.json"):
            verdict = paths.get(name.removesuffix("result.json") + "project-verdict.json")
            if verdict:
                verdicts[h] = verdict
    for mid, record in study["completed"].items():
        h = record["result"]
        body = frozen("audit/by-sha/" + h)
        native(mid, record, body, frozen("audit/by-sha/" + verdicts[h]), json.loads(body)["id"])

    native_ids = {row["task"]: mid for mid, row in study["native"].items()}
    stages, states = Counter(), Counter()
    formals, held, blocked = {}, {}, {}
    for task, product, attempt in accepted_attempts(archive, state, results, states, blocked):
        if task in native_ids:
            mid = native_ids[task]
            check(product["attempt"] == attempt and product["fingerprint"] == study["native"][mid]["fingerprint"],
                  "原配方尝试与裁决不符 " + task)
            out = checkpoints / "attempts" / attempt / "output"
            native(mid, product, (out / "result.json").read_bytes(), (out / "project-verdict.json").read_bytes(), task)
            stages["original_b"] += 1
        elif task.startswith("held/"):
            mid = product["model"]
            if cohort is None:
                cohort = archive_json(archive, results / "cohort.json", "results/cohort.json")
                cohort_digest = sha(wire(cohort))
            check(mid in study["models"] and task == "held/" + mid and cohort
                  and product["seal"] == cohort_digest, "确认与封存名单不符 " + task)
            held[mid] = product["confirmation"]["nll"]
            stages["confirmation"] += 1
        else:
            ep = product["endpoint"]
            _, binding, point = task.split("/")
            model = study["models"][ep["model"]]
            check(task.startswith("seg/") and binding in (model["binding"], model.get("development_binding"))
                  and point == f"{ep['case']}@{ep['tokens']}", "分段回执身份不符 " + task)
            if ep["case"].startswith("s2-") and ep["tokens"] == 12 * 2**20:
                check(binding == model["binding"] and ep["model"] not in formals, "正式绑定不符 " + task)
                formals[ep["model"]] = ep["nll"]
                stages["new_b"] += 1
            else:
                stages["calibration_or_prefix"] += 1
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
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, help="默认在相邻 releases/ 中按运行清单摘要选择")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="本次快照的新文件，例如 r3-results.tar.gz")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    try:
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
