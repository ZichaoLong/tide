"""Site-sealed confirmation and a single offline join of two independently verified results."""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from types import SimpleNamespace

from tide_portable import read, require, sha
from .sites import INDEPENDENT, LOCAL, MODEL_SEAL, SITE_SEAL, TARGET, independent_scope, model_seal, seal_hashes


def site_confirmation(release, area, seal_hash, model, key):
    import tide_calibration_products as evaluator
    attempt = area.parents[1]
    directory = attempt / "confirmation" / seal_hash
    path = directory / "list.json"
    require(sha(path) == seal_hash, "本站确认清单摘要不符")
    seal = read(path)
    manifest = read(release / "release.json")
    owners = release / "owners.json"
    require(sha(owners) == manifest["files"]["owners.json"]["sha256"], "原始归属清单摘要不符")
    scope = independent_scope(sha(release / "release.json"), os.environ["TIDE_R3_SITE"], read(owners))
    task = read(attempt / "task.json")
    require(task["kind"] == "held" and task["name"] == "held/" + model and task["site"] == scope["site"]
            and task["binding"] == area.name and attempt.name == key, "本站确认任务与本代认领不符")
    hashes = seal_hashes(manifest["files"])
    require(all(seal.get(k) == v for k, v in hashes.items())
            and sha(evaluator.__file__) == hashes["confirmation_worker_sha256"], "本站确认批次或评估器不符")
    if seal["schema"] == MODEL_SEAL:
        from tide_calibration_rules import formal_entry
        decision = read(attempt / "recipe.json")
        endpoint = read(area / "out" / task["case"] / "endpoint-12582912.json")
        entry = formal_entry(model, area.name, decision, endpoint)
        require(seal == task.get("model_seal") == model_seal(scope, hashes, model, entry),
                "逐模型封存与正式配方或权重不符")
    else:
        require(seal["schema"] == SITE_SEAL and seal["scope"] == scope and set(scope["models"]) == seal["models"].keys()
                and model in scope["models"] and seal["stage_a_status"] == "passed" and seal["relation_count"] == 1032
                and seal["matched_controls"] == 122 and seal["repeat_status"] == "cancelled", "本站确认范围不符")
        entry = seal["models"][model]
    require(entry["binding"] == area.name == sha(area / "spec.json") and entry["case"] == task["case"]
            and entry["seed"] == 2026112011
            and entry["tokens"] == 12 * 2**20, "本站确认权重与种子不符")
    out = directory / "results" / (model + ".json")
    if out.exists():
        old = read(out)
        require(old["seal"] == seal_hash and old["model"] == model and old["parent"] == entry["checkpoint_sha256"][0],
                "已有不同的本站确认结果")
        return
    return evaluator.confirm_endpoint(area, entry, model, seal_hash, key, out, formal_tokens=12*2**20,
                                      evaluation_tokens=131072, account=False, deadline=math.inf)


def unpack_result(stream, directory):
    # Read evidence as data; the merge command uses only its own installed verifier.
    with tarfile.open(fileobj=stream, mode="r:*") as tar:
        for item in tar:
            path = PurePosixPath(item.name)
            require(item.isfile() and path.parts and not path.is_absolute() and ".." not in path.parts,
                    "结果归档成员无效 " + item.name)
            dest = directory / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out, tar.extractfile(item) as source:
                shutil.copyfileobj(source, out)


def merge_results(archives, output, collect):
    from tide_calibration_plan import SCREEN, FOLLOW
    from tide_calibration_rules import control_order, persistent_reversals
    data, inputs = {}, {}
    with tempfile.TemporaryDirectory(prefix="r3-site-results-") as work:
        for i, archive in enumerate(archives):
            root = Path(work) / str(i)
            with archive.open("rb") as stream:
                before = os.fstat(stream.fileno())
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                stream.seek(0)
                unpack_result(stream, root)
                after = os.fstat(stream.fileno())
                require((before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size), "读取期间终包发生变化")
            release = root / "release"
            payload = {}
            summary = collect(None, root / "run", release, root / "state", None, root / "results",
                              detached=root, merge_data=payload)
            require(summary["status"] == "site_final" and summary.get("protocol") == INDEPENDENT,
                    "合并需要已逐项验收的独立站终包 " + str(archive))
            site = payload["scope"]["site"]
            require(site not in data, "重复的本站终包 " + site)
            data[site] = payload
            inputs[site] = dict(archive_sha256=digest.hexdigest(), site_seal_sha256=payload["seal"],
                                models=len(payload["models"]))
        require(data.keys() == {LOCAL, TARGET}, "需要本机和目标站各一份终包")
        local, target = data[LOCAL], data[TARGET]
        require(local["scope"]["release"] == target["scope"]["release"]
                and not (local["models"].keys() & target["models"].keys()), "两份终包发布或职责冲突")
        models = {**local["models"], **target["models"]}
        roster = read(release / "study.json")["models"]
        extra = target.get('extra_specs', {})
        for binding, spec in extra.items():
            mid = spec['model']
            require(binding == models[mid]['binding'], '合并时目标站分块身份冲突')
            roster[mid] = {**roster[mid], 'binding':binding, 'source':spec['source'], 'parents':spec['parents']}
        require(models.keys() == roster.keys(), "合并的模型名单不完整")
        matches, cross = [], []
        for relation in read(release / "campaign/campaign/control-catalog.json")["matches"]:
            a, b = relation["subject_id"], relation["control_id"]
            x, y = models[a], models[b]
            matches.append(dict(subject=a, control=b, kind=relation["kind"],
                                selection_delta=x["selected_nll"] - y["selected_nll"],
                                confirmation_delta=x["confirmation_nll"] - y["confirmation_nll"]))
            if x["formal_site"] != y["formal_site"]:
                cross.append((a, b, relation["kind"]))
        participants = {m for a, b, _ in cross for m in (a, b)}
        # Both packages contain some identical pre-handoff prefixes. The site that ran
        # the model is the authority for its subsequent paired screens and extensions.
        points = {}
        for mid in participants:
            binding = roster[mid].get("development_binding", roster[mid]["binding"])
            points[binding] = data[models[mid]["formal_site"]]["endpoints"].get(binding, {})
        audit = SimpleNamespace(control=release, spec=lambda b: extra[b] if b in extra else read(release / "specs" / (b + ".json")),
                                state=dict(endpoints=points,
                                           decisions={**target["decisions"], **local["decisions"]}))
        rows = [r for r in control_order(audit, {m: roster[m] for m in participants})["rows"]
                if (r["subject"], r["control"], r["kind"]) in cross]
        coverage = []
        for a, b, kind in cross:
            for limit in (SCREEN, FOLLOW):
                seeds = sorted({r["seed"] for r in rows if (r["subject"], r["control"], r["kind"], r["tokens"])
                                == (a, b, kind, limit)})
                coverage.append(dict(subject=a, control=b, kind=kind, tokens=limit, paired_seeds=seeds,
                                     status=("unavailable", "one_seed", "both_seeds")[len(seeds)]))
        result = dict(schema="tide-r3-independent-merged/v1", status="final", release=local["scope"]["release"],
                      sources=inputs, new_b=len(models), confirmations=len(models), confirmed_relations=len(matches),
                      models=models, matches=matches, cross_site_development=dict(relations=cross, coverage=coverage, observations=rows,
                      persistent_reversals=sorted(persistent_reversals(rows))))
    body = (json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n").encode()
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as out:
        staged = Path(out.name)
        try:
            out.write(body)
            out.flush()
            os.fsync(out.fileno())
            try:
                os.link(staged, output)
            except FileExistsError:
                require(output.read_bytes() == body, "已有不同的合并结果，请换文件名")
        finally:
            staged.unlink(missing_ok=True)
    return dict(status="final", output=str(output), sha256=hashlib.sha256(body).hexdigest(),
                new_b=len(models), confirmations=len(models), confirmed_relations=len(matches),
                cross_site_relations=len(cross))
