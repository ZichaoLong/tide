"""Reproduce the R3 evidence handoff from Git checkouts using the standard library."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/evidence/r3-c945-frozen-review.tar.gz"
REPORTS = ROOT / "docs/reports"
CAMPAIGN = "campaign/campaign/"
MERGED_SHA = "1094ab8ae1a9e7281335a1fa65f14db8005af3fb62ac8eb925d21d5643acf237"
BASE_REVISIONS = {
    "fb82cd0676f05e2aed1ae54d38aa2c6d3b1f3a70ac3cc508f56f1108641efebb": "6e14a6cc90e3ea1972611ee98b9de9bfea3b14fe",
    "add132a5053b177165a3a62574e369a7931375a7df61ac6025fdde02fd35f82e": "e9bd14834df41ddf16c9e4ac30c1f03bad4db1a4",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_bundle(merged):
    raw = {}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            require(member.isfile() and member.name not in raw, member.name)
            raw[member.name] = archive.extractfile(member).read()
    require(sha256(raw["release.json"]).hexdigest() == merged["release"], "release digest")
    files = json.loads(raw.pop("release.json"))["files"]
    for path, body in raw.items():
        require(files[path] == {"sha256": sha256(body).hexdigest(), "size": len(body)}, path)
    data = {path: json.loads(body) for path, body in raw.items()}
    sources = {row["source"] for row in data["study.json"]["models"].values()}
    expected = {"study.json", "foundation-fork.json"}
    expected.update(CAMPAIGN + name + ".json" for name in
                    ("model-manifest", "control-catalog", "control-matching", "stage-a-report"))
    expected.update(f"payload/bases/{source}/base.json" for source in sources)
    require(set(data) == expected and len(raw) == 9, "frozen attachment roster")
    return data, files


def a3_scores(data, files, model_ids):
    html = (REPORTS / "r3-stage-a-subjects.html").read_text(encoding="utf-8")
    block = re.search(r'<script id="subject-data" type="application/json">(.*?)</script>', html, re.S)
    require(block is not None, "subject-data in Stage A report")
    atlas = json.loads(block[1])
    path = CAMPAIGN + "stage-a-report.json"
    audit = data[path]
    require(audit["status"] == "passed" and atlas["auditSHA"] == files[path]["sha256"], "Stage A audit")
    receipts = {(r["task_sha256"], r["result_sha256"]) for r in audit["evidence"]}
    scores, schedules = {}, {}
    for row in atlas["subjects"] + list(atlas["controls"].values()):
        mid, records = row["id"], row["stages"]["a3"]
        require(mid not in scores and sorted(r["seed"] for r in records) == [2026112001, 2026112002], mid)
        for record in records:
            require((record["taskSHA"], record["resultSHA"]) in receipts and record["tokens"] == 2097152
                    and record["evalTokens"] == 16384 and math.isfinite(record["nll"]), mid)
        scores[mid] = tuple(r["nll"] for r in sorted(records, key=lambda x: x["seed"]))
        schedules[mid] = tuple(
            (r["seed"], r["batch"], r["lr"], r["steps"], r["tokens"], r["evalTokens"])
            for stage in ("a1", "a2", "a3") for r in sorted(row["stages"][stage], key=lambda x: x["seed"])
        )
    require(scores.keys() == model_ids, "A3 model roster")
    return scores, schedules


def compare_results(merged, data, files):
    models, study = merged["models"], data["study.json"]
    subjects = {s["id"] for s in data[CAMPAIGN + "model-manifest.json"]["subjects"]}
    catalog = data[CAMPAIGN + "control-catalog.json"]
    controls = {c["id"] for c in catalog["models"]}
    require(merged["status"] == "final" and subjects.isdisjoint(controls)
            and subjects | controls == models.keys() == study["models"].keys(), "model roster")
    a3, schedules = a3_scores(data, files, models.keys())
    with (REPORTS / "r3-stage-b-subjects.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    table = {r["subject"]: r for r in rows}
    require(table.keys() == subjects and len(rows) == len(table), "subject CSV")
    original_deltas = []
    activity = data[CAMPAIGN + "stage-a-report.json"]["measured_activity"]
    for mid, model in models.items():
        require(model["binding"] == study["models"][mid]["binding"]
                and all(math.isfinite(model[k]) for k in ("selected_nll", "confirmation_nll")), mid)
        if mid in subjects:
            row = table[mid]
            require(float(row["confirmation_nll"]) == model["confirmation_nll"]
                    and row["formal_site"] == model["formal_site"]
                    and float(row["a3_active_ratio"]) == activity[mid]["active_ratio"], mid)
        old = study["completed"].get(mid)
        if old is None:
            require(all(model[k] is None for k in ("delta", "original_nll", "original_result")), mid)
        else:
            delta = model["selected_nll"] - old["nll"]
            require((model["original_nll"], model["original_result"], model["delta"])
                    == (old["nll"], old["result"], delta), mid)
            original_deltas.append(delta)
    require({models[c]["formal_site"] for c in controls} == {"target-npu"}, "control sites")
    expected = {(r["subject_id"], r["kind"], r["control_id"]) for r in catalog["matches"]}
    for report in ("stage-a-report", "control-matching"):
        matches = data[CAMPAIGN + report + ".json"]["matches"]
        require(len(matches) == len(expected) and all(r["qualified"] for r in matches)
                and {(r["subject_id"], r["kind"], r["control_id"]) for r in matches} == expected, report)
    roles = ("dense_total", "dense_active", "moe_joint")
    require(len(expected) == len(subjects) * len(roles)
            and {(s, k) for s, k, c in expected} == {(s, k) for s in subjects for k in roles}, "control roles")
    a3_wins, selection_wins, formal_wins, site_pairs = Counter(), Counter(), Counter(), Counter()
    same_schedule, both_seeds_win = Counter(), Counter()
    for r in merged["matches"]:
        sid, role, cid = r["subject"], r["kind"], r["control"]
        expected.remove((sid, role, cid))
        require(table[sid][role + "_control"] == cid, sid)
        for split, column in (("selection", "selected_nll"), ("confirmation", "confirmation_nll")):
            delta = models[sid][column] - models[cid][column]
            require(r[split + "_delta"] == delta == float(table[sid][role + "_" + split + "_delta"]), sid)
        a3_wins[sid] += mean(a3[sid]) < mean(a3[cid])
        same_schedule[sid] += schedules[sid] == schedules[cid]
        both_seeds_win[sid] += all(a < b for a, b in zip(a3[sid], a3[cid]))
        selection_wins[sid] += r["selection_delta"] < 0
        formal_wins[sid] += r["confirmation_delta"] < 0
        site_pairs[models[sid]["formal_site"]] += 1
    require(not expected and (merged["new_b"], merged["confirmations"], merged["confirmed_relations"])
            == (len(models), len(models), len(merged["matches"])), "final comparison coverage")
    early = {s for s, wins in a3_wins.items() if wins == len(roles)}
    selection = {s for s, wins in selection_wins.items() if wins == len(roles)}
    final = {s for s, wins in formal_wins.items() if wins == len(roles)}
    for site, count in sorted(site_pairs.items()):
        site_subjects = {s for s in subjects if models[s]["formal_site"] == site}
        print(f"{site}  {len(site_subjects)} 个 Tide，{count} 项匹配，{len(site_subjects & final)} 个确认集三项全胜")
    print(f"A3 有 {len(a3) * 2} 个端点，三项全胜 {len(early)} 个，B 确认集全胜 {len(final)} 个，两阶段均全胜 {len(early & final)} 个")
    print(f"B 选择集三项全胜 {len(selection)} 个，其中 A3 已全胜 {len(early & selection)} 个")
    matched = {s for s, n in same_schedule.items() if n == len(roles)}
    both = {s for s, n in both_seeds_win.items() if n == len(roles)}
    print(f"A1–A3 三项对照的 batch、LR、步数、种子与暴露相同 {len(matched)} 个，"
          f"A3 均值全胜 {len(early & matched)} 个，两枚种子分别全胜 {len(both & matched)} 个，"
          f"B 确认集全胜 {len(final & matched)} 个，其中 {len(final & matched & early)} 个在 A3 已全胜")
    print(f"新 B 在选择集落后原配方 {sum(d > 0 for d in original_deltas)}/{len(original_deltas)} 个，"
          f"差值中位数 {median(original_deltas):+.6f}")


def git_blob(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", f"{revision}:{path}"])


def verify_sources(data, foundation, vault, experiment=None):
    fork = data["foundation-fork.json"]
    counts = Counter(r["source"] for r in data["study.json"]["models"].values())
    require(counts.keys() == set(BASE_REVISIONS) | {fork["source"]}, "registered source sets")
    for source, count in sorted(counts.items()):
        base = data[f"payload/bases/{source}/base.json"]
        require(base["identity"] == source, source)
        revision = BASE_REVISIONS[fork["old_source"] if source == fork["source"] else source]
        overrides = fork["changed_files"] if source == fork["source"] else {}
        python_files = {p: v for p, v in base["files"].items() if p.startswith("foundation/src/tide/") and p.endswith(".py")}
        require(all(python_files[p]["sha256"] == digest for p, digest in overrides.items()), "fork overlay")
        if foundation:
            for path, item in python_files.items():
                commit = fork["revision"] if path in overrides else revision
                body = git_blob(foundation, commit, path[len("foundation/"):])
                require(sha256(body).hexdigest() == item["sha256"] and len(body) == item["size"], path)
        print(f"{source[:12]}  登记 {count} 个模型，{len(python_files)} 份基座 Python 文件，"
              f"{revision[:8]}" + (f" 叠加 {fork['revision'][:8]} 的 {len(overrides)} 份文件" if overrides else ""))
        if experiment:
            paths = [p for p in base["files"] if p.startswith("source/pilotlab/") and p.endswith(".py")]
            older = {"models3.py", "resume_adapter3.py", "source_migration3.py", "worker3.py"}
            for path in paths:
                commit = "37970fccb34605049a8d28a3e98c25213a4732f6"
                if source.startswith("add132a5053b") and Path(path).name in older:
                    commit = "ef414630fa4a8980478f01edbd6f75390731e40c"
                body = git_blob(experiment, commit, path.removeprefix("source/"))
                require(sha256(body).hexdigest() == base["files"][path]["sha256"], path)
            print(f"{source[:12]}  已复核 {len(paths)} 份实验训练、模型封装和配套 Python 文件")
    if foundation:
        commits = [*BASE_REVISIONS.values(), fork["revision"]]
        locks = [json.loads(git_blob(foundation, c, "docs/upstream.json")) for c in commits]
        lock = locks[0]
        require(all(item == lock for item in locks), "upstream lock differs")
        for commit in commits:
            for path, digest in lock["files"].items():
                snapshot = git_blob(foundation, commit, f"{lock['snapshot']}/{path}")
                require(sha256(snapshot).hexdigest() == digest, f"{commit}:{path}")
        if vault:
            for path, digest in lock["files"].items():
                upstream = git_blob(vault, lock["revision"], "20-tide-decentralized-neural-network/" + path)
                require(sha256(upstream).hexdigest() == digest, path)
            print(f"已复核 Vault 的 {len(lock['files'])} 份上游文件")
        print(f"已复核基座源码与语义快照，上游 {lock['semantic_version']} @ {lock['revision']}")


def main():
    parser = argparse.ArgumentParser(description="在 Git 检出中复核 R3 的冻结证据与正式结果")
    parser.add_argument("--experiment", type=Path, help="实验仓库目录，用固定 Git 对象核对各组 pilotlab 源码")
    parser.add_argument("--foundation", type=Path, help="基座仓库目录，用固定 Git 对象复核登记的 Python 文件与语义快照")
    parser.add_argument("--vault", type=Path, help="Vault 仓库目录，核对固定上游提交中的语义文件")
    args = parser.parse_args()
    if args.vault and not args.foundation:
        parser.error("--vault uses the upstream lock from --foundation")
    raw = (ROOT / "merged.json").read_bytes()
    require(sha256(raw).hexdigest() == MERGED_SHA, "merged.json digest")
    merged = json.loads(raw)
    data, files = read_bundle(merged)
    compare_results(merged, data, files)
    verify_sources(data, args.foundation, args.vault, args.experiment)
    print(f"已复核 10 份冻结记录，发布 {merged['release']}")


if __name__ == "__main__":
    main()
