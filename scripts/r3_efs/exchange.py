"""Move adjudicated evidence between disconnected R3 sites; tensor bodies stay with their owner."""

from collections import Counter
import gzip
import json
import os
from pathlib import Path
import tempfile
import time

from .assets import read, sha
from .ledger import bind, key, publish, sync_dir, wire
from .sites import BINDING, INDEPENDENT, LOCAL, MODEL, assignment, field_transfer, independent_scope

if (Path(__file__).resolve().parents[1] / "results.py").is_file():
    from results import CPU_SITE, NPU_SITE, SITES, Evidence, check, fingerprint, hashed, policy_revision
else:
    from tide_efs_results import (
        CPU_SITE,
        NPU_SITE,
        SITES,
        Evidence,
        check,
        fingerprint,
        hashed,
        policy_revision,
    )


def packet(path):
    with path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
        stream.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=stream) as raw:
                data = json.load(raw)
        else:
            data = json.load(stream)
    check(
        data.pop("sha256") == hashed(data) and data["schema"] == "tide-r3-sites/v1", "跨站小包摘要或版本不符"
    )
    check(
        data["source"] in SITES and type(data["index"]) is dict and type(data["events"]) is list,
        "跨站小包目录或来源错误",
    )
    check(all(fingerprint(h) for h in data["index"].values()), "跨站小包目录摘要无效")
    event_ids = [r["id"] for r in data["events"]]
    check(
        len(event_ids) == len(set(event_ids))
        and all(data["index"].get(r["id"]) == hashed(r) for r in data["events"]),
        "跨站记录重复或与目录不符",
    )
    return data


def write_packet(path, body):
    check(not path.exists(), "输出已存在，请换用新文件名")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            content = wire({**body, "sha256": hashed(body)})
            if path.suffix == ".gz":
                with gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as archive:
                    archive.write(content)
            else:
                out.write(content)
            out.flush()
            os.fsync(out.fileno())
            with path.open("xb"):
                pass
            os.replace(tmp, path)
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


class Exchange:
    def __init__(self, study, site, owners, *, initialize):
        check(site in SITES, "未知站点职责")
        self.study, self.site = study, site
        self.root = study.directory / "exchange"
        release_hash = sha(study.release / "release.json")
        check(
            sha(study.release / "owners.json") == study.manifest["files"]["owners.json"]["sha256"]
            and owners == read(study.release / "owners.json"),
            "初始站点归属与本批发布不符",
        )
        self.proof = Evidence(study.release, release_hash, owners, study.models, study.data["native"])
        self.identity = dict(site=site, release=release_hash, owners=hashed(owners))
        path = self.root / "site.json"
        if initialize:
            bind(path, self.identity, not study.ledger.static)
        elif path.exists():
            check(read(path) == self.identity, "这份运行目录已绑定其他站点角色或发布")
        self.assignments = self.proof.transfers([])
        self.history = {}
        self.events = {}
        self.event_hashes = {}
        self.recipes = {}
        self.held = {}
        self.remote_seal = None
        self.scope = None
        marker = self.root / "independent.json"
        # A concurrent first job publishes the transfer before publishing the scope.
        has_scope = marker.is_file()
        self.load_history()
        if has_scope:
            self.scope = independent_scope(release_hash, site, study.models)
            check(read(marker) == self.scope, "已登记的独立分工与冻结发布不符")
            check(set(self.scope["models"]) == {m for m, (s, _) in self.assignments.items() if s == site},
                  "独立确认名单与本站归属不符")

    def activate_independent(self, *, write):
        if self.scope or not write:
            return
        self.writable()
        scope = independent_scope(self.identity["release"], self.site, self.study.models)
        members = set(scope["models"])
        check(members == {m for m, (s, _) in self.assignments.items() if s == self.site}, "请先初始化模型归属")
        for allocation in self.study.results.glob("sessions/*/allocation.json"):
            beat = self.study.directory / "sessions" / (allocation.parent.name + ".json")
            status = allocation.with_name("status.json")
            if (beat.is_file() and abs(time.time() - read(beat)["at"]) <= self.study.ledger.lease
                    and (not status.is_file() or read(status).get("state") != "stopped")):
                check(read(allocation).get("device_runtime", {}).get("protocol") == INDEPENDENT,
                      "旧会话仍在运行，先用旧入口 --drain-session 自然排空 " + allocation.parent.name)
        check(not any((self.study.results / f).exists() for f in ("cohort.json", "final.json")),
              "已有全批封存，请保留旧结果另行复核")
        for path in (self.study.directory / "decisions").glob("*.json"):
            check(read(path)["model"] in members, "发现已签发的对端正式配方 " + path.name)
        for path in (self.root / "events").glob("*.json"):
            event = read(path)
            check(event["kind"] == "accepted" and event["id"].startswith("seg/")
                  and "/s2-" not in event["id"], "已有对端正式证据，请保留后复核 " + event["id"])
        self.scope = bind(self.root / "independent.json", scope, not self.study.ledger.static)

    def writable(self):
        check(
            (self.root / "site.json").is_file() and read(self.root / "site.json") == self.identity,
            "先用同一角色 --init 初始化此站点",
        )

    def load_history(self):
        for path in (self.root / "transfers").glob("*/*.json"):
            if path not in self.history:
                row = read(path)
                check(path == self.transfer_path(row), "改派回执路径与模型或代次不符")
                self.history[path] = row
        self.assignments = self.proof.transfers(self.history.values())

    def activate_field_split(self, *, write):
        row = field_transfer()
        check(self.identity["release"] == row["release"] and self.study.models[MODEL]["binding"] == BINDING,
              "本机四卡分工与冻结发布不符")
        path = self.transfer_path(row)
        if path.is_file():
            check(read(path) == row, "该模型已有不同的改派回执")
            self.load_history()
            return
        if not write:
            return
        self.writable()
        if self.site == NPU_SITE:
            # Earlier controllers cannot interpret this transfer. Drain a live earlier
            # controller before activation, and never replace evidence it already wrote.
            for status in self.study.results.glob("sessions/*/allocation.json"):
                beat = self.study.directory / "sessions" / (status.parent.name + ".json")
                last = status.with_name("status.json")
                if (beat.is_file() and abs(time.time() - read(beat)["at"]) <= self.study.ledger.lease
                        and (not last.is_file() or read(last).get("state") != "stopped")):
                    check(path.is_file() and read(path) == row, "仍有旧控制器在运行，请先排空旧会话后再启用分工")
            for owner in (self.study.directory / "tasks").glob("*/1/owner.json"):
                task = read(owner)["task"]
                check(self.study.task_model(task) != MODEL,
                      "目标站已有该模型的认领，原记录已保留，请先复核 " + task)
            check(not (self.study.directory / "decisions" / (BINDING + ".json")).exists()
                  and self.gate(MODEL, 0, "transfer") == "transfer", "已有目标站正式链或选方，请先复核")
        bind(path, row, not self.study.ledger.static)
        self.load_history()

    def transfer_path(self, rec):
        return self.root / "transfers" / key(rec["model"]) / (str(rec["epoch"]) + ".json")

    def current_owners(self):
        self.load_history()
        return {mid: site for mid, (site, _) in self.assignments.items()}

    def gate(self, mid, epoch, choice):
        # The target of this link is the choice itself. An unstarted chain can be transferred
        # or claimed, never both. This also works for static shards without hard links.
        directory = self.root / "gates" / key(mid)
        directory.mkdir(parents=True, exist_ok=True)
        p = directory / str(epoch)
        try:
            os.symlink(choice, p)
            sync_dir(directory)
        except FileExistsError:
            pass
        return os.readlink(p)

    def ownership(self, mid):
        check(mid in self.assignments, "模型不在归属表中")
        role, epoch = self.assignments[mid]
        gate = self.root / "gates" / key(mid) / str(epoch)
        choice = os.readlink(gate) if gate.is_symlink() else None
        return dict(model=mid, owner=role, epoch=epoch, local_gate=choice)

    def transfer_plan(self, mid, target, expected_epoch):
        check(
            mid in self.assignments
            and {target, self.site} == {CPU_SITE, NPU_SITE}
            and type(expected_epoch) is int
            and expected_epoch >= 0,
            "改派需要本批模型、另一站点和当前归属代次",
        )
        value = dict(
            model=mid,
            source=self.site,
            target=target,
            epoch=expected_epoch + 1,
            release=self.identity["release"],
        )
        path = self.transfer_path(value)
        if path.is_file():
            check(read(path) == value, "已有不同的改派回执")
            return value, True
        check(self.assignments[mid] == (self.site, expected_epoch), "仅当前权重持有地可签发下一代改派回执")
        if target == CPU_SITE:
            row = self.study.models[mid]
            choice = self.study.decisions.get(row["binding"])
            allowed = choice["ranks"] == 1 if choice else all(r == 1 for _, r in row["candidates"])
            check(allowed, "模型含多 rank 正式候选，选定单 rank 配方后才能转本机")
            spec = self.study.spec(row["binding"])
            prefix = spec["cases"].get("s2-prefix")
            check(
                prefix is not None
                and (not prefix.get("parent") or prefix.get("parent_backend") == "cpu")
                and (row["binding"], "s2-prefix@1048576") not in self.study.products
                and not any(k.startswith(row["binding"] + "/s2-") for k in self.study.data.get("paused", {})),
                "正式前缀或暂停点已绑定原后端，无法在本机以此权重开工",
            )
        check(
            self.ownership(mid)["local_gate"] in (None, "transfer"),
            "正式链已经认领，权重与后续确认保留在现站",
        )
        return value, False

    def transfer(self, mid, target, expected_epoch):
        self.writable()
        self.load_history()
        value, previous = self.transfer_plan(mid, target, expected_epoch)
        if previous:
            return value
        check(
            self.gate(mid, expected_epoch, "transfer") == "transfer",
            "正式链已经认领，权重与后续确认保留在现站",
        )
        bind(self.transfer_path(value), value, not self.study.ledger.static)
        self.load_history()
        return value

    def transfer_list(self, models, target, epoch):
        self.writable()
        self.load_history()
        check(
            isinstance(models, list)
            and models
            and all(type(m) is str and m in self.assignments for m in models)
            and len(models) == len(set(models)),
            "清单需为本批模型 ID 的非空 JSON 数组且不重复",
        )
        check(
            {target, self.site} == {CPU_SITE, NPU_SITE} and type(epoch) is int and epoch >= 0,
            "清单改派需要目标站及当前归属代次",
        )
        result = {}
        todo = []
        for mid in models:
            try:
                row, moved = self.transfer_plan(mid, target, epoch)
                if moved:
                    result[mid] = dict(status="already_moved", **row)
                else:
                    todo.append(mid)
            except ValueError as exc:
                result[mid] = dict(status="conflict", reason=str(exc), **self.ownership(mid))
        for mid in todo:
            try:
                row = self.transfer(mid, target, epoch)
                result[mid] = dict(status="moved", **row)
            except ValueError as exc:
                self.load_history()
                result[mid] = dict(status="conflict", reason=str(exc), **self.ownership(mid))
        return dict(
            models=[result[m] for m in models],
            conflicts=sum(r["status"] == "conflict" for r in result.values()),
        )

    @staticmethod
    def formal(w):
        return w["kind"] == "held" or w.get("case", "").startswith("s2-")

    def permits(self, w):
        owner, _ = assignment(self.assignments[w["model"]], self.formal(w))
        return owner == self.site and (self.site != CPU_SITE or w["world"] == 1)

    def acquire(self, w, recover):
        trial = getattr(self.study, 'trial', None)
        if trial and w.get('k1_probe'):
            from .k1_trial import election_lock
            with election_lock(self.study.directory):
                if trial.read_fallback():
                    return None
                return self._acquire(w, recover)
        return self._acquire(w, recover)

    def _acquire(self, w, recover):
        self.writable()
        whole_model = w["model"] == MODEL and self.identity["release"] == field_transfer()["release"]
        if whole_model:
            self.load_history()
        if not self.permits(w):
            return None
        revision = w.get("policy_revision", self.proof.default_policy)
        if revision != self.proof.default_policy:
            check(
                fingerprint(revision)
                and (self.study.directory / "execution-policies" / (revision + ".json")).is_file(),
                "认领缺少对应策略快照，请用 --set-policy 发布站点配置",
            )
        if self.formal(w) or whole_model:
            mid = w["model"]
            epoch = self.assignments[mid][1]
            # A stale ready list cannot bypass an already-issued withdrawal.
            if w.get("ownership_epoch", epoch) != epoch or self.gate(mid, epoch, "started") != "started":
                return None
        if w.get("reviewed_generation") is not None:
            got = self.study.ledger.acquire(w["name"], recover, reviewed_generation=w["reviewed_generation"])
        else:
            got = self.study.ledger.acquire(w["name"], recover)
        if got:
            claim, _ = got
            site = {
                **vars(claim),
                "site": self.site,
                "epoch": assignment(self.assignments[w["model"]], self.formal(w))[1],
                "release": self.identity["release"],
                "policy_revision": revision,
            }
            bind(
                self.study.ledger.files(w["name"], claim.generation) / "site.json",
                site,
                not self.study.ledger.static,
            )
        return got

    def event(self, kind, mid, name, value, epoch=0):
        return dict(kind=kind, model=mid, id=name, value=value, source=self.site, epoch=epoch)

    def policy_references(self, events):
        used = {r["value"]["assignment"]["policy_revision"] for r in events if r["kind"] == "accepted"}
        return used - {self.proof.default_policy}

    def snapshot(self, checkpoints):
        s = self.study
        rows = {}
        for folder in sorted(s.terminal):
            name = s.seen[folder]
            gen, dec, _ = s.ledger.inspect(name)
            owner = read(s.ledger.files(name, gen) / "owner.json")
            mid = s.task_model(name)
            formal = name.startswith("held/") or "/s2-" in name
            epoch = assignment(self.assignments[mid], formal)[1]
            value = dict(owner=owner, decision=dec, assignment=read(s.ledger.files(name, gen) / "site.json"))
            if name in s.names:
                check(checkpoints is not None, "导出本站可选原 B 需要检查点根目录读取结果 JSON")
                dest = checkpoints / "attempts" / dec["product"]["attempt"] / "output"
                value["native_result"] = (dest / "result.json").read_bytes().decode("utf-8")
                value["native_verdict"] = (dest / "project-verdict.json").read_bytes().decode("utf-8")
            rows[name] = self.event("accepted", mid, name, value, epoch)
        if self.site == NPU_SITE:
            for b, d in s.decisions.items():
                name = "recipe/" + b
                rows[name] = self.event("recipe", d["model"], name, d)
            if s.seal:
                rows["cohort"] = self.event("seal", None, "cohort", s.seal)
        return rows

    def export(self, path, since=None, checkpoints=None):
        self.writable()
        self.study.ready()
        self.study.finish()
        rows = self.snapshot(checkpoints)
        for row in rows.values():
            self.proof.event(row, self.site, self.assignments)
        previous = {}
        if since:
            prev = packet(since)
            check(
                all(prev[k] == self.identity[k] for k in ("release", "owners"))
                and prev["source"] == self.site,
                "--since 小包与当前发布或站点不符",
            )
            previous = prev["index"]
        index = {n: hashed(row) for n, row in rows.items()}
        check(
            all(index.get(n) == h for n, h in previous.items()),
            "已导出的接受回执缺失或发生变化，请检查本站账本",
        )
        selected = [row for n, row in sorted(rows.items()) if n not in previous]
        policies = {}
        for revision in self.policy_references(selected):
            check(fingerprint(revision), "回执中的策略引用不符")
            value = read(self.study.directory / "execution-policies" / (revision + ".json"))
            check(policy_revision(value) == revision, "本地策略快照摘要不符")
            policies[revision] = value
        body = dict(
            schema="tide-r3-sites/v1",
            source=self.site,
            release=self.identity["release"],
            owners=self.identity["owners"],
            history=sorted(self.history.values(), key=lambda r: (r["model"], r["epoch"])),
            index=index,
            events=selected,
            policies=policies,
        )
        write_packet(path, body)
        return dict(
            file=str(path),
            source=self.site,
            bytes=path.stat().st_size,
            sent=len(body["events"]),
            cumulative=len(index),
            transfers=len(body["history"]),
            sha256=sha(path),
        )

    def ingest(self, path):
        self.writable()
        self.study.refresh()
        body = packet(path)
        source = body["source"]
        check(
            source != self.site and all(body[k] == self.identity[k] for k in ("release", "owners")),
            "导入小包需来自同一发布和归属清单的另一站",
        )
        self.load_history()
        history = dict(self.history)
        for row in body["history"]:
            dst = self.transfer_path(row)
            check(dst not in history or history[dst] == row, "同一代次出现不同的站点归属")
            if row["source"] == self.site:
                check(dst in self.history, "缺少本站签发过的撤销回执，需恢复原站账本")
            history[dst] = row
        combined = self.proof.transfers(history.values())
        check(
            all(self.event_hashes.get(key(name), h) == h for name, h in body["index"].items()),
            "对端累计目录与已导入的不可变回执不一致",
        )
        policies = body["policies"]
        check(
            isinstance(policies, dict)
            and self.policy_references(body["events"]) <= policies.keys()
            and all(isinstance(v, dict) and policy_revision(v) == h for h, v in policies.items()),
            "回执缺少对应的策略快照或其摘要不符",
        )
        additions = []
        for event in body["events"]:
            self.proof.event(event, source, combined)
            target = self.root / "events" / (key(event["id"]) + ".json")
            if target.is_file():
                check(read(target) == event, "导入的不可变回执冲突 " + event["id"])
            else:
                additions.append((target, event))
        self.check_append([event for _, event in additions])
        for revision, value in policies.items():
            bind(
                self.study.directory / "execution-policies" / (revision + ".json"),
                value,
                not self.study.ledger.static,
            )
        for dst, row in sorted(history.items(), key=lambda item: (item[1]["model"], item[1]["epoch"])):
            if dst not in self.history:
                bind(dst, row, not self.study.ledger.static)
        for target, event in additions:
            bind(target, event, not self.study.ledger.static)
        self.study.ready()
        self.study.finish()
        missing = [n for n in body["index"] if key(n) not in self.events]
        info = dict(
            source=source,
            records=len(body["events"]),
            new=len(additions),
            missing_from_snapshot=len(missing),
            pending=self.pending(),
            imported_at=time.time(),
            file_sha256=sha(path),
        )
        publish(self.root / "last-import.json", info, replace=True)
        return info

    def check_append(self, additions):
        # Validate dependencies which are already present before publishing any part of
        # this packet. Missing predecessors are kept as pending until their packet arrives.
        s = self.study
        points = {b: dict(group) for b, group in s.endpoints.items()}
        recipes = {**self.recipes, **s.decisions}
        held = {**self.held, **s.confirmed}
        seal = self.remote_seal or s.seal
        for row in additions:
            name, value = row["id"], row["value"]
            if row["kind"] == "recipe":
                recipes[value["model_binding"]] = value
            elif row["kind"] == "seal":
                seal = value
            elif name.startswith("held/"):
                held[row["model"]] = value["decision"]["product"]
            elif name.startswith("seg/"):
                _, b, n = name.split("/")
                points.setdefault(b, {})[n] = value["decision"]["product"]["endpoint"]
        for b, d in recipes.items():
            self.proof.recipe_ready(d, points.get(d["development_binding"], {}))
            mid = d["model"]
            name = f"s2-g{d['batch']}r{d['ranks']}"
            if seal:
                entry = seal["models"][mid]
                check(
                    entry["decision_sha256"] == hashed(d) and entry["case"] == name,
                    "封存的配方与逐项回执不符 " + mid,
                )
            for ep in points.get(b, {}).values():
                if ep["case"].startswith("s2-") and ep["tokens"] == 12 * 2**20:
                    check(ep["case"] == name, "正式端点没有使用已选配方 " + mid)
                    self.proof.parent_ready(b, ep, points[b])
                    if seal:
                        check(
                            entry["selection_nll"] == ep["nll"]
                            and entry["checkpoint_sha256"] == [r["sha256"] for r in ep["checkpoints"]],
                            "封存的各 rank 端点与回执不符 " + mid,
                        )
        if seal:
            h = hashed(seal)
            for mid, receipt in held.items():
                entry = seal["models"][mid]
                endpoint = points.get(entry["binding"], {}).get(entry["case"] + "@" + str(entry["tokens"]))
                check(
                    receipt["seal"] == h
                    and receipt["parent"] == entry["checkpoint_sha256"][0]
                    and (endpoint is None or receipt["coverage"] == endpoint["coverage"]),
                    "独立确认未使用被封存的权重 " + mid,
                )

    def refresh(self):
        self.load_history()
        s = self.study
        if self.scope:
            path = (s.trial.final_dir() if getattr(s, "trial", None) else s.results) / "site-cohort.json"
            if not s.seal and path.is_file():
                expected = s.build_seal()
                if expected:
                    check(read(path) == expected, "本站封存与逐项正式回执重算不符")
                    s.seal = expected
            return
        for path in (self.root / "events").glob("*.json"):
            if path.stem in self.events:
                continue
            row = read(path)
            check(
                path.stem == key(row["id"]) and row["source"] in SITES - {self.site}, "导入回执路径或来源不符"
            )
            self.proof.event(row, row["source"], self.assignments)
            name, mid, value = row["id"], row["model"], row["value"]
            if row["kind"] == "recipe":
                self.recipes[value["model_binding"]] = value
            elif row["kind"] == "seal":
                self.remote_seal = value
            else:
                p = value["decision"]["product"]
                if name in s.names:
                    s.native[mid] = p
                elif name.startswith("held/"):
                    self.held[mid] = p
                else:
                    _, b, n = name.split("/")
                    s.add_segment(b, n, p)
            self.events[path.stem] = row
            self.event_hashes[path.stem] = hashed(row)
        for binding, d in self.recipes.items():
            if binding not in s.decisions and self.proof.recipe_ready(
                d, s.endpoints.get(d["development_binding"], {})
            ):
                s.decisions[binding] = d
        if not s.seal:
            local = s.results / "cohort.json"
            proposed = (
                self.remote_seal if self.site != NPU_SITE else (read(local) if local.is_file() else None)
            )
            if proposed:
                expected = s.build_seal()
                if expected:
                    check(
                        expected == proposed and (not local.is_file() or read(local) == expected),
                        "目标站的封存与两站逐项回执重算不符",
                    )
                    s.seal = expected
        if s.seal:
            for mid, held in self.held.items():
                if mid in s.confirmed:
                    continue
                entry = s.seal["models"][mid]
                formal = s.endpoints[entry["binding"]][entry["case"] + "@" + str(entry["tokens"])]
                check(
                    held["seal"] == hashed(s.seal)
                    and held["parent"] == entry["checkpoint_sha256"][0]
                    and held["coverage"] == formal["coverage"],
                    "确认未绑定已封存的正式权重",
                )
                s.confirmed[mid] = held

    def pending(self):
        return dict(
            seal=bool(self.remote_seal and not self.study.seal),
            recipes=len(self.recipes.keys() - self.study.decisions.keys()),
            confirmations=len(self.held.keys() - self.study.confirmed.keys()),
        )

    def status(self):
        last = self.root / "last-import.json"
        s = self.study
        own = {m for m, (site, _) in self.assignments.items() if site == self.site}
        if self.scope:
            return dict(site=self.site, protocol=INDEPENDENT, recipe_authority=self.site, seal_authority=self.site,
                        owned_models=len(own), formal_owners=dict(Counter(s for s, _ in self.assignments.values())),
                        inter_site_dependencies=0, site_sealed=bool(s.seal),
                        owned_confirmations=len(own & s.confirmed.keys()))
        peer = self.assignments.keys() - own
        formals = {
            p["endpoint"]["model"] for p in s.products.values() if p["endpoint"]["tokens"] == 12 * 2**20
        }
        return dict(
            site=self.site,
            seal_authority=NPU_SITE,
            owned_models=len(own),
            formal_owners=dict(Counter(site for site, epoch in self.assignments.values())),
            transfers=len(self.history),
            imported_records=len(self.events),
            pending=self.pending(),
            owned_suffixes_waiting_for_recipe=sum(s.models[m]["binding"] not in s.decisions for m in own),
            peer_formals_outstanding=len(peer - formals),
            peer_confirmations_outstanding=len(peer - s.confirmed.keys()) if s.seal else None,
            last_import=read(last) if last.is_file() else None,
        )


def arguments(op, parser):
    op.add_argument(
        "--exchange-export", type=Path, metavar="FILE", help="导出本站已接受的小记录，可用 .json.gz"
    )
    op.add_argument("--exchange-import", type=Path, metavar="FILE", help="导入另一站的小包并推进封存")
    op.add_argument("--transfer-model", metavar="MODEL", help="由原站撤销未开始的正式链，随后用小包交接")
    op.add_argument(
        "--transfer-list", type=Path, metavar="FILE", help="按 JSON 模型 ID 数组逐项移交，重发同一代次可接续"
    )
    op.add_argument("--ownership", metavar="MODEL", help="查看该模型正式链的站点和归属代次")
    parser.add_argument("--to-site", choices=sorted(SITES))
    parser.add_argument("--expect-epoch", type=int, help="改派针对的当前归属代次，初始为 0")
    parser.add_argument("--since", type=Path, metavar="FILE", help="基于本站上次导出的小包只发送新增回执")


def requested(args):
    return bool(
        args.exchange_export
        or args.exchange_import
        or args.transfer_model
        or args.transfer_list
        or args.ownership
        or args.since
        or args.to_site
        or args.expect_epoch is not None
    )


def operation(args, study, checkpoints):
    ex = study.exchange
    check(not args.since or args.exchange_export, "--since 需配合 --exchange-export")
    if args.transfer_model or args.transfer_list:
        study.refresh()
        if args.transfer_list:
            return ex.transfer_list(read(args.transfer_list), args.to_site, args.expect_epoch)
        return ex.transfer(args.transfer_model, args.to_site, args.expect_epoch)
    check(args.to_site is None and args.expect_epoch is None, "--to-site 和 --expect-epoch 需配合改派操作")
    if args.ownership:
        return ex.ownership(args.ownership)
    if args.exchange_export:
        return ex.export(args.exchange_export, args.since, checkpoints)
    if args.exchange_import:
        return ex.ingest(args.exchange_import)
    raise ValueError("缺少跨站操作")
