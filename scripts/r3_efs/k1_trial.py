"""One elected K1 trajectory in the c945 target partition; shared work keeps its original ledger."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import math
import re
import time

from .assets import read, sha
from .capacity import OOM, SCREEN, validate_target_oom
from .ledger import Claim, bind, key, wire
from .sites import BASE, TARGET

MODEL = "low-activity-multiscale_timed-mixed-n16-d128-k1-d8614748b3"
OLD = "56e75189464aa936503606775cca97240d56d890abd4e21787923a8309fb13a2"
SOURCE = "92351d795193d742749568c9958b77fcf1fcf0fdf40d7826ee9dc7f157081560"
PRODUCER = "fb82cd0676f05e2aed1ae54d38aa2c6d3b1f3a70ac3cc508f56f1108641efebb"
# Decoded and verified from the two immutable c945 NPU checkpoint bodies.
STATES = {
    "2026112001": "eed1991578e60aa70701589ba6107bfb871a0c47d8a62009790dca807c624cea",
    "2026112002": "e7adf9dd999bfc7a87902d4de8db64c58fcf28c037f11f7d28c093e06fc12903",
}
WORKERS = {
    "tide_worker_profile.py": "efbcb89d5101e9002696e760463917b15a7dc34a56786457d383fc878713db41",
    "tide_segmented_worker.py": "4e9a4bf3fc92ea55edf1fbb4bc8b49535fd16a9ace18457e73a85e7ad7ee0224",
}
SPACE = "k1-005"
MI = 1048576
POINT = f"s0-g32r4@{SCREEN}"
PREFIX = f"seg/{OLD}/s2-prefix@{MI}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(wire(value)).hexdigest()


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


@contextmanager
def election_lock(state):
    folder = state / SPACE
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "election.lock").open("a+b") as handle:
        fcntl.lockf(handle, fcntl.LOCK_EX)
        yield


def revised_spec(release, handoff=None):
    """Derive the specification from frozen bytes. Also works in a detached results archive."""
    path = release / "specs" / (OLD + ".json")
    old = read(path)
    require(sha(path) == OLD and old["source"] == PRODUCER and old["model"] == MODEL, "K1 原始绑定不符")
    source = release / "payload/bases" / SOURCE / "base.json"
    base = read(source)
    require(
        base["identity"] == SOURCE
        and sha(source)
        == read(release / "release.json")["files"][f"payload/bases/{SOURCE}/base.json"]["sha256"],
        "K1 分块基座与 c945 不符",
    )
    spec = deepcopy(old)
    spec.update(source=SOURCE, source_manifest=sha(source), k1_trial="c945-005")
    spec.setdefault("bundle", {}).update(WORKERS)
    for t in spec["tasks"].values():
        ident = t["source_identity"]
        files = ident["source_files"]
        for path in files:
            files[path] = base["files"][base["paths"][path]]["sha256"]
        require(hashlib.sha256(wire(ident).rstrip(b"\n")).hexdigest() == SOURCE, "K1 源码身份不符")
        seed = str(t["seed"])
        if seed in STATES:
            p = {**spec["parents"][seed], "state_sha256": STATES[seed]}
        elif handoff:
            p = dict(handoff["parent"])
            require(
                fingerprint(p["sha256"])
                and fingerprint(p["state_sha256"])
                and p["tokens"] == MI
                and p["path"] == f"objects/{p['sha256']}.pt"
                and p["task_id"] == t["id"]
                and type(handoff["generation"]) is int
                and handoff["generation"] >= 1
                and fingerprint(handoff["decision_sha256"]),
                "旧 s2 父权重登记不符",
            )
            spec["cases"].pop("s2-prefix")
        else:
            continue
        spec["parents"][seed] = p
        t["foundation_parent"] = dict(
            source=PRODUCER, state_sha256=p["state_sha256"], tokens=MI, task_id=p["task_id"]
        )
        for c in spec["cases"].values():
            if c["task"] == t["id"] and c["kind"] != "prefix":
                c.pop("prefix_case", None)
                c["parent"] = p
    return spec


def prefix_handoff(decision, spec, old_plan):
    ep = decision["product"]["endpoint"]
    (rank,) = ep["checkpoints"]
    part = decision["product"]["records"]["prefix.json"]["checkpoint"]
    task = spec["cases"]["s2-prefix"]["task"]
    require(
        decision["task"] == PREFIX
        and decision["status"] == "completed"
        and ep["plan"] == old_plan
        and ep["model"] == MODEL
        and ep["case"] == "s2-prefix"
        and ep["seed"] == spec["seed_order"][2]
        and rank["task_id"] == part["task_id"] == task
        and rank["sha256"] == part["sha256"]
        and rank["tokens"] == ep["tokens"] == MI
        and rank["state_sha256"] == part.get("state_sha256", rank["state_sha256"])
        and fingerprint(rank["state_sha256"])
        and fingerprint(rank["sha256"]),
        "旧 s2 前缀的代次、状态或种子不符",
    )
    h = rank["sha256"]
    return dict(
        decision_sha256=digest(decision),
        generation=decision["generation"],
        owner=decision["owner"],
        parent=dict(
            path=f"objects/{h}.pt", sha256=h, state_sha256=rank["state_sha256"], task_id=task, tokens=MI
        ),
    )


def enroll(study, checkpoints):
    folder = study.directory / SPACE
    marker = folder / "enrollment.json"
    with election_lock(study.directory):
        if marker.is_file():
            return read(marker)
        choice = study.directory / "decisions" / (OLD + ".json")
        old_choice = read(choice) if choice.is_file() else None
        handoff = None
        prefix_status = "existing_recipe" if old_choice else "fresh_formal_seed"
        if old_choice:
            require(
                old_choice["model"] == MODEL and old_choice["model_binding"] == OLD, "旧 K1 正式配方身份不符"
            )
        else:
            _, d, _ = study.ledger.inspect(PREFIX)
            if (d or {}).get("status") == "completed":
                proof = study.exchange.proof
                src = study.ledger.files(PREFIX, d["generation"])
                try:
                    proof.event(
                        dict(
                            kind="accepted",
                            id=PREFIX,
                            model=MODEL,
                            source=TARGET,
                            epoch=0,
                            value=dict(
                                owner=read(src / "owner.json"), decision=d, assignment=read(src / "site.json")
                            ),
                        ),
                        TARGET,
                        study.exchange.assignments,
                        scope=study.exchange.scope,
                    )
                    proposal = prefix_handoff(d, study.spec(OLD), proof.plan(OLD))
                    p = checkpoints / "objects" / proposal["parent"]["sha256"]
                    if p.is_file() and sha(p) == p.name:
                        handoff, prefix_status = proposal, "verified_old_formal_seed"
                    else:
                        prefix_status = "old_formal_body_unavailable"
                except (OSError, ValueError, TypeError, KeyError) as error:
                    prefix_status = "old_formal_receipt_unusable: " + str(error)
        record = dict(
            schema="tide-r3-k1-enrollment/v1",
            release=BASE,
            site=TARGET,
            model=MODEL,
            old=OLD,
            prefix_status=prefix_status,
            existing_recipe=digest(old_choice) if old_choice else None,
            formal_parent=handoff,
            revised=digest(revised_spec(study.release, handoff)),
            at=time.time(),
        )
        return bind(marker, record)


class Trial:
    def __init__(self, release, state, results, models):
        self.state, self.results = state, results
        e = self.enrollment = read(state / SPACE / "enrollment.json")
        require(
            e["schema"] == "tide-r3-k1-enrollment/v1"
            and e["release"] == BASE
            and e["site"] == TARGET
            and e["model"] == MODEL
            and e["old"] == OLD
            and models[MODEL]["binding"] == OLD
            and sha(release / "release.json") == BASE,
            "K1 登记属于另一批次",
        )
        self.spec = revised_spec(release, e["formal_parent"])
        self.binding = digest(self.spec)
        require(self.binding == e["revised"], "K1 登记与分块配方摘要不符")
        self.probe = f"seg/{self.binding}/{POINT}"
        self.screens = {f"s{i}-g{b}r{r}@{SCREEN}" for i in (0, 1) for b, r in ((4, 1), (8, 2), (32, 4))}
        self.old_row = dict(models[MODEL])
        self.revised_row = {
            **self.old_row,
            "binding": self.binding,
            "parents": self.spec["parents"],
            "source": SOURCE,
        }
        self.private = e["existing_recipe"] is None
        if not self.private:
            require(
                sha(state / "decisions" / (OLD + ".json")) == e["existing_recipe"]
                and e["formal_parent"] is None,
                "登记前已冻结的 K1 决定摘要不符",
            )
        # Partition by the complete finite set of task keys. Directory listing never opens
        # every owner just to discover whether it belongs to a different generation of the program.
        original = read(release / "specs" / (OLD + ".json"))
        self.keys = {
            b: {key(f"seg/{b}/{n}@{t}") for n, c in s["cases"].items() for t in c["milestones"]}
            for b, s in ((OLD, original), (self.binding, self.spec))
        }
        self.held = {key("held/" + m) for m in models}
        self.fallback_formals = {
            key(f"seg/{OLD}/{n}@{t}")
            for n, c in original["cases"].items()
            if n.startswith("s2-g")
            for t in c["milestones"]
        }
        self.old_large = {
            key(f"seg/{OLD}/s{i}-g32r4@{t}")
            for i in (0, 1)
            for t in original["cases"]["s0-g32r4"]["milestones"]
        }
        self.fallback = None
        self.read_fallback()

    def read_fallback(self):
        file = self.state / SPACE / "fallback.json"
        if self.fallback is None and file.is_file():
            value = read(file)
            self.validate_fallback(value)
            self.fallback = value
        return self.fallback

    @property
    def revised(self):
        return self.private and not self.fallback

    def validate_fallback(self, value):
        require(
            self.private
            and value["schema"] == "tide-r3-k1-fallback/v1"
            and value["enrollment"] == digest(self.enrollment)
            and value["task"] == self.probe
            and value["sessions"]
            and value["proofs"],
            "K1 回退身份或现场证据缺失",
        )
        from .dispatch import hardware_class

        proofs = []
        for g, expected in value["proofs"].items():
            require(re.fullmatch(r"[1-9][0-9]*", g) and fingerprint(expected), "回退的代次或摘要格式不符")
            d = read(self.state / SPACE / "tasks" / key(self.probe) / g / "decision.json")
            require(
                digest(d) == expected
                and d["task"] == self.probe
                and str(d["generation"]) == g
                and d["status"] == "retry",
                "回退缺少原始 OOM 代次",
            )
            raw = d["capacity_oom"]
            validate_target_oom(raw)
            require(
                all(raw[k] == d[k] for k in ("task", "generation", "owner"))
                and raw["binding"] == self.binding
                and raw["model"] == MODEL
                and raw["release"] == BASE,
                "回退 OOM 与本次分块试验不符",
            )
            proofs.append(raw["profile"])
        for session in value["sessions"]:
            chips = session["chip_profiles"]
            require(
                len(chips) >= 4
                and len({digest(hardware_class(p)) for p in chips}) == 1
                and session["owner"]
                and abs(value["at"] - session["at"]) <= value["lease_seconds"],
                "回退缺少仍在接单的新版四卡实例记录",
            )
            p = sorted(chips, key=lambda x: x["available_mib"], reverse=True)[3]
            require(
                any(
                    hardware_class(p) == hardware_class(q) and p["available_mib"] <= q["available_mib"]
                    for q in proofs
                ),
                "仍有未试的四卡容量档",
            )

    def consider_fallback(self, study):
        if not self.revised or (self.binding, POINT) in study.products:
            return
        proofs = [
            v
            for (n, _), v in study.ledger.capacity_failures.items()
            if n == self.probe and v["status"] == "retry"
        ]
        if not proofs:
            return
        from .dispatch import hardware_class

        groups = []
        sessions = []
        now = time.time()
        for path in (self.results / "sessions").glob("*/status.json"):
            record = read(path)
            if (
                not record.get("k1_eligible")
                or record["state"] != "running"
                or abs(now - record["at"]) > study.ledger.lease
                or path.with_name("drain.json").exists()
            ):
                continue
            session = record.get("chip_profiles", [None] * record.get("healthy_chips", 0))
            if len(session) < 4:
                continue
            if not all(session):
                return
            classes = {}
            for chip in session:
                classes.setdefault(digest(hardware_class(chip)), []).append(chip)
            if len(classes) != 1:
                return  # Do not infer the capacity of an unmeasured heterogeneous group.
            sessions.append(dict(owner=path.parent.name, at=record["at"], chip_profiles=session))
            groups.append(sorted(session, key=lambda p: p["available_mib"], reverse=True)[3])
        if not groups or not all(
            any(
                hardware_class(p) == hardware_class(v["capacity_oom"]["profile"])
                and p["available_mib"] <= v["capacity_oom"]["profile"]["available_mib"]
                for v in proofs
            )
            for p in groups
        ):
            return
        with election_lock(self.state):
            _, last, owner = study.ledger.inspect(self.probe)
            if self.read_fallback():
                return
            if owner and owner["owner"] != study.ledger.owner and study.ledger.expired(owner["owner"]):
                # A partially timed probe restarts at its verified 1 Mi-token parent.
                study.ledger.close_with_snapshot(Claim(**owner), "fenced", lambda _: None, last, "lost_owner")
                _, last, owner = study.ledger.inspect(self.probe)
            if owner or (last or {}).get("status") not in ("retry", "released", "fenced"):
                return
            value = dict(
                schema="tide-r3-k1-fallback/v1",
                task=self.probe,
                enrollment=digest(self.enrollment),
                sessions=sessions,
                lease_seconds=study.ledger.lease,
                proofs={str(p["generation"]): digest(p) for p in proofs},
                at=now,
            )
            self.validate_fallback(value)
            bind(self.state / SPACE / "fallback.json", value)
            self.fallback = value

    def prefer_other_host(self, logdir, chips):
        # An alternative only yields briefly to a comparable, recently advertised B1 group.
        # Stale host/RAM telemetry cannot strand an otherwise admissible probe.
        if not chips or all("910B1" in str(p["chip_model"]).upper() for p in chips.values()):
            return False
        now = time.time()
        if not hasattr(self, "first_offer"):
            self.first_offer = now
        if now - self.first_offer >= 15:
            return False
        size = sorted((p["available_mib"] for p in chips.values()), reverse=True)[3]
        for path in logdir.parent.glob("*/status.json"):
            if path.parent == logdir or path.with_name("drain.json").is_file():
                continue
            rec = read(path)
            if (
                rec.get("state") == "running"
                and rec.get("k1_eligible")
                and abs(now - rec["at"]) <= 70
                and sum(
                    "910B1" in str(p["chip_model"]).upper() and p["available_mib"] >= size - 1024
                    for p in rec.get("k1_free_chips", [])
                )
                >= 4
            ):
                return True
        return False

    def dependency(self, stage, name, original):
        if not self.revised or name == self.probe:
            return original
        steps = original.split(" + ") if original else []
        if stage == "screen":
            steps.append(self.probe)
        elif stage in ("prefix", "follow", "new_b"):
            steps.extend(f"seg/{self.binding}/{n}" for n in sorted(self.screens))
        return " + ".join(dict.fromkeys(steps))

    def small_recipe_exclusions(self, rows, strategy, readonly):
        old = next((r for r in rows if (r["batch"], r["ranks"], r["limit"]) == (32, 4, SCREEN)), None)
        if old is None:
            policy = {
                **strategy,
                "max_candidate_ranks": 2,
                "model": MODEL,
                "k1_fallback": digest(self.fallback),
            }
            if not readonly:
                bind(self.state / "strategies" / (digest(policy) + ".json"), policy)
            old = dict(batch=32, ranks=4, limit=SCREEN, kind="not_tested", proof=policy)
        return [r for r in rows if r["batch"] != 32] + [old]

    def private_task(self, name):
        return self.private and (
            name.startswith(("held/", f"seg/{self.binding}/"))
            or self.fallback
            and name.startswith(f"seg/{OLD}/s2-g")
        )

    def task_root(self, name):
        return self.state / SPACE if self.private_task(name) else self.state

    def route(self, hashed, private):
        if not self.private:
            return not private
        hidden = self.keys[OLD] if self.revised else self.fallback_formals | self.old_large
        if private:
            return hashed in self.held or hashed in (
                self.keys[self.binding] if self.revised else self.fallback_formals
            )
        return hashed not in hidden and hashed not in self.held

    def folders(self):
        return (
            p
            for private, root in ((False, self.state), (True, self.state / SPACE))
            for p in (root / "tasks").glob("*")
            if self.route(p.name, private)
        )

    def decisions(self):
        for p in (self.state / "decisions").glob("*.json"):
            if not self.private or p.stem != OLD:
                yield p
        b = self.binding if self.revised else OLD
        path = self.state / SPACE / "decisions" / (b + ".json")
        if self.private and path.is_file():
            yield path

    def final_dir(self):
        return self.results / SPACE if self.private else self.results

    def accepted_dir(self, name):
        return self.results / SPACE if self.private_task(name) else self.results

    def decision_file(self, binding):
        root = self.state / SPACE if self.private and binding in (self.binding, OLD) else self.state
        return root / "decisions" / (binding + ".json")

    def apply(self, study):
        row = self.revised_row if self.revised else self.old_row
        if getattr(self, "applied", None) == row["binding"]:
            return
        self.applied = row["binding"]
        study.models[MODEL] = row
        study.specs[self.binding] = self.spec
        study.exchange.proof.extra_specs = {self.binding: self.spec}
        study.exchange.proof.bindings[self.binding] = MODEL
        study.capacity_watch.add((MODEL, 32, 4))
        if self.private:
            # Switches precede any revised formal decision or confirmation. Re-read
            # the newly authoritative K1 generations, leaving unrelated owners alone.
            for b in (OLD, self.binding):
                study.decisions.pop(b, None)
                study.endpoints.pop(b, None)
                for pair in [p for p in study.products if p[0] == b]:
                    del study.products[pair]
                for h in self.keys[b]:
                    name = study.seen.pop(h, None)
                    study.terminal.discard(h)
                    if name:
                        study.blocked.pop(name, None)
                        study.accepted.pop(name, None)
            study.review.pop(MODEL, None)
        policy = study.execution_policy
        if not hasattr(self, "budget"):
            self.budget = {n: r for n, r in policy.rows.items() if n.startswith(f"seg/{OLD}/")}
        for n, r in self.budget.items():
            new = n.replace(OLD, self.binding)
            if self.revised:
                policy.rows.pop(n, None)
                if n.split("/")[-1].split("@")[0] in self.spec["cases"]:
                    case = self.spec["cases"][new.split("/")[-1].split("@")[0]]
                    dep = r["dependency"].replace(OLD, self.binding)
                    if self.enrollment["formal_parent"] and case["kind"] == "formal":
                        dep = dep.replace(f"seg/{self.binding}/s2-prefix@{MI}", case["parent"]["sha256"])
                    policy.rows[new] = {**r, "task": new, "dependency": self.dependency(r["stage"], new, dep)}
            else:
                policy.rows.pop(new, None)
                policy.rows[n] = r

    def summary(self, study):
        old = self.state / "decisions" / (OLD + ".json")
        g, dec, owner = study.ledger.inspect(self.probe)
        ready = (self.binding, POINT) in study.products
        state = (
            "保留登记前的正式配方"
            if not self.private
            else "分块首测独占 OOM，按旧实现小配方选方"
            if self.fallback
            else "分块首测通过，按同一实现继续配对、选方和确认"
            if ready
            else "分块首测待诊断"
            if (dec or {}).get("status") == "blocked"
            else "分块首测已认领"
            if owner
            else "等待新版实例的四张可用卡"
        )
        return dict(
            state=state,
            model=MODEL,
            binding=study.models[MODEL]["binding"],
            enrollment=self.enrollment,
            probe=self.probe,
            generation=g,
            owner=(owner or {}).get("owner"),
            reason=(dec or {}).get("reason"),
            completed_screens=len(self.screens.intersection(study.endpoints.get(self.binding, {}))),
            fallback=self.fallback,
            legacy_recipe_sha256=sha(old) if old.is_file() else None,
        )

    def report(self, study, checkpoints):
        s = self.summary(study)
        lines = [
            f"K1 · {s['state']}",
            f"当前正式链绑定 {s['binding']}",
        ]
        if self.private:
            lines.append(f"新版初筛 {s['completed_screens']}/6 · 首测代次 {s['generation']}")
        if s["owner"]:
            lines.append("首测会话 " + s["owner"])
            c = Claim(self.probe, s["generation"], s["owner"])
            folder = checkpoints / "attempts" / c.token
            area = folder / "models" / self.binding / "out/s0-g32r4"
            for i in range(4):
                f = area / f"progress-{i}.json"
                first = (area / f"first-g{c.generation}-r{i}.json").is_file()
                if f.is_file():
                    lines.append(
                        f"rank {i} · {read(f)['tokens']:,}/{SCREEN:,} token · 首次反向{'成功' if first else '待测'}"
                    )
        if s["reason"]:
            lines.append("最近代次原因 " + s["reason"])
        for (task, gen), decision in sorted(study.ledger.capacity_failures.items()):
            if task == self.probe:
                raw = decision["capacity_oom"]
                log = raw["log"]
                error = list(OOM.finditer(log["text"]))[-1]
                lines.append(
                    f"第 {gen} 代独占显存不足 · {raw['profile']['chip_model']} · rank {log['rank']} · "
                    f"申请 {error['amount']} {error['unit']} · 当时空闲 {error['free']} {error['free_unit']} · "
                    f"会话 {raw['owner']}"
                )
        product = study.products.get((self.binding, POINT))
        if product:
            ep = product["endpoint"]
            lines.append(
                f"首测 {product['execution']['capacity_profile']['chip_model']} · {ep['rate']:.2f} token/s · 选择集 {ep['selection_tokens']:,} token · NLL {ep['nll']:.6g}"
            )
            for r in product["execution"]["target_hbm"]["ranks"]:
                lines.append(
                    f"rank {r['rank']} · 物理卡 {r['physical']} · 进程峰值 {r['driver_bytes'] / 2**30:.2f} GiB · "
                    f"分配器峰值 allocated {r['allocated_bytes'] / 2**30:.2f} / reserved {r['reserved_bytes'] / 2**30:.2f} GiB"
                )
        choice = study.decisions.get(study.models[MODEL]["binding"])
        lines.append(f"正式配方 {choice['batch']}/{choice['ranks']}" if choice else "正式配方待定")
        if s["legacy_recipe_sha256"] and self.private:
            lines.append("登记后旧作业发布了另一份决定，已留档 " + s["legacy_recipe_sha256"])
        return "\n".join(lines)


def verify_probe(product, claim, spec):
    """The first accepted endpoint is also the first comparable four-rank screen."""
    ep = product["endpoint"]
    c = spec["cases"]["s0-g32r4"]
    first = product.get("first_updates") or []
    execution = product["execution"]
    sample = execution.get("target_hbm") or {}
    profile = execution.get("capacity_profile") or {}
    timing = ep.get("efs_timing") or []
    ranks = sample.get("ranks") or []
    require(
        ep["tokens"] == SCREEN
        and ep["parent"] == c["parent"]["sha256"]
        and ep["selection_tokens"] == 16384
        and ep["seed"] == spec["seed_order"][0]
        and ep["steps"] == MI // (4 * 128) + 32
        and ep["batch"] == 32
        and ep["world"] == 4
        and len(timing) == 4
        and all(
            t["begin"] == MI
            and t["end"] == t["measured_to"] == SCREEN
            and math.isfinite(t["seconds"])
            and t["seconds"] > 0
            for t in timing
        )
        and ep["rate"] == (SCREEN - MI) / max(t["seconds"] for t in timing),
        "invalid K1 screen exposure or timing",
    )
    require(
        len(first) == len(ranks) == 4
        and sample.get("qualified")
        and profile.get("chip_model")
        and sample["task"] == claim.task
        and sample["generation"] == claim.generation
        and execution["chip_mode"] == "exclusive"
        and len({r["physical"] for r in ranks}) == 4,
        "missing exclusive four-rank probe measurements",
    )
    from .dispatch import hardware_class
    from .hbm import identity

    recipe = dict(binding=digest(spec), model=MODEL, batch=32, ranks=4, path="training")
    queue = execution["runq"]
    places, observations = queue.get("placements") or [], queue.get("rank_observations") or []
    require(
        sample.get("recipe") == recipe
        and sample.get("hardware") == hardware_class(profile)
        and sample.get("key") == identity([sample["hardware"], recipe])
        and queue.get("key") == claim.token
        and queue.get("state") == "completed"
        and len(places) == len(observations) == 4,
        "unbound hardware or runq probe measurements",
    )
    by_rank = {o["rank"]: o for o in observations}
    for i, (f, r) in enumerate(zip(first, ranks)):
        o = by_rank.get(i, {})
        require(
            r["rank"] == i == f["rank"]
            and r["physical"] == f["chip"]
            and r["clean"]
            and r["allocated_bytes"] > 0
            and r["reserved_bytes"] >= r["allocated_bytes"]
            and r["driver_bytes"] > 0
            and f["from_tokens"] == MI
            and f.get("resume_sha256") is None
            and f["tokens"] == MI + 4096
            and f["steps"] + 31 == ep["steps"]
            and f["plan"] == ep["plan"]
            and f["case"] == ep["case"]
            and f["parent"] == ep["parent"]
            and f["generation"] == claim.generation
            and f["allocation"] == product["records"][f"done-{SCREEN}-{i}.json"]["allocation"]
            and places[i]["physical"] == r["physical"] == o.get("physical_chip")
            and o.get("peak_hbm_bytes") == r["driver_bytes"]
            and o.get("job") == queue.get("id")
            and not o.get("external_seen")
            and o.get("max_queue_peers") == 0
            and f["seed"] == ep["seed"]
            and math.isfinite(f["loss"])
            and math.isfinite(f["grad_norm"]),
            "incomplete first-backward or HBM probe measurements",
        )


def archive_history(trial, archive, record, proof, assignments, scope, capacity_decision, release):
    """Keep the inactive K1 generations, including their original bytes, out of the scientific counts."""
    from .capacity import validate_review

    state = trial.state
    history = {}

    def keep(path):
        name = path.relative_to(state).as_posix()
        value = record(archive, path, "state/" + name)
        history[name] = digest(value)
        return value

    if trial.private:
        path = state / "decisions" / (OLD + ".json")
        if path.is_file():
            old = keep(path)
            require(old["model_binding"] == OLD and old["model"] == MODEL, "留档的旧正式决定不符")
    for root, keys in ((state, trial.keys[OLD]), (state / SPACE, trial.keys[trial.binding])):
        for h in sorted(keys):
            private = root != state
            if trial.route(h, private):
                continue
            folder = root / "tasks" / h
            g = 1
            while (folder / str(g) / "owner.json").is_file():
                src = folder / str(g)
                owner = keep(src / "owner.json")
                require(owner["generation"] == g and key(owner["task"]) == h, "留档的 K1 认领不符")
                site = keep(src / "site.json") if (src / "site.json").is_file() else None
                if not (src / "decision.json").is_file():
                    break
                d = keep(src / "decision.json")
                require(all(d[k] == owner[k] for k in ("generation", "owner", "task")), "留档的 K1 裁决不符")
                if "capacity_oom" in d:
                    validate_target_oom(d["capacity_oom"])
                    if trial.fallback and private:
                        capacity_decision(d, owner, site, archived_probe=True)
                if (src / "capacity-review.json").is_file():
                    review = keep(src / "capacity-review.json")
                    validate_review(review, d)
                    if trial.fallback and root == state:
                        capacity_decision(review, owner, site)
                if trial.fallback and root == state and "capacity_oom" in d:
                    capacity_decision(d, owner, site)
                if (src / "retry.json").is_file():
                    from .ledger import retry_authorization

                    require(keep(src / "retry.json") == retry_authorization(d), "留档 K1 重试授权不符")
                g += 1
    handoff = trial.enrollment["formal_parent"]
    if handoff:
        # The old accepted formal-seed prefix has its own source/plan and remains independently verifiable.
        old_proof = type(proof)(
            release, BASE, proof.owners, {**proof.models, MODEL: trial.old_row}, proof.native
        )
        src = state / "tasks" / key(PREFIX) / str(handoff["generation"])
        owner, d, site = [read(src / n) for n in ("owner.json", "decision.json", "site.json")]
        old_proof.event(
            dict(
                kind="accepted",
                model=MODEL,
                id=PREFIX,
                source=TARGET,
                epoch=0,
                value=dict(owner=owner, decision=d, assignment=site),
            ),
            TARGET,
            assignments,
            scope=scope,
        )
        require(handoff == prefix_handoff(d, old_proof.spec(OLD), old_proof.plan(OLD)), "s2 交接与获胜代次不符")
    return dict(records=len(history), sha256=digest(history))
