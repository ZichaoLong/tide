"""Use target rank peaks for admission. Scientific work and its EFS generation remain authoritative."""
import hashlib
import json
from math import ceil
import os
import sys


MIB = 2 ** 20


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def instance_memory(chips):
    """runq chooses the physical group. Reuse a profile only on a homogeneous allocation."""
    hardware = None
    budgets = []
    homogeneous = True
    for chip in chips.values():
        group = {k: v for k, v in chip.items() if k != "available_mib"}
        if not group.get("chip_model") or hardware is not None and hardware != group:
            homogeneous = False
        hardware = group
        budgets.append(chip["available_mib"])
    return (hardware if homogeneous else None), sorted(budgets, reverse=True)


def padded(peak):
    return peak + max(1024, (peak + 9) // 10)


def forecast_probes(study, rows):
    """Map the proposed target recipes to site evidence; a mixed hardware class stays cold."""
    profiles = {}
    def key(recipe):
        return (recipe["model"], recipe["binding"], recipe["batch"], recipe["ranks"], recipe["path"])
    for profile in study.ledger.target_memory.profiles.values():
        profiles.setdefault(key(profile["recipe"]), []).append(profile)
    site = study.execution_policy.site_config("target-npu")
    result = {}
    for row in rows:
        if row["stage"] == "original_b":
            continue
        model, name = row["model"], row["task"]
        ev = row["stage"] == "confirmation"
        binding = study.models[model]["binding"] if ev else name.split("/")[1]
        batch, ranks = int(row["batch"]), int(row["ranks"])
        recipe = (model, binding, batch, ranks, "evaluation" if ev else "training")
        observed = profiles.get(recipe, [])
        single = observed[0] if len(observed) == 1 else {}
        guarded = (model, batch, ranks) in study.capacity_watch
        parent = name.replace("/s1-g", "/s0-g") if guarded and "/s1-g" in name else None
        result[name] = dict(key=recipe, guarded=guarded, predecessor=parent,
                            qualified=single.get("qualified", False), peak=single.get("peak_mib", 0),
                            shared_oom=any(x["shared_oom"] for x in observed),
                            manual=site.get("hbm_mib_by_task", {}).get(name, site.get("hbm_mib_by_model", {}).get(model, 0)))
    return result


class TargetMemory:
    def __init__(self):
        self.profiles = {}
        self.live_files = set()
        self.probe_rounds = {}
        self.exclusive_retries = set()

    def add(self, sample):
        if not sample:
            return
        profile = self.profiles.setdefault(sample["key"], dict(recipe=sample["recipe"], hardware=sample["hardware"],
                                                peak_mib=0, qualified=False, shared_oom=False))
        if sample["peak_mib"] > profile["peak_mib"]:
            profile["peak_mib"] = sample["peak_mib"]
            profile["peak_source"] = {k: sample[k] for k in ("task", "generation", "stage")}
        if sample.get("qualified") and not profile["qualified"]:
            profile["qualification_source"] = {k: sample[k] for k in ("task", "generation", "stage")}
        profile["qualified"] |= sample.get("qualified", False)
        profile["shared_oom"] |= sample.get("shared_oom", False)

    def plan(self, work, instance):
        hardware, sizes = instance
        world = work["world"]
        if "hbm_batch" not in work:
            return work
        budget = max(1, sizes[world - 1]) if len(sizes) >= world else work["hbm_mib"]
        recipe = dict(binding=work["binding"], model=work["model"], batch=work["hbm_batch"],
                      ranks=world, path="evaluation" if work["kind"] == "held" else "training")
        key = identity([hardware, recipe]) if hardware else None
        profile = self.profiles.get(key, {})
        peak = profile.get("peak_mib", 0)
        known = profile.get("qualified", False)
        # An explicit site request is a floor. A foreign-site estimate cannot prevent
        # the first real measurement on an idle target group.
        request = padded(peak) if known else max(peak, min(work["hbm_mib"], budget))
        shared_oom = profile.get("shared_oom") or work["name"] in self.exclusive_retries
        exclusive = not known or shared_oom or request > budget or work["chip_mode"] == "exclusive"
        if exclusive:
            request = max(peak, min(request, budget))
        request = max(request, work.get("manual_hbm_mib", 0))
        mode = "exclusive" if exclusive else "shared"
        if shared_oom:
            basis = "exclusive_after_shared_oom"
        elif key is None:
            basis = "unidentified_hardware"
        else:
            basis = "target_measured" if known else "first_exclusive"
        return {**work, "hbm_mib": request, "chip_mode": mode, "share_width": 1 if exclusive else work["share_width"],
                "reservation_seconds": work["estimated_seconds"] if exclusive else work["reservation_seconds"],
                "target_memory": dict(key=key, recipe=recipe, hardware=hardware, source=basis,
                                      observed_mib=peak, reference_mib=work["hbm_mib"])}

    def probe(self, work, ledger, claim=None, *, independent=False):
        """Prefer a new recipe; ordinary siblings may use disjoint, immediately free chips."""
        from .assets import read
        from .ledger import publish
        info = work.get("target_memory", {})
        if info.get("source") != "first_exclusive":
            return True
        key = info["key"]
        number = self.probe_rounds.get(key, 1)
        while True:
            root = ledger.trial.task_root(work['name']) if getattr(ledger, 'trial', None) else ledger.state
            path = root / "target-hbm/probes" / key / str(number)
            try:
                owner = read(path)
            except FileNotFoundError:
                if claim is None:
                    return True
                owner = vars(claim)
                if publish(path, owner, exclusive=not ledger.static):
                    return True
                continue
            if claim and owner == vars(claim):
                return True
            if ((ledger.files(owner["task"], owner["generation"]) / "decision.json").is_file()
                    or owner["owner"] != ledger.owner and ledger.expired(owner["owner"])):
                ledger.inspect(owner["task"])
                number += 1
                self.probe_rounds[key] = number
                continue
            return bool(independent and not work.get("capacity_watch") and work["chip_mode"] == "exclusive")

    def refresh_live(self, state):
        from .assets import read
        folder = state / "target-hbm/peaks"
        for path in folder.glob("*.json"):
            if path.name not in self.live_files:
                self.add(read(path))
                self.live_files.add(path.name)

    def publish_overrun(self, ledger, work, sample):
        from .assets import read
        from .ledger import publish
        if not sample or sample["peak_mib"] <= work["hbm_mib"]:
            return
        # Rate-limit EFS writes while keeping exact observations. Rounding a peak
        # above the physical idle capacity could strand a perfectly viable exclusive task.
        prior = self.profiles.get(sample["key"], {}).get("peak_mib", 0)
        if (sample["peak_mib"] + 255) // 256 <= (prior + 255) // 256:
            return
        name = f"{sample['key']}-{sample['peak_mib']}.json"
        if name in self.live_files:
            return
        high = {**sample, "qualified": False}
        path = ledger.state / "target-hbm/peaks" / name
        if not publish(path, high, exclusive=not ledger.static):
            high = read(path)
        self.live_files.add(name)
        self.add(high)

    def status(self, model=None):
        rows = [p for p in self.profiles.values() if model is None or p["recipe"]["model"] == model]
        status = dict(shapes=len(rows), qualified=sum(r["qualified"] for r in rows),
                      exclusive_after_shared_oom=sum(r["shared_oom"] for r in rows))
        if model is not None:
            status["profiles"] = rows
        return status


def sample(work, claim, receipt, chips, *, folder=None, product=None, shared_oom=False):
    """Use the actual runq placement and only HBM attributable to this attempt."""
    from .assets import read
    info = work.get("target_memory")
    if not info or receipt.get("key") != claim.token or receipt.get("backend") != "npu":
        return None
    world = work["world"]
    places = receipt.get("placements") or []
    if len(places) != world or len({(p["card"], p["physical"]) for p in places}) != world:
        return None
    group = [chips.get(f"{p['card']}/{p['physical']}") for p in places]
    if not all(group):
        return None
    hardware, _ = instance_memory(dict(enumerate(group)))
    if not hardware:
        return None
    key = identity([hardware, info["recipe"]])
    rows = {r["rank"]: r for r in (receipt.get("rank_observations") or [])}
    ranks = []
    for rank, place in enumerate(places):
        row = rows.get(rank, {})
        driver_seen = (row.get("physical_chip") == place["physical"]
                       and row.get("job") == receipt.get("id") and row.get("generation") == receipt.get("generation")
                       and row.get("samples", 0) > row.get("missing_process_samples", 0))
        driver = (row.get("peak_hbm_bytes") or 0) if driver_seen else 0
        observed = {}
        if folder is not None:
            try:
                observed = read(folder / f"hbm-rank-{rank}.json")
            except FileNotFoundError:
                pass
            if observed.get("physical") != place["physical"] or observed.get("rank") != rank:
                observed = {}
        ranks.append(dict(rank=rank, physical=place["physical"], driver_bytes=driver,
                          reserved_bytes=observed.get("reserved_bytes", 0), allocated_bytes=observed.get("allocated_bytes", 0),
                          clean=bool(driver and not row.get("external_seen") and not row.get("max_queue_peers"))))
    peak = ceil(max(max(row["driver_bytes"], row["reserved_bytes"], row["allocated_bytes"]) for row in ranks) / MIB)
    if not peak and not shared_oom:
        return None
    trained = False
    if product:
        if work["kind"] == "held":
            trained = True
        else:
            done = [v for k, v in product.get("records", {}).items() if k.startswith("done-")]
            trained = len(done) == world and all(v.get("executed_train_tokens", 0) > 0 for v in done)
    qualified = bool(trained and receipt.get("state") == "completed" and work["chip_mode"] == "exclusive"
                     and (receipt.get("request") or {}).get("chip_mode") == "exclusive"
                     and all(row["clean"] and row["reserved_bytes"] > 0 for row in ranks))
    return dict(key=key, recipe=info["recipe"], hardware=hardware, task=claim.task, generation=claim.generation,
                stage=work.get("hbm_stage"), ranks=ranks, peak_mib=peak, qualified=qualified, shared_oom=shared_oom)


def save_allocator_peak(area, rank):
    """A rank is a fresh Python process. The final counter includes startup, resume, training and evaluation."""
    if os.environ.get("TIDE_R3_SITE") != "target-npu" or os.environ.get("RUNQ_DEVICE") != "npu:0":
        return
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.npu.is_initialized():
            return
        from .ledger import publish
        publish(area.parents[1] / f"hbm-rank-{rank}.json",
                dict(rank=rank, physical=int(os.environ["RUNQ_PHYSICAL_CHIP"]),
                     reserved_bytes=int(torch.npu.max_memory_reserved()), allocated_bytes=int(torch.npu.max_memory_allocated())),
                replace=True)
    except (AttributeError, RuntimeError, OSError, ValueError, KeyError) as err:
        print(f"rank {rank} HBM counter unavailable: {err}", file=sys.stderr, flush=True)
