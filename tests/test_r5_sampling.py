"""Cross-document sampling, independently of any accelerator or remote job."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from pilotlab.r4_campaign import MI, following, initial_tasks, task
from pilotlab.r4_train_data import Corpus
from pilotlab.r5_campaign import validate_facts
from pilotlab import r5_sampling as sampling
from scripts import r5_return, r5_report
from scripts.remote_site import r5_groups, research_groups


PLAN = json.loads((Path(__file__).resolve().parents[1] / "docs/evidence/r5/research.json").read_bytes())
SPEC = PLAN["design"]["sampling"]
TASKS = {d["id"]: d for d in initial_tasks(PLAN)}


def test_complete_frozen_design():
    assert SPEC["arms"] == sampling.ARMS and SPEC["block"] == MI
    assert SPEC["seeds"] == [5041, 5042]
    arms = defaultdict(dict)
    large = {}
    for d in TASKS.values():
        m = d["metadata"]["r4"]
        c = m["case"]
        if m["stage"] != "batch96":
            assert "sampling_arm" not in c
            continue
        key = c["model_id"], c["seed"]
        if c["update_tokens"] == 8192:
            assert "sampling_arm" not in c
            large[key] = d
            continue
        arm = c["sampling_arm"]
        assert c["training_stream"] == sampling.ARMS[arm]
        assert c["target_tokens"] == 96 * MI and c["sequence_length"] == 128
        assert c["update_tokens"] == 2048 and c["data_seed"] == 62001 and c["lr"] == 0.0003
        assert d["priority"] == (37 if c["seed"] == 5041 else 36) and len(d["after"]) == 1
        eq = d["metadata"]["result_equals"]
        assert eq["resources.training_stream"] == c["training_stream"]
        assert eq["optimizer_steps"] == 49152
        for field, value in SPEC["expected"][arm].items():
            assert eq["work.document_batches." + field] == value
        arms[key][arm] = d
    assert set(arms) == set(large) == {(m, s) for m in PLAN["design"]["crossover"] for s in SPEC["seeds"]}
    for key, group in arms.items():
        assert set(group) == set(sampling.ARMS)
        recipes = []
        for d in group.values():
            assert d["after"] == large[key]["after"]
            c = d["metadata"]["r4"]["case"]
            recipes.append({k: v for k, v in c.items() if k not in ("id", "sampling_arm", "training_stream")})
            child = following(PLAN, d, "extend192")
            assert child["metadata"]["r4"]["case"]["training_stream"] == c["training_stream"]
        assert recipes[0] == recipes[1] == recipes[2]
        with pytest.raises(ValueError, match="change sampling"):
            following(PLAN, group["mix1"], "extend192", sampling_arm="mix4")
        with pytest.raises(ValueError, match="invalid sampling"):
            task(PLAN, "batch96", key[0], update=8192, sampling_arm="mix1")
    assert len({v["order_sha256"] for v in SPEC["expected"].values()}) == 3
    for v in SPEC["expected"].values():
        assert (v["tokens"], v["rows"], v["updates"]) == (96 * MI, 872933, 49152)
    docs = {k: v["documents"] / v["updates"] for k, v in SPEC["expected"].items()}
    assert docs["mix1"] > 16 > docs["mix4"] > 7 > docs["sequential"]


def test_window_multiset_context_mask_and_random_seek(tmp_path, monkeypatch):
    sizes = np.array([3, 21, 43, 35, 13, 65, 26, 19, 17, 7, 18])
    ends = sizes.cumsum()
    np.save(tmp_path / "docs.npy", np.column_stack([ends - sizes, ends]))
    np.arange(ends[-1], dtype="<u2").tofile(tmp_path / "tokens.bin")
    split = dict(
        documents="docs.npy",
        tokens="tokens.bin",
        document_count=len(ends),
        token_count=int(ends[-1]),
        effective_tokens=int(ends[-1] - len(ends)),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                dataset_id="tiny",
                vocab_size=512,
                token_dtype="<u2",
                splits=dict(train=split, selection=split),
            )
        )
    )
    corpus = Corpus(tmp_path)
    monkeypatch.setattr(sampling, "BLOCK", 128)
    seed, width, update = 84, 4, 16
    expected = sampling.audit(corpus, seed, width, update, 256)
    base = corpus.stream("train", seed, width)
    for arm in ("mix1", "mix4"):
        order = sampling.ARMS[arm]
        stream = sampling.InterleavedStream(base, update, order)
        observed = {}
        for start in [0, 128]:
            before, after = [], []
            for i in range(start, start + 128, update):
                original = list(base.windows(i, update))
                rows = list(stream.windows(i, update))
                restarted = sampling.InterleavedStream(corpus.stream("train", seed, width), update, order)
                assert rows == list(restarted.windows(i, update))
                assert len(rows) == len(original)
                for a, b in zip(original, rows):
                    if a.first or a.stop != width:
                        assert a == b
                before.extend(original)
                after.extend(rows)
                sampling.observe(observed, rows)
            assert Counter(before) == Counter(after) and before != after
        assert expected[arm] == observed
        with pytest.raises(ValueError):
            stream.windows(13, update)
        with pytest.raises(ValueError):
            stream.windows(0, update // 2)
        with pytest.raises(ValueError):
            sampling.InterleavedStream(corpus.stream("selection", seed, width), update, order)
    with pytest.raises(ValueError, match="block"):
        sampling.audit(corpus, seed, width, update, 240)


def test_sampling_group_is_separate_and_strict():
    groups = r5_groups.with_sampling({}, (d["metadata"]["r4"]["case"] for d in TASKS.values()))
    counts = research_groups.summarize(TASKS, {}, {}, groups)
    assert counts["*/batch96"]["total"] == 32 and counts["mix/*"]["total"] == 24
    assert sum(counts[g + "/*"]["total"] for g in "ABCDEFGH") == 552
    assert all(counts["mix/" + k]["total"] == 8 for k in sampling.ARMS)
    with pytest.raises(ValueError):
        r5_groups.validate_sets({"mix": None})
    members = {}
    for k, d in TASKS.items():
        m = d["metadata"]["r4"]
        members[k] = dict(
            group=m["cohort"], case=m["case"], stage=m["stage"], control="active", state="pending"
        )
    packet = dict(batch=PLAN["batch"], members=members, worksets=groups, decisions={})
    ids = r5_groups.members_for(packet, "mix")
    assert len(ids) == 24
    with pytest.raises(ValueError, match="24 项"):
        r5_return.gate(packet, "mix", "batch96")
    for k in ids:
        members[k]["state"] = "accepted"
    r5_return.gate(packet, "mix", "batch96")
    members[next(iter(ids))]["control"] = "withdrawn"
    with pytest.raises(ValueError, match="撤项"):
        r5_return.gate(packet, "mix", "batch96")


def test_report_pairs_on_accepted_same_seed_and_same_evaluation():
    packet = dict(tasks={}, members={})
    keys = {}
    for k, d in TASKS.items():
        m = d["metadata"]["r4"]
        c = m["case"]
        if m["stage"] != "batch96":
            continue
        arm = c.get("sampling_arm")
        keys[c["model_id"], c["seed"], arm] = k
        packet["members"][k] = dict(case=c, stage="batch96", control="active", state="accepted")
        nll = {"sequential": 4, "mix1": 3.5, "mix4": 4.25, None: 1}[arm]
        point = dict(
            at=96 * MI, step=49152, tokens=16384, nll=nll + 0.125, split="selection", coverage="short"
        )
        packet["tasks"][k] = dict(
            work=dict(document_batches=SPEC["expected"].get(arm), quality_curve=[point]),
            usage=dict(training_stream=c.get("training_stream")),
            tokens=96 * MI,
            optimizer_steps=49152,
            evaluation=dict(nll=nll, tokens=131072, split="selection", coverage_sha256="long"),
        )
    rows = r5_report.sampling_pairs(PLAN, packet)
    assert len(rows) == 32 and {row["delta"] for row in rows} == {-0.5, 0.25}
    assert {(r["measurement"], r["selection_targets"]) for r in rows} == {
        ("curve", 16384),
        ("endpoint", 131072),
    }
    model = PLAN["design"]["crossover"][0]
    seq = keys[model, 5041, "sequential"]
    packet["members"][seq]["control"] = "withdrawn"
    assert len(r5_report.sampling_pairs(PLAN, packet)) == 28
    packet["tasks"].pop(seq)
    assert len(r5_report.sampling_pairs(PLAN, packet)) == 28
    key = keys[model, 5042, "mix4"]
    packet["tasks"][key]["evaluation"]["coverage_sha256"] = "wrong"
    with pytest.raises(ValueError, match="coverage"):
        r5_report.sampling_pairs(PLAN, packet)
    packet["tasks"][key]["usage"]["training_stream"] = "wrong"
    with pytest.raises(ValueError, match="recipe"):
        r5_report.sampling_pairs(PLAN, packet)


def test_bad_training_order_rejected():
    m = next(
        d["metadata"]["r4"]
        for d in TASKS.values()
        if d["metadata"]["r4"]["case"].get("sampling_arm") == "mix1"
    )
    k = m["case"]["id"]
    stats = deepcopy(SPEC["expected"]["mix1"])
    stats["order_sha256"] = SPEC["expected"]["mix4"]["order_sha256"]
    fields = dict(
        evaluation={},
        activity={},
        resources=dict(training_stream=sampling.ARMS["mix1"]),
        optimizer_steps=49152,
        work=dict(document_batches=stats),
    )
    snap = dict(members={k: dict(contract=dict(r4=m))}, tasks={k: dict(fields=fields)})
    with pytest.raises(ValueError, match="sampling order"):
        validate_facts(PLAN, snap)
