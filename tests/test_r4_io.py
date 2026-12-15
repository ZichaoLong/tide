import json
import os
import shutil
import subprocess
import sys
import time

from scripts import tide_r4_io as io


def put(path, data, at=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    if at is not None:
        os.utime(path, (at, at))


def test_field_copy_reads_relocated_queue_and_filters_old_requests(tmp_path):
    root = tmp_path / "tide"
    state = tmp_path / "shared"
    now = time.time()
    put(root / "locations.json", dict(state="../shared", attempts="../checkpoints"))
    put(state / "view/batch.json", dict(id="r4"))
    put(state / "view/tasks" / (io.digest("task") + ".json"),
        dict(task="task", generation=3, owner="node", state="running"))
    authority = state / "authority"
    put(authority / "display.json", dict(node=dict(at=now, lease=120)))
    put(authority / "status.json", dict(at=now, revision=4, io_slots=4))
    for i, name in enumerate(("queued", "held", "uploaded", "answered", "old")):
        request = dict(task="task", generation=2 if name == "old" else 3, owner="node", rank=i, step=4)
        put(authority / f"io/pending/{name}.json", request, now - 60)
    for folder, name in [("permits", "held"), ("permits", "uploaded"), ("uploaded", "uploaded"),
                         ("answers", "answered")]:
        put(authority / f"io/{folder}/{name}.json", {}, now - 20)
    put(authority / "io/pending/broken.json", {})
    tool = root / "tide-io.py"
    shutil.copyfile(io.__file__, tool)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    text = subprocess.check_output([sys.executable, "-I", tool, "--live"], cwd=tmp_path, text=True)
    assert "许可 2/4（其中已上传 1）" in text
    assert "上传后未见答复最长约" in text and "读不到 1" in text
    assert "等许可 1 rank / 1 项" in text and "代次不符 1" in text
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}


def test_direct_times_ignore_parent_and_old_generation(tmp_path):
    row = dict(task="train", generation=4, state="accepted", at=100)
    area = tmp_path / "4"
    ranks = [dict(rank=i, eval_seconds=2, train_work=dict(checkpoint_seconds=4 + 2*i,
                  successful_checkpoint_calls=2, checkpoint_blob_bytes=1024)) for i in range(2)]
    result = dict(schema="tide.r4.training.v1", checkpoint=dict(generation=4), steps=1000,
                  resources=dict(world=2, train_seconds=1050, ranks=ranks))
    put(area / "result-r0.json", result)
    put(area / "metrics/final-r0.json", dict(rank=0, scope="global", steps=20, last_step=1000, seconds=50))
    assert io.finished(area, row) == dict(train=100, evaluation=4, save=10, calls=4, groups=2, blob_bytes=2048)
    put(area / "metrics/final-r0.json", dict(rank=0, steps=0, last_step=0, seconds=0))
    assert io.finished(area, row) is None


def test_running_window_stays_within_generation_and_ignores_partial_save(tmp_path):
    row = dict(task="train", generation=2, variant="pair", state="running")
    group = dict(generation=2, step=768, world=2, ranks=[{}, {}], variant="pair")
    put(tmp_path / "checkpoints/768/complete.json", group, 1000)
    put(tmp_path / "checkpoints/1024/rank-0.json", {}, 1099)
    for step, duration, stamp in [(512, 70, 800), (768, 160, 990), (1024, 250, 1090)]:
        put(tmp_path / f"metrics/{step}-r0.json",
            dict(rank=0, scope="global", steps=step-256, last_step=step, seconds=duration), stamp)
    assert io.rolling(tmp_path, row, 900, 1100) == dict(train=180, save=20, elapsed=10)
    assert io.rolling(tmp_path, row, 1010, 1100) is None
    data = dict(generation=2, step=768, phases=dict(local_wait=0, write=2, publish=1, sync=.25, handover=0))
    for rank in (0, 1):
        put(tmp_path / f"metrics/io-r{rank}.json", dict(data, rank=rank, seconds=4+rank))
    measured = io.rolling(tmp_path, row, 900, 1100)
    assert measured == dict(train=180, save=9, elapsed=5, calls=2, local_wait=0, write=4, publish=2,
                            sync=.5, handover=0)
    put(tmp_path / "metrics/io-r1.json", dict(data, rank=1, step=1024, seconds=15))
    assert io.rolling(tmp_path, row, 900, 1100) == dict(train=180, save=20, elapsed=10)


def test_full_report_filters_by_acceptance_and_separates_probes(tmp_path):
    root = tmp_path / "tide"
    state = root / "state"
    now = time.time()
    put(state / "view/batch.json", dict(id="r4"))
    put(root / "locations.json", dict(attempts="../records"))
    for task, age, duration in [("train", 60, 85), ("old", 3600, 1), ("probe-x", 60, 5), ("restore-x", 60, 5)]:
        key = io.digest(task)
        put(state / f"view/tasks/{key}.json", dict(task=task, generation=3, state="accepted", at=now-age))
        area = tmp_path / "records" / key / "3"
        work = dict(checkpoint_seconds=10, successful_checkpoint_calls=2, checkpoint_blob_bytes=2**21)
        ranks = [dict(rank=0, eval_seconds=5, train_work=work)]
        put(area / "result-r0.json", dict(schema="tide.r4.training.v1", checkpoint=dict(generation=3),
                                         steps=42, resources=dict(world=1, ranks=ranks)))
        put(area / "metrics/final-r0.json", dict(rank=0, scope="global", steps=2, last_step=42, seconds=duration))
    text = subprocess.check_output([sys.executable, "-I", io.__file__, "--root", root, "--minutes", "10"], text=True)
    assert "训练已接受 1 项  本代训练 85.0%  评估 5.0%  保存 10.0%" in text
    assert "首测/恢复已接受 2 项  本代训练 25.0%  评估 25.0%  保存 50.0%" in text
    assert "每 rank 每次平均 5.00s  保存 2 组，平均 1.0 MiB/组" in text
