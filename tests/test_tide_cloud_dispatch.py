"""Transport retries must not double-spend the evaluation budget or reassign an attempt."""

import base64
import hashlib
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_cloud_node import hydrate
from tide_portable import Frozen, sha, write


def test_node_hydrates_a_sha_bound_original_parent_and_distinct_signal_endpoint(
    tmp_path, monkeypatch
):
    import tide_cloud_node

    root = tmp_path / "payload"
    monkeypatch.setattr(tide_cloud_node, "ROOT", root)
    base = root / "bases/source"
    write(
        base / "base.json",
        {"identity": "source", "files": {}, "paths": {}, "roots": {}},
    )
    area = tmp_path / "shared/attempts/one"
    obs = tmp_path / "obs"
    objects = obs / "inputs/objects"
    objects.mkdir(parents=True)
    source = b'{"id":"task"}\n'
    parent, endpoint = b"phase-start", b"stopped-state"
    digest = lambda b: hashlib.sha256(b).hexdigest()
    for raw in (parent, endpoint):
        (objects / digest(raw)).write_bytes(raw)
    d = {
        "task": "task",
        "source": "source",
        "original_path": "/previous/task.json",
        "task_bytes": base64.b64encode(source).decode(),
        "fingerprint": digest(source),
        "references": {
            "/previous/parent.pt": {
                "name": "evidence/parent.pt",
                "sha256": digest(parent),
                "size": len(parent),
            }
        },
        "resume": {"sha256": digest(endpoint), "size": len(endpoint)},
    }
    packed = hydrate(area, obs, d)
    frozen = Frozen(packed)
    assert frozen.request("task", d["fingerprint"])[0]["id"] == "task"
    assert sha(frozen.path("/previous/parent.pt")) == digest(parent)
    assert sha(packed / "runtime-endpoint.pt") == digest(endpoint)
    assert hydrate(area, obs, d) == packed
