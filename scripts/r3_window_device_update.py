"""Freeze the reviewed 910B1 runq adapter with the exact field controller it updates."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from r3_efs.assets import read, sha


HERE = Path(__file__).resolve().parent
BASE = "c9456142f2f50e47eeccc690d1ebb91cf1e675abf2b7987ea7234e22a8b476db"
MODULE = "tools/runq/runqlib/cloud_devices.py"
ADAPTER = HERE / "vendor/runq-910b1/cloud_devices.py"
PIN = {
    "upstream": "ZichaoLong/runq",
    "commit": "b9fc0e83a795f5d855e2f5596420cec9d71c6b25",
    "path": "runqlib/cloud_devices.py",
    "before_sha256": "f268a801757e38552991e9bef560d2fcb1d8b6e8e801adcbc1c5f80900f5bd97",
    "sha256": "be9758fa605a7df99d9bca4590617b042e44c5cca4807b2de036a9e4176dc136",
}


def adapter(catalog):
    if catalog["files"][MODULE]["sha256"] != PIN["before_sha256"] or sha(ADAPTER) != PIN["sha256"]:
        raise ValueError("the frozen runq or the reviewed device adapter differs from its pin")
    return ADAPTER


def build_device_update(release, output):
    if sha(release / "release.json") != BASE:
        raise ValueError("this device update requires the c9456142f2f5 field release")
    catalog = read(release / "release.json")
    files = {}
    for name, rec in catalog["files"].items():
        if name.startswith("tools/runq/"):
            path = release / name
            if sha(path) != rec["sha256"]:
                raise ValueError("changed frozen tool: " + name)
            files[name] = path.read_bytes()
    files[MODULE] = adapter(catalog).read_bytes()
    files["controller.py"] = (HERE / "tide_efs.py").read_bytes()
    for name in ("node", "execution", "dispatch"):
        key = f"r3_efs/{name}.py"
        files[key] = (HERE / key).read_bytes()
    files["__main__.py"] = (HERE / "r3_window_device_entry.py").read_bytes()
    receipt = dict(schema="tide-r3-device-runtime/v1", release=BASE,
                   base_runq=catalog["runq"]["commit"], adapter=PIN,
                   files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    files["runtime.json"] = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        archive = Path(temp) / "runtime.pyz"
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, data in sorted(files.items()):
                # Shared copies made from the same source have stable bytes and filenames.
                entry = zipfile.ZipInfo(name)
                entry.external_attr = 0o600 << 16
                bundle.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        digest = sha(archive)
        dest = output / f"tide-r3-910b1-{digest[:12]}.pyz"
        try:
            os.link(archive, dest)
        except FileExistsError:
            if sha(dest) != digest:
                raise ValueError("existing device update differs: " + str(dest))
        return dict(file=str(dest), bytes=dest.stat().st_size, sha256=digest, release=BASE)
