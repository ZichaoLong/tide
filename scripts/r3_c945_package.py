"""Build a reproducible single-file cumulative update from the original c945 release."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import textwrap
import zipfile

from r3_efs.assets import sha
from r3_window_device_update import build_device_update
from r3_window_split import runtime_bundle


HERE = Path(__file__).resolve().parent
TEMPLATE = '''#!/usr/bin/env python3
"""R3 c945 cumulative update. Run with --root EFS_DIRECTORY or --guide."""
import base64
import errno
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import zipfile

SELF_SHA256 = "@STAMP@"
PAYLOAD = b"""
@PAYLOAD@
"""

def main():
    sys.dont_write_bytecode = True
    source = Path(__file__)
    body = source.read_bytes()
    tag = b'\\nSELF_SHA256 = "' + SELF_SHA256.encode() + b'"\\n'
    original = body.replace(tag, tag.replace(SELF_SHA256.encode(), b"0" * 64), 1)
    if hashlib.sha256(original).hexdigest() != SELF_SHA256:
        raise ValueError("安装包 SHA-256 不符，请重新下载 " + source.name)
    contents = base64.b64decode(b"".join(PAYLOAD.split()), validate=True)
    with tempfile.TemporaryDirectory(prefix="tide-c945-install-") as work:
        with zipfile.ZipFile(io.BytesIO(contents)) as archive:
            archive.extractall(work)
        sys.path.insert(0, work)
        from r3_c945_install import main as install_main
        install_main(Path(work), source.name)

if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as exc:
        access = f" (uid={os.geteuid()} gid={os.getegid()})" if getattr(exc, "errno", None) == errno.EACCES else ""
        sys.exit(f"R3 {type(exc).__name__} · {exc}{access}")
'''


def installer_bytes(bundle, *, sources=None):
    files = {name: (HERE / name).read_bytes() for name in
             ("r3_c945_install.py", "r3_c945_job.py", "r3_field_bootstrap.py")}
    files.update(sources or {})
    files["runtime.bundle"] = bundle
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, body in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name), body, compress_type=zipfile.ZIP_DEFLATED)
    encoded = "\n".join(textwrap.wrap(base64.b64encode(stream.getvalue()).decode("ascii"), width=100))
    template = TEMPLATE.replace("@PAYLOAD@", encoded)
    checksum = hashlib.sha256(template.replace("@STAMP@", "0" * 64).encode()).hexdigest()
    return template.replace("@STAMP@", checksum).encode()


def build(root, destination, revision, runq_manifest=None):
    if revision < 1:
        raise ValueError("累计修订号从 001 开始")
    filename = f"tide-r3-c945-update-{revision:03d}.py"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        folder = Path(tmp)
        program = build_device_update(root / "releases/r3-efs-v6", folder, revision=revision, runq_manifest=runq_manifest)
        bundle, _ = runtime_bundle(Path(program["file"]))
        file = folder / filename
        file.write_bytes(installer_bytes(bundle))
        checksum = sha(file)
        published = HERE.parent / f"docs/evidence/r3-c945-update-{revision:03d}.json"
        if published.exists() and json.loads(published.read_bytes())["sha256"] != checksum:
            raise ValueError("本修订已绑定其他字节，请使用下一个修订号")
        side = folder / (filename + ".sha256")
        side.write_text(f"{checksum}  {filename}\n")
        for source in (file, side):
            output = destination / source.name
            try:
                os.link(source, output)
            except FileExistsError:
                if sha(source) != sha(output):
                    raise ValueError("已有其他内容的交付文件 " + str(output))
        return dict(file=str(destination / filename), bytes=file.stat().st_size, sha256=checksum,
                    release=program["release"], revision=f"{revision:03d}")
