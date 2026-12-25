"""Resolve existing archive references against local Bucketport personal profiles."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlsplit


def location(ref):
    """Alias keys are relative. An obs:// URI already includes the physical prefix."""
    alias, sep, key = str(ref).partition(":")
    if not sep:
        raise ValueError("expected PROFILE:/key or obs://bucket/key")
    if alias == "obs" and key.startswith("//"):
        uri = urlsplit(str(ref))
        if not uri.netloc or uri.query or uri.fragment:
            raise ValueError("expected an OBS object URI without a query or fragment")
        full_key = uri.path.removeprefix("/")
        profiles = json.loads(subprocess.check_output(["bucketport", "--json", "profile", "list"]))
        matches = []
        for name, profile in profiles.items():
            prefix = profile["prefix"]
            if (profile["bucket"] == uri.netloc and (not prefix or prefix.endswith("/"))
                    and full_key.startswith(prefix) and full_key != prefix):
                matches.append((name, full_key[len(prefix):]))
        if len(matches) != 1:
            raise ValueError("no unique Bucketport profile for this object, specify PROFILE:/key")
        alias, key = matches[0]
    else:
        key = key.removeprefix("/")
    if (not re.fullmatch(r"[\w][\w.-]*", alias) or alias in {"obs", "local", "system", "user-service"}
            or any(part in ("", ".", "..") for part in key.split("/"))
            or "\\" in key or any(ord(c) < 32 or ord(c) == 127 for c in key)):
        raise ValueError("invalid archive profile or relative key")
    return alias, key


def download(ref, target, expected=None, size=None):
    """Verify privately on the destination filesystem, then publish without overwriting."""
    alias, key = location(ref)
    if expected is not None and not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("invalid archive SHA-256")
    target = Path(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".archive-") as directory:
        tmp = Path(directory).absolute() / "data"
        subprocess.run(["bucketport", "--profile", alias, "--json", "cp", "obs:" + key, "local:" + str(tmp)],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True)
        if tmp.is_symlink() or not tmp.is_file() or (size is not None and tmp.stat().st_size != size):
            raise ValueError("invalid archive file or size")
        if expected is not None:
            digest = hashlib.sha256()
            with tmp.open("rb") as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError("archive object SHA-256 mismatch")
        os.link(tmp, target)
