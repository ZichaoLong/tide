"""A bounded cross-client visibility and exclusive-publication check on the mounted volumes."""

import errno
import os
import re
import socket
import time
from pathlib import Path

from .assets import read
from .ledger import publish


def probe(paths, token, peer, timeout):
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,80}", token)
            or not peer or peer[1] < 2 or timeout <= 0):
        raise ValueError("use a new probe name, --peer I/N (N >= 2), and a positive --timeout")
    index, count = peer
    end = time.monotonic() + timeout
    folders = {role: path / ".tide-share-probe" / token for role, path in paths.items()}
    state = folders["state"]
    state.mkdir(parents=True, exist_ok=True)
    (state / f"peer-{index}").mkdir()  # Each peer number is single-use for this probe.
    identity = dict(peer=index, peers=count, host=socket.gethostname(),
                    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    def wait(files):
        while not all(path.is_file() for path in files):
            if time.monotonic() >= end:
                raise TimeoutError("peer visibility timeout: " + ", ".join(str(p) for p in files if not p.is_file()))
            time.sleep(.15)
    for role, folder in folders.items():
        publish(folder / f"ready-{index}.json", dict(role=role, **identity), replace=True)
    peers = range(1, count + 1)
    wait([folder / f"ready-{i}.json" for folder in folders.values() for i in peers])
    votes = {}
    for role, folder in folders.items():
        for i in peers:
            ready = read(folder / f"ready-{i}.json")
            if (ready["role"], ready["peer"], ready["peers"]) != (role, i, count):
                raise ValueError("mixed probe or storage roots: " + str(folder))
        try:
            votes[role] = publish(folder / "winner.json", identity)
        except OSError as error:
            if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            votes[role] = None
    gate = state / "ownership-gate"
    try:
        gate.symlink_to(f"ready-{index}.json")
        votes["ownership"] = True
    except FileExistsError:
        votes["ownership"] = False
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        votes["ownership"] = None
    publish(state / f"vote-{index}.json", votes, replace=True)
    wait([state / f"vote-{i}.json" for i in peers])
    unsupported = []
    for role, folder in folders.items():
        observed = {i:read(state / f"vote-{i}.json")[role] for i in peers}
        if all(v is None for v in observed.values()):
            unsupported.append(role)
            continue
        winners = [i for i, v in observed.items() if v is True]
        wait([folder / "winner.json"])
        if any(v is None for v in observed.values()) or winners != [read(folder / "winner.json")["peer"]]:
            raise ValueError("inconsistent exclusive publication on " + role)
    claims = {i: read(state / f"vote-{i}.json")["ownership"] for i in peers}
    if all(v is None for v in claims.values()):
        raise ValueError("the shared state volume does not support ownership symlinks")
    wait([gate])
    winner = [i for i, v in claims.items() if v is True]
    if len(winner) != 1 or None in claims.values() or os.readlink(gate) != f"ready-{winner[0]}.json":
        raise ValueError("ownership gate returned inconsistent winners")
    return dict(result="fixed_shards_only" if unsupported else "dynamic_claims_supported",ownership_gate="verified",
                without_hardlinks=unsupported, peers=[read(state / f"ready-{i}.json") for i in peers],
                probe_directories={k:str(v) for k,v in folders.items()})
