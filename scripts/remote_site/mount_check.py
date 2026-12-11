"""Bounded two-client qualification of the mounted coordinator protocol, without an accelerator."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

sys.path.append(str(Path(__file__).resolve().parent / "runq"))

from runqlib.container import read_json
from runqlib.shared_io import atomic_json, ensure_directory
from runqlib.work_ledger import Journal, recovery_checkpoint
from runqlib.work_checkpoint_mail import save, service as checkpoint_service

TASK = "shared-volume-check"


def payload(nonce):
    return ("mount-check-" + nonce).encode()


def child(directory, participant, nonce):
    journal = Journal(directory)
    claim = journal.get(TASK)
    if claim["owner"] != participant or claim["generation"] != 1:
        raise ValueError("unexpected test owner")
    area = journal.attempt(claim)
    source = area / "input"
    ensure_directory(source.parent)
    source.write_bytes(payload(nonce))
    save(journal, claim, 0, 1, 1, source, pin=False, yield_back=False)
    partial = area / "checkpoints/2"
    ensure_directory(partial)
    (partial / "unfinished").write_bytes(b"partial")
    # Simulate hard loss of just the first payload, after one committed and one partial save.
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


def participate(state, round_name, wait):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", round_name):
        raise ValueError("round 需用 1–64 位字母数字、横线或下划线")
    if not (state / "authority/host.json").is_file():
        raise ValueError("先在自管挂载机启动 coordinator")
    root = state / "authority/checks" / round_name
    if (root / "pair.json").exists() or (root / "result.json").exists() or any((root / "left").glob("*.json")):
        raise ValueError("此轮已有两名参与者，请使用新 round")
    me, nonce = uuid.uuid4().hex, uuid.uuid4().hex
    begin = time.monotonic()
    deadline = begin + wait
    rec = dict(id=me, nonce=nonce, boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    atomic_json(root / "peers" / (me + ".json"), rec)
    wake = state / "authority/check-inbox" / (me + ".json")
    atomic_json(wake, dict(round=round_name, wait=wait))
    echo, saved, restored = False, False, False
    try:
        while time.monotonic() < deadline:
            result = read_json(root / "result.json")
            pair = read_json(root / "pair.json")
            if pair and me not in pair:
                raise ValueError("此轮已有其他参与者，请使用新 round")
            if result and result.get("error"):
                raise ValueError(result["error"])
            if result and pair:
                return dict(result, round=round_name, seconds=round(time.monotonic() - begin, 1))
            if not pair:
                time.sleep(.2)
                continue
            other = pair[1] if me == pair[0] else pair[0]
            peer = read_json(root / "peers" / (other + ".json"))
            if peer and not echo:
                atomic_json(root / "echo" / (me + ".json"), dict(peer=other, nonce=peer["nonce"]))
                echo = True
            if (root / "ledger/workload.json").exists():
                j = Journal(root / "ledger")
                claim = j.get(TASK)
                if claim["generation"] == 1 and claim["state"] == "running" and me == pair[0] and not saved:
                    cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), str(j.path), me, nonce]
                    result = subprocess.run(cmd, timeout=max(.1, deadline - time.monotonic()), check=False)
                    if result.returncode != -9:
                        raise ValueError(f"probe payload rc={result.returncode}")
                    atomic_json(root / "lost.json", dict(owner=me, rc=result.returncode))
                    saved = True
                if claim["generation"] == 2 and claim["state"] == "running" and not restored:
                    if me == pair[1]:
                        manifest = j.path / claim["checkpoint"]["manifest"]
                        group = read_json(manifest)
                        if not group:
                            time.sleep(.2)
                            continue
                        body = manifest.parent / group["ranks"][0]["sha256"]
                        if not body.exists():
                            time.sleep(.2)
                            continue
                        if group["step"] != 1 or body.read_bytes() != payload(peer["nonce"]):
                            raise ValueError("probe restored a different checkpoint")
                        atomic_json(root / "restored.json", dict(owner=me, sha=hashlib.sha256(body.read_bytes()).hexdigest()))
                    else:
                        atomic_json(root / "late.json", dict(owner=me, generation=1))
                    restored = True
            time.sleep(.2)
        raise ValueError(f"WAIT round={round_name} peer={bool(echo)} saved={saved} restored={restored} 请用新 round")
    finally:
        wake.unlink(missing_ok=True)
        atomic_json(root / "left" / (me + ".json"), dict(id=me))


def advance(root, cache):
    peers = {p.stem: read_json(p) for p in (root / "peers").glob("*.json")}
    pair = read_json(root / "pair.json")
    if not pair:
        live = sorted(k for k in peers if not (root / "left" / (k + ".json")).exists())
        if len(live) < 2:
            return
        pair = live[:2]
        atomic_json(root / "pair.json", pair)
    if any((root / "left" / (k + ".json")).exists() for k in pair):
        raise ValueError("participant exited before both directions completed")
    if not all(peers.get(k) for k in pair):
        return
    for a, b in ((pair[0], pair[1]), (pair[1], pair[0])):
        if read_json(root / "echo" / (a + ".json")) != dict(peer=b, nonce=peers[b]["nonce"]):
            return
    if root not in cache:
        raw = dict(schema="runq.workload.v1", id=TASK, tasks=[dict(id=TASK, restart="checkpoint",
                   variants=[dict(id="cpu", backend="cpu", threads=1, ram_mib=1, argv=["true"])])])
        cache[root] = Journal(root / "ledger", raw)
    j = cache[root]
    checkpoint_service(j)
    head = j.get(TASK)
    if head["state"] == "pending":
        owner = pair[min(head["generation"], 1)]
        choice = dict(variant="cpu", start_fence=True, parts=[dict(node=owner, slots=[], labels={})])
        if j.claim(head, owner, choice) is None:
            raise ValueError("probe grant failed")
        if j.claim(head, pair[1], choice) is not None:
            raise ValueError("two grants for the same revision")
    elif head["state"] == "claimed":
        j.start_group(head)
    elif head["generation"] == 1 and read_json(root / "lost.json") == dict(owner=pair[0], rc=-9):
        cp = recovery_checkpoint(j, head, yielded=False, content=False)
        if not cp or cp["step"] != 1:
            raise ValueError("missing committed checkpoint after hard stop")
        j.transition(head, "pending", checkpoint=cp, reason="lost_participant")
    elif head["generation"] == 2 and read_json(root / "restored.json") and read_json(root / "late.json"):
        first = read_json(j.file(TASK, 2))
        if not first or first["generation"] != 1 or j.transition(first, "accepted"):
            raise ValueError("stale completion passed the generation fence")
        if head["state"] == "running":
            j.transition(head, "accepted")
        if j.get(TASK)["state"] == "accepted":
            different = len({peers[k]["boot"] for k in pair}) == 2
            atomic_json(root / "result.json", dict(status="PASS" if different else "SAME_HOST",
                        hosts="different" if different else "same", grant="unique", hard_stop=9,
                        recovered_step=1, incomplete_ignored=True, stale="rejected", accepted_generation=2))


def service(state, cache):
    inbox = state / "authority/check-inbox"
    rounds = {}
    for path in inbox.glob("*.json"):
        req = read_json(path)
        if req and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", req.get("round", "")):
            rounds.setdefault(state / "authority/checks" / req["round"], []).append((path, req["wait"]))
    for root, signals in rounds.items():
        result = root / "result.json"
        if not result.exists():
            try:
                clock = read_json(root / "deadline.json")
                if not clock:
                    clock = dict(until=time.time() + max(seconds for _, seconds in signals))
                    atomic_json(root / "deadline.json", clock)
                if time.time() > clock["until"]:
                    raise ValueError("WAIT 两个宿主未在本轮时限内完成，请使用新 round")
                advance(root, cache)
            except (KeyError, OSError, ValueError) as error:
                atomic_json(result, dict(error=f"check-share {error}"))
        if result.exists():
            for path, _ in signals:
                path.unlink(missing_ok=True)
    for root in list(cache):
        if root not in rounds or (root / "result.json").exists():
            del cache[root]


if __name__ == "__main__":
    child(Path(sys.argv[1]), *sys.argv[2:])
