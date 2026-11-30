"""Submit a finite batch into one already allocated runq, or deliver a native OBS batch."""

import base64
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import zlib

import tide_cloud_blobs as blobs
import tide_cloud_relay as relay


def reply(status, reason):
    return {"status": status, "reason": reason}


def identity(node, claim, transport):
    relay.check_identity(claim)
    relay.require(claim["job"] == node["name"] and claim["transport"] == transport, "frozen job or transport differs")
    return {k: claim[k] for k in ("attempt", "job", "task", "fingerprint", "digest", "transport")}


def ticket(claim, job_id):
    return {**claim, "job_id": job_id, "schema": "tide-cloud-route/v1"}


def wire(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def cache_envelope(native, claim, body):
    target = relay.member(native, "envelopes/" + claim["attempt"] + ".json")
    target.parent.mkdir(mode=0o700, exist_ok=True)
    info = target.parent.stat()
    relay.require(info.st_uid == os.getuid() and not info.st_mode & 0o022, "untrusted SFS descriptor directory")
    if target.is_file():
        relay.require(target.read_bytes() == body, "SFS descriptor conflicts with existing attempt")
        return target
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
            os.chmod(temp, 0o400)
            try:
                os.link(temp, target)
            except FileExistsError:
                relay.require(target.read_bytes() == body, "concurrent SFS descriptor differs")
        finally:
            temp.unlink(missing_ok=True)
    return target


def resource_args(d):
    relay.require(d["backend"] in {"cpu", "npu"} and all(type(d[k]) is int and d[k] > 0 for k in ("threads", "ram_mib"))
                  and type(d["priority"]) is int, "invalid task resources")
    relay.require(d.get("estimated_seconds") is None or
                  type(d["estimated_seconds"]) is int and d["estimated_seconds"] > 0, "invalid runtime estimate")
    args = ["--worker", 0, "--key", d["attempt"], "--backend", d["backend"], "--threads", d["threads"],
            "--ram-mib", d["ram_mib"], "--priority", d["priority"]]
    if d.get("estimated_seconds"):
        args.extend(["--estimated-seconds", d["estimated_seconds"]])
    if "cpu_thread_policy" in d:
        h = d["cpu_thread_policy"]
        relay.require(d["backend"] == "cpu" and d["threads"] == 4 and isinstance(h, str) and len(h)==64 and
                      all(c in "0123456789abcdef" for c in h), "invalid CPU thread policy binding")
        for value in ("OMP_NUM_THREADS=4","MKL_NUM_THREADS=4","OPENBLAS_NUM_THREADS=1","TORCH_DEVICE_BACKEND_AUTOLOAD=0"):
            args.extend(["--env",value])
    if d["backend"] == "npu":
        relay.require(type(d["hbm_mib"]) is int and d["hbm_mib"] > 0 and type(d["reserve_chip"]) is bool,
                      "invalid NPU resources")
        args.extend(["--hbm-mib", d["hbm_mib"]])
        if d["reserve_chip"]:
            args.append("--reserve-chip")
    return list(map(str, args))


def verified_queue(node, work, obs, shared, mount_check=os.path.ismount):
    native, release = relay.allocation_paths(node["name"], work, obs, shared, mount_check)
    expected = relay.read(relay.member(work, "job.json"))["runq"]
    installed = relay.read(relay.member(work, "tools/runq/.maflow-release.json"))
    relay.require(installed == {k: expected[k] for k in ("commit", "bytes", "sha256")} and
                  expected["sha256"] == release["runq_sha256"] == os.environ["MAFLOW_RUNQ_SHA256"]
                  and release["runq_commit"] == os.environ["MAFLOW_RUNQ_COMMIT"], "unexpected frozen runq")
    root = relay.member(work, "payload")
    relay.require(relay.digest(relay.member(root, "tide_cloud_node.py")) == release["files"]["tide_cloud_node.py"],
                  "frozen worker file differs")
    exe = relay.member(work, "bin/runq")
    relay.require(Path(os.environ["MAFLOW_RUNQ"]) == exe and exe.is_file(), "missing verified runq executable")
    wrapper = exe.read_text().splitlines()
    relay.require(len(wrapper) == 2 and wrapper[0] == "#!/bin/sh", "unrecognized frozen runq wrapper")
    parts = shlex.split(wrapper[1])
    relay.require(len(parts) == 6 and parts[0] == "exec"
                  and parts[2:] == ["-I", "-B", str(relay.member(work, "tools/runq/launcher.py")), "$@"]
                  and Path(parts[1]).is_absolute() and os.access(parts[1], os.X_OK), "unverified worker interpreter")
    queue = relay.member(native, "runq")
    registered = relay.read(relay.member(work, "runq-project.json"))
    cluster = relay.member(queue, ".runq-cluster")
    relay.require(registered["mode"] == "project" and registered["shared"] == str(queue)
                  and relay.read(relay.member(cluster, "allocation.json"))["workers"] == 1,
                  "project runq has not registered this allocation")
    return native, root, exe, parts[1], queue, cluster, float(registered["deadline"])


def materialize_native(path, body):
    try:
        previous = path.read_bytes()
    except FileNotFoundError:
        previous = None
    if previous is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tide-native-", suffix=".part", delete=False) as tmp:
                temp = Path(tmp.name)
                tmp.write(body)
            os.rename(temp, path)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.EPERM, errno.EXDEV, errno.ENOSYS, errno.ENOTSUP, errno.EIO}:
                raise
            try:
                with path.open("xb") as f:
                    f.write(body)
            except FileExistsError:
                pass
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    # Some OBS mounts return EIO after a successful rename. The exact final bytes decide the outcome.
                    pass
        previous = path.read_bytes()
    if previous != body:
        raise OSError("mounted native dispatch does not show the exact regional bytes")


def remote_batch(node, claims, work, obs, shared, *, mount_check=os.path.ismount, runner=subprocess.run, refresh=False):
    results = {}
    try:
        native, root, exe, python, queue, cluster, deadline = verified_queue(node, work, obs, shared, mount_check)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {c["attempt"]: reply("retry", str(exc)) for c in claims}

    def admit(claim):
        attempt = claim["attempt"]
        try:
            ident = identity(node, claim, "obs" if refresh else "ssh")
            delivery = claim.get("delivery")
            if delivery:
                route = delivery["route"]
                body = base64.b64decode(delivery["body"], validate=True)
            else:
                route = relay.read(relay.member(obs, "inputs/routes/" + attempt + ".json"))
                body = relay.member(obs, "inputs/authority/" + attempt + ".json").read_bytes()
            if route != ticket(ident, node["id"]):
                results[attempt] = reply("retry", "regional ticket does not identify this SSH request")
                return
            if hashlib.sha256(body).hexdigest() != ident["digest"]:
                results[attempt] = reply("retry", "mounted authority has not exposed the authenticated descriptor bytes")
                return
            d = relay.check_descriptor(body, claim)
            relay.require(not refresh or "cpu_thread_policy" not in d, "bounded CPU workers require SSH submission")
            inputs = resource_args(d)
            request = cluster / "requests" / (hashlib.sha256(attempt.encode()).hexdigest() + ".json")
            native_request = relay.member(obs, "inputs/dispatch/" + attempt + ".json")
            if request.is_file():
                if refresh:
                    existing = relay.read(request)["spec"]
                    relay.require(existing["key"] == attempt and existing["worker"] == 0 and
                                  existing["options"]["argv"][-4:] == [str(root / "tide_cloud_node.py"), "worker",
                                                                       str(native_request), claim["digest"]],
                                  "accepted request differs from original native path")
                    results[attempt] = reply("submitted", "project runq already owns this exact native request")
                    return
            else:
                if time.time() >= deadline:
                    results[attempt] = reply("retry", "registered allocation deadline reached")
                    return
                needs = blobs.required_objects(root, d)
                cached = blobs.ensure_inputs(native, obs, needs, claim.get("grants", {}))
                if cached["missing"] or cached["retry"]:
                    results[attempt] = {**reply("retry", "waiting for verified private inputs"),
                                        "missing": cached["missing"], "input_errors": cached["retry"]}
                    return
            if refresh:
                materialize_native(native_request, body)
                results[attempt] = reply("submitted", "verified original mounted descriptor for the native scanner")
                return
            envelope = cache_envelope(native, claim, body)
            cmd = [str(exe), "--json", "cluster", "submit", "--shared", str(queue), "--cwd", str(root), *inputs, "--",
                   python, "-B", "-u", str(root / "tide_cloud_node.py"), "worker", str(envelope), claim["digest"]]
            run = runner(cmd, capture_output=True, text=True, timeout=20)
            if run.returncode:
                message = (run.stderr or run.stdout or "runq submit failed").strip()[-700:]
                status = "rejected" if "different cluster request" in message else "retry"
                results[attempt] = reply(status, message)
                return
            result = json.loads(run.stdout)
            if isinstance(result, dict) and result.get("key") == attempt and result.get("worker") == 0:
                results[attempt] = reply("submitted", "cluster accepted the exact attempt key")
            else:
                results[attempt] = reply("retry", "runq acknowledgement has not confirmed this exact attempt")
        except (OSError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
            results[attempt] = reply("retry", str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            results[attempt] = reply("rejected", str(exc))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(admit, claims))
    return results


def prepare(node, claims, region, transport):
    """Fence the two different immutable cluster argv forms, including after a lost response."""
    prefix = node["prefix"]
    ready, completed = [], {}

    def put_immutable(key, body):
        try:
            region.put_bytes(key, body)
        except (OSError, RuntimeError, http.client.HTTPException):
            # A conditional PUT can race another route or lose its response after commit.
            if not region.head(key):
                raise
            relay.require(region.get_bytes(key) == body, "different immutable object at " + key)

    def one(c):
        try:
            ident = identity(node, c, transport)
            dispatch = prefix + "/inputs/dispatch/" + ident["attempt"] + ".json"
            route = prefix + "/inputs/routes/" + ident["attempt"] + ".json"
            if transport == "ssh" and not region.head(route) and region.head(dispatch):
                relay.check_descriptor(region.get_bytes(dispatch), ident)
                return ident, reply("submitted", "identical descriptor already published through legacy OBS")
            route_ticket = ticket(ident, node["id"])
            put_immutable(route, wire(route_ticket))
            raw = region.get_bytes(prefix + "/inputs/authority/" + ident["attempt"] + ".json")
            relay.check_descriptor(raw, ident)
            if transport == "obs":
                put_immutable(dispatch, raw)
                return ident, reply("submitted", "native OBS descriptor is published for the frozen scanner")
            # The original ModelArts object mount can keep negative directory entries
            # after the regional API accepted them. Carry the fixed bytes over SSH.
            return {**ident, "delivery":{"route":route_ticket, "body":base64.b64encode(raw).decode()}}, None
        except (FileExistsError, ValueError, KeyError, TypeError) as exc:
            return c, reply("rejected", str(exc))
        except (OSError, RuntimeError, http.client.HTTPException) as exc:
            return c, reply("retry", str(exc))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for c, result in pool.map(one, claims):
            if result:
                completed[c["attempt"]] = result
            else:
                ready.append(c)
    return ready, completed


def submit_native(node, claims, region):
    """Publish the authority bytes only for attempts initially assigned the native OBS route."""
    _, result = prepare(node, claims, region, "obs")
    return result


def cpu_pin_room(data):
    limits=data["limits"]
    threads=min(limits["threads"],len(os.sched_getaffinity(0)))-data["requested_threads"]
    ram=data["available_ram_bytes"]
    if limits["ram"] is not None:
        ram=min(ram,limits["ram"]-data["committed_ram_bytes"])
    for j in data["jobs"]:
        if j["state"]=="queued":
            req=j["request"]
            threads-=max(req["threads"][backend] for backend in req["allowed"])
            ram-=max(req["ram"][backend] for backend in req["allowed"])
    return limits["cpu"]>0 and threads>=0 and ram>=0


def pin_cpu_resume(native, work, exe, item):
    d=relay.check_descriptor(relay.member(native,"envelopes/"+item["attempt"]+".json").read_bytes(),item)
    relay.require(d["backend"]=="cpu" and d["canary"] and d["resume"] and d["cpu_thread_policy"]==item["policy"],
                  "CPU pin must belong to a verified checkpoint restart")
    cmd=[str(exe),"--root",str(relay.member(work,"tide-runq-state")),"--json"]
    data=json.loads(subprocess.check_output([*cmd,"status"],timeout=15))
    j=next((j for j in data["jobs"] if j["id"]==item["id"] and j["job_key"]==item["attempt"]),None)
    relay.require(j and j["request"]["allowed"]==["cpu"],"CPU restart queue identity changed")
    if j["state"]!="queued" or j["target"]=="cpu":
        return {"action":"retained","id":j["id"],"state":j["state"]}
    if not cpu_pin_room(data):
        return {"action":"waiting_for_host","id":j["id"]}
    run=subprocess.run([*cmd,"pin",str(j["id"]),"cpu"],capture_output=True,text=True,timeout=20)
    if run.returncode:
        current=json.loads(subprocess.check_output([*cmd,"show",str(j["id"])],timeout=15))
        relay.require(current["job_key"]==item["attempt"] and current["state"]!="queued", "CPU restart pin failed")
        return {"action":"retained","id":j["id"],"state":current["state"]}
    return {"action":"pinned","id":j["id"]}


def read_on_node(node, request, work, obs, shared, *, mount_check=os.path.ismount):
    native, _, exe, *_ = verified_queue(node, work, obs, shared, mount_check)
    if request["action"]=="pin_cpu_resume":
        return pin_cpu_resume(native,work,exe,request)
    if request["action"] == "cache":
        return blobs.ensure_inputs(native, obs, request["objects"], request.get("grants", {}))
    relay.require(request["action"] in {"verify", "verify_many"}, "unsupported private input operation")
    if request.get("background"):
        os.nice(15)
    if request["action"] == "verify_many":
        return {h: blobs.read_signed(row["url"], h, row["size"]) for h, row in request["objects"].items()}
    h, size = request["sha256"], request["size"]
    return {"sha256": h, "size": blobs.read_signed(request["url"], h, size)}


def withdraw_queued(node, items, work, obs, shared):
    """Use the pinned runq transaction so a simultaneous launch wins intact."""
    native, code, *_ = verified_queue(node, work, obs, shared)
    sys.path.insert(0, str(relay.member(work, "tools/runq")))
    from runqlib.runtime import change
    from runqlib.store import connect, lookup, write
    root = relay.member(work, "tide-runq-state")
    relay.require((root / "queue.sqlite3").is_file(), "live queue database is absent")
    db = connect(root)
    result = {}
    try:
        with write(db):
            for item in items:
                relay.check_identity(item)
                key = item["attempt"]
                relay.require(item["job"] == node["name"], "withdrawal is for another allocation")
                row = lookup(db, key)
                argv = json.loads(row["spec"])["command"]["argv"]
                relay.require(row["job_key"] == key and row["id"] == item["id"] and
                              argv[-4:-2] == [str(code / "tide_cloud_node.py"), "worker"] and argv[-1] == item["digest"],
                              "withdrawal differs from the original runq request")
                if (row["state"] != "queued" or row["generation"] != item["generation"] or
                        any(row[k] is not None for k in ("started", "pid", "ticks")) or (native/"attempts"/key).exists()):
                    result[key] = "retained"
                    continue
                change(db, row["id"], "cancelled", "withdrawn before start for another allocation", finished=time.time())
                result[key] = "withdrawn"
    finally:
        db.close()
    return result


def pinned_ssh(node):
    """Reuse the job-ID-specific host key materialized by maflow for this client."""
    if not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", node["id"]):
        return None
    from tide_cloud_allocation import target_context
    from job_access import alias_base
    from ma_jobs import rundir
    with target_context("guiyang"):
        alias = alias_base(node["id"])
        target = rundir(node["name"]) / "ssh" / (alias + ".conf")
    if not target.is_file():
        return None
    cfg = target.stat()
    relay.require(cfg.st_uid == os.getuid() and not cfg.st_mode & 0o022, "untrusted maflow SSH configuration")
    return ["ssh", "-F", str(target), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", alias + "-0"]


def remote_call(node, claims, *, probe=False, files=None, refresh=False):
    from tide_cloud_allocation import MAFLOW
    # The allocated payload remains immutable; this command lasts only for this batch.
    bootstrap = (
        "import base64,json,sys,types,zlib;"
        "v=json.loads(zlib.decompress(base64.b64decode(sys.argv[1] if sys.argv[1]!='-' else sys.stdin.read())));"
        "m=types.ModuleType('tide_cloud_relay');sys.modules[m.__name__]=m;exec(v['relay'],m.__dict__);"
        "b=types.ModuleType('tide_cloud_blobs');sys.modules[b.__name__]=b;exec(v['blobs'],b.__dict__);"
        "p={'__name__':'tide_cloud_submit'};exec(v['submit'],p);"
        "c=v['node'];paths=m.runtime_paths(c['name'],c['id']);"
        "s=({'ready':bool(p['verified_queue'](c,*paths))} if v['probe'] else "
        "p['withdraw_queued'](c,v['files']['items'],*paths) if (v['files'] or {}).get('action')=='withdraw_queued' else "
        "(p['read_on_node'](c,v['files'],*paths) if v['files'] else p['remote_batch'](c,v['claims'],*paths,refresh=v['refresh'])));"
        "print(json.dumps(s,ensure_ascii=False))"
    )
    package = {"relay": Path(relay.__file__).read_text(), "blobs": Path(blobs.__file__).read_text(),
               "submit": Path(__file__).read_text(), "node": {k: node[k] for k in ("name", "id")},
               "claims": claims, "probe": probe, "files": files, "refresh": refresh}
    encoded = base64.b64encode(zlib.compress(wire(package))).decode()
    inline = probe and not files and not claims
    command = ["python3", "-I", "-B", "-c", bootstrap, encoded if inline else "-"]
    pinned = pinned_ssh(node)
    cmd = [*pinned, shlex.join(command)] if pinned else [
        sys.executable, "-B", str(MAFLOW), "job", "exec", "--json", "--node", "0", "guiyang/" + node["id"], "--", *command]
    timeout = 35 if probe else 90 + 22 * len(claims)
    if files or any(c.get("grants") for c in claims):
        timeout = max(timeout, 630)
    result = subprocess.run(cmd, input=None if inline else encoded, capture_output=True, text=True, timeout=timeout)
    relay.require(result.stdout, "ModelArts SSH command unavailable")
    if pinned:
        relay.require(result.returncode == 0, "authenticated node command did not complete")
        result = json.loads(result.stdout)
    else:
        response = json.loads(result.stdout)
        relay.require(response["job_id"] == node["id"] and response.get("node") == 0,
                      "no authenticated execution result")
        relay.require(result.returncode == 0 and response["exit_code"] == 0, "authenticated node command did not complete")
        result = json.loads(response["stdout"])
    relay.require(isinstance(result, dict), "invalid remote batch response")
    return result


def ssh_ready(node):
    """Check the actual frozen queue through this job's authenticated SSH environment before selecting its route."""
    try:
        return remote_call(node, [], probe=True) == {"ready": True}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False


def grant_inputs(node, region, missing, allowed, grants, area=None):
    for digest, size in missing.items():
        blobs.validate(digest, size)
        relay.require(allowed.get(digest) == size, "node requested input outside the frozen manifest")
        if digest not in grants:
            if area is not None:
                from tide_cloud_dispatch import verified_regional_checkpoint
                proof = relay.optional(Path(area) / "regional-objects" / (digest + ".json"))
                if verified_regional_checkpoint(proof, digest, size):
                    grants[digest] = blobs.signed_get(region, proof["key"])
                    continue
            key = node["prefix"] + "/inputs/objects/" + digest
            metadata = region.head(key)
            if not metadata or metadata["size"] != size or metadata.get("sha256") not in (None, digest):
                raise OSError("regional staged object is not ready: " + digest)
            grants[digest] = blobs.signed_get(region, key)
    return {h: grants[h] for h in missing}


def prime_inputs(node, objects):
    """Warm only explicitly authorized inputs. This RPC does not read or create any task admission."""
    from tide_cloud_allocation import Store
    for h, size in objects.items():
        blobs.validate(h, size)
    request = {"action":"cache", "objects":objects}
    first = remote_call(node, [], files=request)
    if not first["missing"]:
        return first
    grants = grant_inputs(node, Store.named("guiyang"), first["missing"], objects, {})
    return remote_call(node, [], files={**request, "grants": grants})


def verify_object(node, store, key, sha256, size, *, background=False):
    """Perform a regional streaming re-read without installing a file or using the runq task path."""
    blobs.validate(sha256, size)
    request = {"action":"verify", "sha256":sha256, "size":size, "url":blobs.signed_get(store, key)}
    if background:
        request["background"] = True
    result = remote_call(node, [], files=request)
    relay.require(result == {"sha256":sha256, "size":size}, "regional verification acknowledgement differs")
    return result


def verify_objects(node, store, objects):
    """Read a batch sequentially at background priority using one authenticated connection."""
    grants = {}
    for h, row in objects.items():
        blobs.validate(h, row["size"])
        grants[h] = {"size": row["size"], "url": blobs.signed_get(store, row["key"])}
    result = remote_call(node, [], files={"action": "verify_many", "background": True, "objects": grants})
    relay.require(result == {h: row["size"] for h, row in objects.items()}, "regional batch acknowledgement differs")
    return result


def submit_batch(node, claims, area=None):
    """Return per-attempt results. A lost SSH response retries the identical SFS argv and key."""
    from tide_cloud_allocation import Store
    try:
        region = Store.named("guiyang", timeout=15)
        ready, results = prepare(node, claims, region, "ssh")
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as exc:
        return {c["attempt"]: reply("retry", str(exc)) for c in claims}
    return deliver_batch(node, region, ready, results, area)


def refresh_native(node, claims, area):
    """Make a published native descriptor visible on its original mount, leaving admission to the frozen scanner."""
    from tide_cloud_allocation import Store
    region = Store.named("guiyang", timeout=15)
    ready, results = [], {}
    for c in claims:
        try:
            ident = identity(node, c, "obs")
            base = node["prefix"] + "/inputs/"
            name = ident["attempt"] + ".json"
            raw = region.get_bytes(base + "dispatch/" + name)
            relay.check_descriptor(raw, ident)
            route = json.loads(region.get_bytes(base + "routes/" + name))
            relay.require(route == ticket(ident, node["id"]), "existing dispatch belongs to another route")
            ready.append({**ident, "delivery":{"route":route, "body":base64.b64encode(raw).decode()}})
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, http.client.HTTPException) as exc:
            results[c["attempt"]] = reply("retry", str(exc))
    answers = deliver_batch(node, region, ready, results, area, refresh=True)
    return {a: (reply("retry", r["reason"]) if r["status"] == "rejected" else r) for a,r in answers.items()}


def deliver_batch(node, region, ready, results, area, refresh=False):
    grants = {}
    for round_number in range(2):
        if not ready:
            break
        waiting = []
        try:
            observed = remote_call(node, ready, refresh=refresh)
            for c in ready:
                val = observed.get(c["attempt"], {})
                results[c["attempt"]] = (val if isinstance(val, dict) and val.get("status") in {"submitted", "retry", "rejected"}
                                         else reply("retry", "no verified reply for this key"))
                if round_number == 0 and area and isinstance(val, dict) and val.get("status") == "retry" and val.get("missing"):
                    try:
                        d = relay.check_descriptor(base64.b64decode(c["delivery"]["body"], validate=True), c)
                        allowed = blobs.required_objects(Path(area) / "payload", d)
                        scoped = grant_inputs(node, region, val["missing"], allowed, grants, area)
                        waiting.append({**c, "grants":scoped})
                    except (KeyError, ValueError, TypeError, OSError, RuntimeError, http.client.HTTPException) as exc:
                        results[c["attempt"]] = reply("retry", str(exc))
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            results.update({c["attempt"]: reply("retry", str(exc)) for c in ready})
        ready = waiting
    return results
