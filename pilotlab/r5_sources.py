"""Approved, one-way R5 source transitions. Only physical reception layout changes."""

import hashlib
import json

BATCH = "tide-r5-b5f3c2163a99"
RECTANGULAR = "8222fe4667a253033b621dd4c4abfb7a5c972204d45ee5869190bc3874704f03"
DEGREE = "700d8c93f4373edd06f9e0c1dd2756f72dd3449606dcbae9235399472d074762"


def can_restore(source, target):
    return source == target or (source, target) == (RECTANGULAR, DEGREE)


def checked_source(manifest):
    """Match the model-source fingerprint used by r4_train without importing torch."""
    entries = {name[4:]: f["sha256"] for name, f in manifest["files"].items()
               if name in ("app/pilotlab/models.py", "app/pilotlab/models3.py", "app/pilotlab/local_moe.py")
               or (name.startswith("app/tide/") and name.endswith(".py"))}
    source = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if manifest["batch"] != BATCH or source != (RECTANGULAR if manifest["revision"] <= 20 else DEGREE):
        raise ValueError("unapproved R5 model source")
    return source
