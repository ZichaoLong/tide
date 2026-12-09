"""Portable, transcribable task identities shared by producer and field tools."""

import hashlib
import re


def short_code(task):
    if re.fullmatch(r"[\w.-]{1,24}", task) and task not in (".", ".."):
        return task
    return "t-" + hashlib.sha256(task.encode()).hexdigest()[:12]
