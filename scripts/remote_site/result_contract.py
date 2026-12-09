"""The project's declared distinction between an execution and a scientific result."""

import json
import os
import stat


def validate_contract(meta):
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    fields = meta.get("result_fields", [])
    if not isinstance(fields, list) or not all(isinstance(k, str) and k.strip() for k in fields):
        raise ValueError("metadata.result_fields must list required result keys")
    if len(set(fields)) != len(fields):
        raise ValueError("duplicate scientific result field")
    kind = meta.get("result_kind", "science" if fields else None)
    if kind not in ("execution", "science") or (kind == "science") != bool(fields):
        raise ValueError("declare result_fields for science or result_kind=execution for a command")
    expected = meta.get("result_equals", {})
    if not isinstance(expected, dict):
        raise ValueError("metadata.result_equals must be a mapping")
    for path, target in expected.items():
        if not isinstance(path, str) or not all(path.split(".")) or path.split(".")[0] not in fields:
            raise ValueError("result_equals must address a declared result field")
        if target is None or isinstance(target, (dict, list)):
            raise ValueError("result_equals expects a scalar target for " + path)
    json.dumps(expected, allow_nan=False)
    return kind


def accepted_fields(meta, product):
    kind = validate_contract(meta)
    if kind == "execution":
        return {}
    if not isinstance(product, dict):
        raise ValueError("missing scientific result object")
    json.dumps(product, allow_nan=False)
    fields = {}
    for key in meta["result_fields"]:
        value = product.get(key)
        if (value is None or isinstance(value, str) and not value.strip()
                or isinstance(value, (list, dict)) and not value):
            raise ValueError("empty or missing required scientific result: " + key)
        fields[key] = value
    for path, target in meta.get("result_equals", {}).items():
        value = fields
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError("missing result target: " + path)
            value = value[key]
        if type(value) is not type(target) or value != target:
            raise ValueError(f"wrong scientific endpoint {path}: expected {target!r}, got {value!r}")
    return fields


def open_product(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("the rank result must be a regular file")
    return os.fdopen(fd, "rb")


def publish_access(path):
    """Only change the rank's own delivered file, never another linked inode."""
    from runqlib.shared_io import set_file_mode

    try:
        source = open_product(path)
    except FileNotFoundError:
        return
    with source:
        fd = source.fileno()
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise ValueError("the rank result must be a file created for this attempt")
        set_file_mode(fd, path.parent)


def read_fields(meta, path):
    if validate_contract(meta) == "execution":
        return {}
    try:
        with open_product(path) as source:
            product = json.load(source)
    except FileNotFoundError:
        product = None
    return accepted_fields(meta, product)
