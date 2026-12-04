"""Verify the target image's built-in 910B GatherV2 catalog and kernel objects without an NPU."""

import hashlib
import json
import os
from pathlib import Path
import sys

import runtime_migration3 as migration


def gather_binaries(kernel, catalog):
    entries = json.loads(catalog)["binList"]
    paths = {Path(row["binInfo"]["jsonFilePath"]) for row in entries if row.get("opMode") == "dynamic"}
    if not paths:
        raise ValueError("910B GatherV2 has no dynamic kernels")
    registry = json.loads((kernel / "config/ascend910b/ops_legacy/binary_info_config.json").read_bytes())
    registered = {Path(row["binPath"]).with_suffix(".json") for row in registry["GatherV2"]["binaryList"]}
    if not paths <= registered:
        raise ValueError("910B GatherV2 dynamic kernels missing from binary_info_config.json")
    directory = kernel / "ascend910b/ops_legacy/gather_v2"
    for path in sorted(paths):
        if path.parts[:2] != ("ascend910b", "gather_v2") or len(path.parts) != 3 or path.suffix != ".json":
            raise ValueError(f"Unexpected GatherV2 kernel path {path}")
        metadata = json.loads((directory / path.name).read_bytes())
        if metadata["binFileName"] != path.stem or metadata["binFileSuffix"] != ".o":
            raise ValueError(f"Unexpected GatherV2 binary for {path.name}")
        obj = directory / path.with_suffix(".o").name
        if hashlib.sha256(obj.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"910B GatherV2 kernel SHA-256 differs {obj}")
    return len(paths)


def target_image(opp=None, marker=Path("/etc/ascend-910b-ops.sha256")):
    if not marker.is_file() or marker.read_text().strip() != migration.EFS_910B_INSTALLER:
        raise ValueError(f"当前容器缺少已登记的 910B 算子包，请在目标平台选用 {migration.EFS_910B_IMAGE}。")
    opp = opp or os.environ.get("ASCEND_OPP_PATH")
    if not opp:
        raise ValueError("目标容器未设置 ASCEND_OPP_PATH")
    kernel = Path(opp) / "built-in/op_impl/ai_core/tbe/kernel"
    config = kernel / "config/ascend910b/ops_legacy/gather_v2.json"
    body = config.read_bytes()
    if hashlib.sha256(body).hexdigest() != migration.EFS_910B_GATHER:
        raise ValueError(f"目标容器的 910B GatherV2 索引与登记版本不符 {config}")
    return dict(image=migration.EFS_910B_IMAGE, image_digest=migration.EFS_910B_MANIFEST,
                image_config_digest=migration.EFS_910B_CONFIG, image_digest_source="release_manifest_and_installed_910b_ops",
                cann_ops=dict(installer_sha256=migration.EFS_910B_INSTALLER,
                              gather_v2_catalog_sha256=migration.EFS_910B_GATHER, verified_binaries=gather_binaries(kernel, body)))


def check_embedding(programs):
    """Run on one granted chip in this short-lived process, without opening the task ledger."""
    sys.path.insert(0, str(programs / "tools/runq"))
    from runqlib.cloud_devices import observe
    cards = observe()["cards"]
    chips = [chip for board in cards.values() if board["health"] == "OK"
             for chip in board["chips"].values() if chip["health"] == "OK"]
    if not chips:
        raise ValueError("容器内没有可用的授权芯片")
    chip = max(chips, key=lambda item: item["total"] - item["used"])
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(chip["logic"])
    placement = {k: chip[k] for k in ("board", "chip", "physical", "logic")}
    placement["chip_model"] = cards[str(chip["board"])].get("chip_model")
    print("R3 Embedding " + json.dumps(dict(healthy_chips=len(chips), **placement)), file=sys.stderr, flush=True)
    import torch
    import torch_npu  # registers the Ascend backend
    ids = torch.tensor([[2, 0, 2], [1, 0, 3]], dtype=torch.long)
    weights = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    weight = weights.to("npu:0").requires_grad_()
    result = torch.nn.functional.embedding(ids.to("npu:0"), weight)
    result.sum().backward()
    torch.npu.synchronize()
    counts = torch.bincount(ids.flatten(), minlength=5).to(weights.dtype)
    if not torch.equal(result.detach().cpu(), weights[ids]) or not torch.equal(weight.grad.cpu(), counts[:, None].expand_as(weights)):
        raise ValueError("910B Embedding 输出或重复索引梯度与 CPU 期望值不符")
    return dict(**placement, healthy_chips=len(chips), device=torch.npu.get_device_name(0),
                forward="passed", backward="passed")
