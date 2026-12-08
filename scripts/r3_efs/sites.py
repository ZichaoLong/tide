"""Placement and evidence for the approved whole-model move in the c945 field release."""

TARGET = "target-npu"
LOCAL = "local-npu"
CPU = "local-cpu"
BASE = "c9456142f2f50e47eeccc690d1ebb91cf1e675abf2b7987ea7234e22a8b476db"
MODEL = "multiscale_timed-d256-x_reverse-mixed9-e7d7132220"
BINDING = "07bd38c0fe548628ec94fb2bd230f231b7f5825b8d0edcc98e71d8962eaa7720"
INDEPENDENT = "tide-r3-independent-sites/v1"
SITE_SEAL = "tide-r3-site-confirmation-list/v1"
MODEL_SEAL = "tide-r3-model-confirmation/v1"
SITE_FINAL = "tide-r3-site-final/v1"


def seal_hashes(files):
    return {field: files[path]["sha256"] for field, path in (
        ("model_manifest_sha256", "campaign/campaign/model-manifest.json"),
        ("stage_a_report_sha256", "campaign/campaign/stage-a-report.json"),
        ("control_catalog_sha256", "campaign/campaign/control-catalog.json"),
        ("confirmation_worker_sha256", "worker/tide_calibration_products.py"))}


def model_seal(scope, hashes, model, entry):
    """Bind the evaluation to the frozen release and the same entry 007 will later seal."""
    if not scope or scope["schema"] != INDEPENDENT or scope["site"] != TARGET or model not in scope["models"]:
        raise ValueError("逐模型确认仅适用于目标站冻结名单中的模型")
    return dict(schema=MODEL_SEAL, release=scope["release"], site=scope["site"], model=model,
                entry=entry, **hashes)


def assignment(owner, formal):
    """CPU moves cover the formal chain. The local NPU move includes its paired development."""
    return owner if formal or owner[0] == LOCAL else (TARGET, 0)


def field_transfer():
    return dict(model=MODEL, source=TARGET, target=LOCAL, epoch=1, release=BASE)


def independent_scope(release, site, models):
    """Derive both immutable partitions from the original release, including on an offline client."""
    if release != BASE or site not in (LOCAL, TARGET) or MODEL not in models:
        raise ValueError("独立站点与冻结发布或模型分工不符")
    members = {MODEL} if site == LOCAL else set(models) - {MODEL}
    return dict(schema=INDEPENDENT, release=release, site=site, models=sorted(members))
