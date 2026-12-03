"""Placement and evidence for the approved whole-model move in the c945 field release."""

TARGET = "target-npu"
LOCAL = "local-npu"
CPU = "local-cpu"
BASE = "c9456142f2f50e47eeccc690d1ebb91cf1e675abf2b7987ea7234e22a8b476db"
MODEL = "multiscale_timed-d256-x_reverse-mixed9-e7d7132220"
BINDING = "07bd38c0fe548628ec94fb2bd230f231b7f5825b8d0edcc98e71d8962eaa7720"


def assignment(owner, formal):
    """CPU moves cover the formal chain. The local NPU move includes its paired development."""
    return owner if formal or owner[0] == LOCAL else (TARGET, 0)


def field_transfer():
    return dict(model=MODEL, source=TARGET, target=LOCAL, epoch=1, release=BASE)
