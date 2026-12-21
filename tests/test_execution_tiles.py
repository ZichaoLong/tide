import torch
import pytest
from tide import ModelConfig, TopologyConfig, TideModel
from tide import weighted_mean as wm


def test_tile_scoped_and_backward_keeps_forward_budget(monkeypatch):
    x = torch.randn(4, 3, 5, requires_grad=True)
    m = torch.rand(4, 3, requires_grad=True)
    calls = []
    original = wm._row_blocks

    def track(shape, limit, *args):
        calls.append(limit)
        return original(shape, limit, *args)

    monkeypatch.setattr(wm, "_row_blocks", track)
    with pytest.raises(ValueError):
        wm.set_reception_tile(True)
    try:
        wm.set_reception_tile(8)
        out = wm.stable_weighted_mean(m, x)
    finally:
        wm.set_reception_tile()
    out.sum().backward()
    assert calls == [8 << 20] * 2


@pytest.mark.parametrize("timing", ["timed", "settle"])
def test_cache_pure_after_inference(timing):
    torch.manual_seed(34)
    net = TideModel(
        ModelConfig(
            topology=TopologyConfig(kind="multiscale", profile="compact-5-dd4", n=2, hubs=1, timing=timing),
            d=64,
            memory="X",
            sharing="region_shared",
        )
    )
    keys = list(net.state_dict())
    x = torch.randn(1, 3, 64, requires_grad=True)
    with torch.inference_mode():
        net(x.detach())
    sizes = len(net._static_rows), len(net._device_routes)
    out = net(x).readout()
    out.sum().backward()
    assert torch.isfinite(x.grad).all() and list(net.state_dict()) == keys
    assert sizes == (len(net._static_rows), len(net._device_routes))
